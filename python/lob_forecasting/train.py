"""Training run of a network on the preprocessed builds.

    python -m lob_forecasting.train --model flow_fusion --seed 1

Trains one network and scores its best weights on the test split. Writes the run to
`runs/<UTC start time>/`: `config.json`, `metrics.jsonl`, `best.pt` and a TensorBoard event
file. The settings are in `config.DATA`, `config.MODELS` and `config.TRAINING`.
"""

import argparse
import contextlib
import json
import logging
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams

from lob_forecasting.config import DATA, TRAINING, resolve
from lob_forecasting.data import (
    CATEGORIES,
    PREPROCESSED_DIR,
    Batch,
    Builds,
    Dataset,
    SequenceLoader,
    Split,
    make_loaders,
    open_dataset,
)
from lob_forecasting.event_transformer import EventTransformer
from lob_forecasting.feature_perceptron import FeaturePerceptron
from lob_forecasting.flow_fusion import FlowFusion
from lob_forecasting.metrics import RunningMetrics

logger = logging.getLogger(__name__)

Network = EventTransformer | FeaturePerceptron | FlowFusion

# Class of each network of `config.MODELS`
NETWORKS: dict[str, type[Network]] = {
    "event_transformer": EventTransformer,
    "feature_perceptron": FeaturePerceptron,
    "flow_fusion": FlowFusion,
}


RUNS_DIR = Path("runs")
COMPILE_CACHE_DIR = Path(".torchinductor_cache")
RUN_NAME_FORMAT = "%Y-%m-%d_%H%M%S"


class RegressionEngine:
    """Optimizer, scores and outputs of one training run in `run_dir`.

    AdamW with cosine learning-rate decay over `max_epochs`, Huber loss with threshold
    `huber_delta` under bf16 autocast, and the weights of the epoch with the lowest validation
    loss kept in `best.pt`. A validation loss counts as lower when it is below the lowest so far
    by at least the share `min_improvement` of it. Each epoch appends a line of scores to
    `metrics.jsonl` and writes them to a TensorBoard event file, with the training loss and
    gradient norm every `log_every_steps` steps.
    """

    def __init__(
        self,
        model: Network,
        *,
        lr: float,
        weight_decay: float,
        max_epochs: int,
        huber_delta: float,
        min_improvement: float,
        log_every_steps: int,
        run_dir: Path,
        checkpoint_meta: dict[str, Any],
    ) -> None:
        self.model = model
        self.huber_delta = huber_delta
        self.min_improvement = min_improvement
        self.log_every_steps = log_every_steps
        self.device = next(model.parameters()).device
        self.run_dir = run_dir
        self.checkpoint_meta = checkpoint_meta
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, fused=True
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs
        )
        self.writer = SummaryWriter(run_dir)
        self.min_val_loss = float("inf")
        self.best_epoch: int | None = None
        self.history: list[dict[str, Any]] = []
        self.step = 0

    def close(self) -> None:
        """Close the TensorBoard event file."""
        self.writer.close()

    # Steps

    def train_epoch(self, loader: SequenceLoader) -> tuple[dict[str, float], float]:
        """Train on `loader` once; return the training scores and the events per second."""
        self.model.train()
        metrics = RunningMetrics(self.device)
        first_step, start = self.step, perf_counter()
        for batch in loader:
            loss, prediction = self._losses(batch)
            self.optimizer.zero_grad(set_to_none=True)
            mean_loss = (loss * batch.weight).sum() / batch.weight.sum().clamp(min=1.0)
            mean_loss.backward()
            self.optimizer.step()
            metrics.add(loss, prediction, batch.targets, batch.weight)
            self.step += 1
            if self.step % self.log_every_steps == 0:
                gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
                norm = torch.nn.utils.get_total_norm(gradients)
                self.writer.add_scalar("step/loss", mean_loss.item(), self.step)
                self.writer.add_scalar("step/gradient_norm", norm.item(), self.step)
        self.scheduler.step()
        events = (self.step - first_step) * loader.batch_size * loader.sequencing.seq_len
        return metrics.result(), events / (perf_counter() - start)

    @torch.no_grad()
    def predict(self, loader: SequenceLoader) -> tuple[dict[str, float], Tensor]:
        """Return the scores of the model on `loader` and its predictions where a target exists."""
        self.model.eval()
        metrics = RunningMetrics(self.device)
        predictions = []
        for batch in loader:
            loss, prediction = self._losses(batch)
            metrics.add(loss, prediction, batch.targets, batch.weight)
            predictions.append(prediction[batch.weight > 0])
        return metrics.result(), torch.cat(predictions)

    def _losses(self, batch: Batch) -> tuple[Tensor, Tensor]:
        with torch.autocast(batch.events.device.type, dtype=torch.bfloat16):
            prediction = self.model(
                batch.events, batch.features, batch.prediction_positions
            ).float()
        loss = functional.huber_loss(
            prediction, batch.targets, reduction="none", delta=self.huber_delta
        )
        return loss, prediction

    # Epoch end

    def end_epoch(
        self,
        epoch: int,
        lr: float,
        events_per_second: float,
        train: dict[str, float],
        validation: dict[str, float],
        predictions: Tensor,
    ) -> bool:
        """Record the scores of an epoch and keep its weights if they are the best so far.

        Returns:
            Whether the validation loss is lower than in every earlier epoch, by at least the
            share `min_improvement` of the lowest.
        """
        line = {
            "epoch": epoch,
            "learning_rate": lr,
            "events_per_second": events_per_second,
            "train": train,
            "validation": validation,
        }
        self.history.append(line)
        self._append(line)
        for name in train:
            self.writer.add_scalar(f"{name}/train", train[name], epoch)
            self.writer.add_scalar(f"{name}/validation", validation[name], epoch)
        self.writer.add_scalar("learning_rate", lr, epoch)
        self.writer.add_scalar("events_per_second", events_per_second, epoch)
        self.writer.add_histogram("validation/prediction", predictions, epoch)
        if epoch == 1:
            # One chart per score holding both splits, under the Custom Scalars tab
            charts = {
                name: ["Multiline", [f"{name}/train", f"{name}/validation"]] for name in train
            }
            self.writer.add_custom_scalars({"train and validation": charts})
        self.writer.flush()

        improved = validation["loss"] < self.min_val_loss * (1 - self.min_improvement)
        if improved:
            self.min_val_loss = validation["loss"]
            self.best_epoch = epoch
            self.save_weights(epoch, validation)
        logger.info(
            "epoch %d: train loss %.5f, validation loss %.5f, correlation %.4f, "
            "sign accuracy %.4f%s",
            epoch,
            train["loss"],
            validation["loss"],
            validation["correlation"],
            validation["sign_accuracy"],
            " *" if improved else "",
        )
        return improved

    def end_test(self, best: dict[str, Any], test: dict[str, float], settings: dict) -> None:
        """Record the test scores of the best weights and the HParams row of `settings`."""
        epoch = best["meta"]["epoch"]
        self._append({"epoch": epoch, "test": test})
        validation = best["meta"]["validation"]
        final = {f"best/validation_{name}": value for name, value in validation.items()}
        final |= {f"best/test_{name}": value for name, value in test.items()}
        for tag, value in final.items():
            self.writer.add_scalar(tag, value, epoch)
        # `add_hparams` would write the row to a second event file in its own directory
        for summary in hparams(settings, final):
            self.writer._get_file_writer().add_summary(summary)
        logger.info(
            "test: loss %.5f, correlation %.4f, sign accuracy %.4f",
            test["loss"],
            test["correlation"],
            test["sign_accuracy"],
        )

    # Checkpoints

    def save_weights(self, epoch: int, validation: dict[str, float]) -> None:
        """Write the weights to `best.pt`, with the checkpoint metadata, epoch and scores."""
        meta = dict(self.checkpoint_meta, epoch=epoch, validation=validation)
        torch.save({"state_dict": self.model.state_dict(), "meta": meta}, self.checkpoint_path)

    @property
    def checkpoint_path(self) -> Path:
        """Path of the best weights."""
        return self.run_dir / "best.pt"

    def _append(self, line: Mapping[str, object]) -> None:
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")


def set_reproducibility(seed: int, device: torch.device, gpu_memory_gb: float) -> None:
    """Seed the weights and cap the GPU memory the process may take."""
    total = torch.cuda.get_device_properties(device).total_memory
    share = min(1.0, gpu_memory_gb * 2**30 / total)
    torch.cuda.set_per_process_memory_fraction(share, device.index)
    torch.manual_seed(seed)


def model_kwargs(model: str, cfg: dict[str, Any], dataset: Dataset) -> dict[str, Any]:
    """Return the constructor arguments of the network `model`: its settings and input sizes."""
    events = {
        "num_event_types": dataset.num_event_types,
        "event_columns": len(dataset.event_columns),
        "seq_len": cfg["seq_len"],
    }
    features = {"feature_columns": len(dataset.feature_columns)}
    sizes = {
        "event_transformer": events,
        "feature_perceptron": features,
        "flow_fusion": events | features,
    }
    return dict(cfg["hp"], **sizes[model])


def input_description(builds: Builds, dataset: Dataset, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return what the inputs of a network are made from, as a checkpoint records it.

    It holds the names of the builds, the event and feature columns, the strides, the
    sequencing of the model configuration `cfg`, the target scale and the scaling.
    """
    return {
        "builds": _build_names(builds),
        "event_columns": list(dataset.event_columns),
        "feature_columns": list(dataset.feature_columns),
        "feature_stride": dataset.feature_stride,
        "target_stride": dataset.target_stride,
        "sequencing": {
            "seq_len": cfg["seq_len"],
            "predict_every": cfg["predict_every"] or dataset.target_stride,
            "burn_in_events": cfg["burn_in_events"],
        },
        "target_scale": dataset.target_scale,
        "scaling": vars(dataset.scaling),
    }


def _build_names(builds: Builds) -> dict[str, str]:
    return {category: getattr(builds, category).name for category in CATEGORIES}


def start_run(runs_dir: Path, settings: dict[str, Any], builds: Builds, dataset: Dataset) -> Path:
    """Create the directory of a run, `runs_dir/<UTC start time>/`, and return it.

    Its `config.json` holds the settings, the builds and the hours of each split.

    Raises:
        FileExistsError: If a run directory of the same second exists.
    """
    run_dir = runs_dir / datetime.now(UTC).strftime(RUN_NAME_FORMAT)
    run_dir.mkdir(parents=True)
    record = {
        "settings": settings,
        "builds": _build_names(builds),
        "hours": {split: dataset.window(split) for split in Split},
    }
    (run_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return run_dir


def train_run(
    model: str,
    cfg: dict[str, Any],
    data: dict[str, Any],
    training: dict[str, Any],
    *,
    seed: int = 1,
    preprocessed_dir: Path = PREPROCESSED_DIR,
    runs_dir: Path = RUNS_DIR,
    compile_model: bool = True,
) -> Path:
    """Train one network, score its best checkpoint on the test split, and return the run dir.

    `model` names a network of `NETWORKS` and `cfg` is its configuration; `data` and
    `training` are settings in the form of `config.DATA` and `config.TRAINING`. The run directory,
    `runs_dir/<UTC start time>/`, holds `config.json` with the settings, the builds and the
    hours of each split, and the outputs of `RegressionEngine`.

    Raises:
        KeyError: If `model` is not a network.
        FileNotFoundError: If a named build does not exist.
        ValueError: If a build is not named while its category holds several, the builds do
            not fit each other or the settings, or the settings are invalid.
        FileExistsError: If a run directory of the same second exists.
    """
    device = torch.device("cuda")
    set_reproducibility(seed, device, training["gpu_memory_gb"])
    builds, dataset = open_dataset(data, device, preprocessed_dir)
    kwargs = model_kwargs(model, cfg, dataset)
    network = NETWORKS[model](**kwargs).to(device)
    if compile_model:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(COMPILE_CACHE_DIR.resolve())
        network.compile_parts()
    generator = torch.Generator(device=device).manual_seed(seed)
    shard_bytes = int(data["shard_gb"] * 2**30)
    loaders = make_loaders(dataset, cfg, generator, device, shard_bytes)

    settings = {
        "model": model,
        "cfg": cfg,
        "data": data,
        "training": training,
        "seed": seed,
        "compile": compile_model,
    }
    run_dir = start_run(runs_dir, settings, builds, dataset)
    n_params = sum(parameter.numel() for parameter in network.parameters())
    logger.info("run %s: %s with %d parameters", run_dir, model, n_params)

    engine = RegressionEngine(
        network,
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        max_epochs=training["max_epochs"],
        huber_delta=training["huber_delta"],
        min_improvement=training["early_stopping_min_improvement"],
        log_every_steps=training["log_every_steps"],
        run_dir=run_dir,
        checkpoint_meta={
            "model": model,
            "model_kwargs": kwargs,
            **input_description(builds, dataset, cfg),
        },
    )
    held = loaders[Split.VALIDATION]
    targets = torch.cat([batch.targets[batch.weight > 0] for batch in held])
    engine.writer.add_histogram("validation/target", targets, 0)
    with contextlib.ExitStack() as stack:
        stack.callback(engine.close)
        stale_epochs = 0
        for epoch in range(1, training["max_epochs"] + 1):
            lr = float(engine.scheduler.get_last_lr()[0])
            train, events_per_second = engine.train_epoch(loaders[Split.TRAIN])
            validation, predictions = engine.predict(loaders[Split.VALIDATION])
            if engine.end_epoch(epoch, lr, events_per_second, train, validation, predictions):
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= training["early_stopping_patience"]:
                    break
            if compile_model and epoch == 1:
                # The training and evaluation graphs exist. A later recompile could end in
                # uncompiled FlexAttention, which builds the whole score grid.
                stack.enter_context(torch.compiler.set_stance("fail_on_recompile"))

        # The training shard leaves the device before the test hours are loaded
        del loaders[Split.TRAIN]
        best = torch.load(engine.checkpoint_path, map_location=device)
        network.load_state_dict(best["state_dict"])
        test, _ = engine.predict(loaders[Split.TEST])
        engine.end_test(best, test, _flat(settings))
    return run_dir


def load_checkpoint_model(
    path: Path, device: torch.device, inputs: dict[str, Any] | None = None
) -> tuple[Network, dict[str, Any]]:
    """Return the network stored in a `best.pt` on `device`, and the checkpoint's metadata.

    `inputs` describes the inputs the network is about to read, as `input_description` returns
    it; the checkpoint must record the same.

    Raises:
        ValueError: If `inputs` differ from what the checkpoint records.
    """
    checkpoint = torch.load(path, map_location=device)
    meta = checkpoint["meta"]
    for key, value in (inputs or {}).items():
        if meta.get(key) != value:
            trained = "" if key == "scaling" else f": it was trained with {meta.get(key)!r}"
            used = "" if key == "scaling" else f", not {value!r}"
            raise ValueError(f"{path} differs in {key.replace('_', ' ')}{trained}{used}")
    model = NETWORKS[meta["model"]](**meta["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model, meta


def _flat(settings: dict[str, Any], prefix: str = "") -> dict[str, object]:
    """Return nested settings as one level, with dotted names."""
    flat: dict[str, object] = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            flat |= _flat(value, f"{prefix}{name}.")
        else:
            flat[prefix + name] = value
    return flat


def main() -> None:
    """Run a training from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="flow_fusion", choices=sorted(NETWORKS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--start", help="first hour, UTC date or RFC 3339 time, inclusive")
    parser.add_argument("--end", help="end of the hours, exclusive")
    parser.add_argument("--max-epochs", type=int, help="override the epoch budget")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--no-compile", action="store_true", help="run the model uncompiled")
    parser.add_argument("--gpu-memory-gb", type=float, help="override the GPU memory cap")
    args = parser.parse_args()
    data = dict(DATA)
    data["start"] = args.start or data["start"]
    data["end"] = args.end or data["end"]
    training = dict(TRAINING)
    training["max_epochs"] = args.max_epochs or training["max_epochs"]
    training["gpu_memory_gb"] = args.gpu_memory_gb or training["gpu_memory_gb"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train_run(
        args.model,
        resolve(args.model),
        data,
        training,
        seed=args.seed,
        runs_dir=args.runs_dir,
        compile_model=not args.no_compile,
    )


if __name__ == "__main__":
    main()
