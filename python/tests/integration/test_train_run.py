import json
from pathlib import Path

import pytest
import torch
from support import FEATURE_STRIDE, TARGET_SCALE, TARGET_STRIDE, needs_cuda
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from lob_forecasting.config import DATA, NETWORK_TRAINING, resolve
from lob_forecasting.data import open_dataset
from lob_forecasting.train import NETWORKS, input_description, load_checkpoint_model, train_run

# Tests run the block mask without compiling, which FlexAttention warns about
pytestmark = pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")


@pytest.fixture(scope="module", params=sorted(NETWORKS))
def network(request: pytest.FixtureRequest) -> str:
    return request.param


def run_settings(network: str) -> tuple[dict, dict]:
    """The model and data settings of the runs under test."""
    cfg = resolve(network)
    # Only an event with a feature row of its own has its target among its features
    cfg.update(seq_len=64, batch_size=4, predict_every=FEATURE_STRIDE, burn_in_events=0, lr=1e-2)
    cfg["hp"]["dropout"] = 0.0
    if "sliding_window_size" in cfg["hp"]:
        cfg["hp"]["sliding_window_size"] = 8
    builds = dict.fromkeys(DATA["builds"])
    return cfg, dict(DATA, builds=builds, validation_hours=1, test_hours=1)


@pytest.fixture(scope="module")
def run_dir(network: str, training_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    cfg, data = run_settings(network)
    return train_run(
        network,
        cfg,
        data,
        dict(NETWORK_TRAINING, max_epochs=6, gpu_memory_gb=1.0),
        preprocessed_dir=training_root,
        runs_dir=tmp_path_factory.mktemp("train") / "runs",
        compile_model=False,
    )


def metrics_lines(run_dir: Path) -> list[dict]:
    text = (run_dir / "metrics.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


@needs_cuda
def test_run_directory_holds_the_four_outputs(run_dir: Path) -> None:
    best, config, events, metrics = sorted(path.name for path in run_dir.iterdir())

    assert run_dir.parent.name == "runs"
    assert (best, config, metrics) == ("best.pt", "config.json", "metrics.jsonl")
    assert events.startswith("events.out.tfevents.")


@needs_cuda
def test_config_records_the_settings_the_builds_and_the_hours(network: str, run_dir: Path) -> None:
    record = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))

    assert record["settings"]["model"] == network
    assert record["settings"]["cfg"]["seq_len"] == 64
    assert record["settings"]["training"]["max_epochs"] == 6
    assert record["builds"] == {"events": "0a1b2c3d", "features": "0a1b2c3d", "targets": "0a1b2c3d"}
    assert record["hours"]["train"] == {
        "first_hour": "2026-01-01T00:00:00+00:00",
        "last_hour": "2026-01-01T02:00:00+00:00",
        "hours": 3,
    }
    assert record["hours"]["test"]["first_hour"] == "2026-01-01T04:00:00+00:00"


@needs_cuda
def test_best_weights_load_into_the_network_they_were_trained_in(
    network: str, run_dir: Path
) -> None:
    model, meta = load_checkpoint_model(run_dir / "best.pt", torch.device("cuda"))

    assert type(model) is NETWORKS[network]
    assert meta["model_kwargs"].get("seq_len", 64) == 64
    assert len(meta["scaling"]["event_mean"]) == 7
    assert meta["target_scale"] == TARGET_SCALE
    assert meta["builds"] == {"events": "0a1b2c3d", "features": "0a1b2c3d", "targets": "0a1b2c3d"}
    assert meta["feature_columns"] == ["spread", "imbalance_1_level", TARGET_SCALE]
    assert (meta["feature_stride"], meta["target_stride"]) == (FEATURE_STRIDE, TARGET_STRIDE)
    assert meta["sequencing"] == {
        "seq_len": 64,
        "predict_every": FEATURE_STRIDE,
        "burn_in_events": 0,
    }
    # The target is an input of the predicted event in events and features, so a few epochs
    # find it
    assert meta["validation"]["correlation"] > 0.9


@needs_cuda
def test_checkpoint_loads_only_for_the_inputs_it_was_trained_on(
    network: str, run_dir: Path, training_root: Path
) -> None:
    cfg, data = run_settings(network)
    device = torch.device("cuda")
    builds, dataset = open_dataset(data, device, training_root)
    inputs = input_description(builds, dataset, cfg)
    path = run_dir / "best.pt"

    load_checkpoint_model(path, device, inputs)

    message = "differs in feature stride: it was trained with 2, not 10"
    with pytest.raises(ValueError, match=message):
        load_checkpoint_model(path, device, inputs | {"feature_stride": 10})
    rescaled = inputs["scaling"] | {"event_mean": [1.0] * 7}
    with pytest.raises(ValueError, match=r"differs in scaling$"):
        load_checkpoint_model(path, device, inputs | {"scaling": rescaled})


@needs_cuda
def test_metrics_hold_a_line_per_epoch_and_the_test_scores(run_dir: Path) -> None:
    best = torch.load(run_dir / "best.pt")["meta"]

    *epochs, test = metrics_lines(run_dir)

    # Early stopping may end the run before the 6 epochs of the budget
    assert [line["epoch"] for line in epochs] == list(range(1, len(epochs) + 1))
    assert len(epochs) <= 6
    assert epochs[0]["learning_rate"] == 1e-2
    assert epochs[0]["events_per_second"] > 0
    assert epochs[0]["train"].keys() == {"loss", "correlation", "sign_accuracy"}
    assert epochs[best["epoch"] - 1]["validation"] == best["validation"]
    assert test.keys() == {"epoch", "test"}
    assert test["epoch"] == best["epoch"]


@needs_cuda
def test_events_hold_the_curves_the_spreads_and_the_settings_row(run_dir: Path) -> None:
    *epochs, test = metrics_lines(run_dir)
    board = EventAccumulator(str(run_dir))
    board.Reload()

    validation_loss = board.Scalars("loss/validation")
    assert [point.step for point in validation_loss] == [line["epoch"] for line in epochs]
    assert [point.value for point in validation_loss] == pytest.approx(
        [line["validation"]["loss"] for line in epochs]
    )
    assert [point.step for point in board.Scalars("step/loss")][:3] == [10, 20, 30]
    assert [point.step for point in board.Scalars("step/gradient_norm")][:3] == [10, 20, 30]
    assert board.Scalars("learning_rate")[0].value == pytest.approx(1e-2)
    (test_loss,) = board.Scalars("best/test_loss")
    assert (test_loss.step, test_loss.value) == (test["epoch"], pytest.approx(test["test"]["loss"]))
    assert board.Tags()["histograms"] == ["validation/target", "validation/prediction"]
    assert "_hparams_/session_start_info" in board.PluginTagToContent("hparams")
    assert "custom_scalars__config__" in board.PluginTagToContent("custom_scalars")
