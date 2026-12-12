"""Gradient-boosted trees on the features and targets of the preprocessed builds.

Trains XGBoost on the feature row of every predicted event and scores its best round on the
test split. Writes the run to `runs/<UTC start time>/`: `config.json`, `metrics.jsonl` and
`model.json`. The settings are in `config.DATA` and `config.MODELS["gbt"]`.
"""

import json
import logging
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xgboost
from numpy.lib import recfunctions
from torch.nn import functional
from xgboost.callback import EarlyStopping

from lob_forecasting.data import PREPROCESSED_DIR, Dataset, Sequencing, Split, open_dataset
from lob_forecasting.metrics import RunningMetrics
from lob_forecasting.runs import RUNS_DIR, start_run

logger = logging.getLogger(__name__)


def hour_table(
    dataset: Dataset, hour: int, sequencing: Sequencing
) -> tuple[np.ndarray, np.ndarray]:
    """Return the feature rows and the targets of the predicted events of an hour.

    The rows are those of the events that `sequencing` predicts, each with the latest feature
    row at its event, `[rows, feature columns]`, as the build stores it. Targets are divided by
    the target scale column of that feature row, `[rows]`. As in a `Shard`, an event is left
    out when its target, its event row or its feature row holds a missing value.

    Raises:
        ValueError: If a file holds rows of another type than the first hour.
    """
    stored = dataset.read_hour(hour, mapped=True)
    events = sequencing.predicted_events(len(stored.events))
    unstructured = recfunctions.structured_to_unstructured
    features = stored.features[events // dataset.feature_stride]
    table = unstructured(features, dtype=np.float32)
    scale = features[dataset.target_scale]
    target = unstructured(stored.targets[events // dataset.target_stride], dtype=np.float32)[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(scale > 0.0, target / scale, np.nan)
    event_missing = np.isnan(unstructured(stored.events[events], dtype=np.float32)).any(axis=1)
    kept = np.isfinite(scaled) & ~np.isnan(table).any(axis=1) & ~event_missing
    return table[kept], scaled[kept].astype(np.float32)


class _HourBatches(xgboost.DataIter):
    """Hands the tables of hours to XGBoost one hour at a time."""

    def __init__(self, dataset: Dataset, hours: Sequence[int], sequencing: Sequencing) -> None:
        super().__init__()
        self._dataset = dataset
        self._hours = hours
        self._sequencing = sequencing
        self._position = 0

    def next(self, input_data: Callable) -> bool:
        while self._position < len(self._hours):
            hour = self._hours[self._position]
            self._position += 1
            table, targets = hour_table(self._dataset, hour, self._sequencing)
            if len(table) > 0:
                names = list(self._dataset.feature_columns)
                input_data(data=table, label=targets, feature_names=names)
                return True
        return False

    def reset(self) -> None:
        self._position = 0


def split_table(
    dataset: Dataset, hours: Sequence[int], sequencing: Sequencing
) -> tuple[np.ndarray, np.ndarray]:
    """Return the feature rows and the targets of the predicted events of `hours`, as one table.

    Raises:
        ValueError: If a file holds rows of another type than the first hour.
    """
    tables = [hour_table(dataset, hour, sequencing) for hour in hours]
    return np.concatenate([table for table, _ in tables]), np.concatenate(
        [targets for _, targets in tables]
    )


def table_bytes(dataset: Dataset, sequencing: Sequencing) -> int:
    """Return the host memory of the tables of all hours of `dataset`, at most."""
    events = np.diff(dataset.hour_event)
    predicted = len(sequencing.prediction_positions)
    rows = sum(sequencing.sequence_count(int(count)) * predicted for count in events)
    return rows * (len(dataset.feature_columns) + 1) * np.dtype(np.float32).itemsize


def score(
    booster: xgboost.Booster,
    tables: Iterable[tuple[np.ndarray, np.ndarray]],
    names: list[str],
    rounds: int,
    huber_delta: float,
) -> dict[str, float]:
    """Return the scores of the first `rounds` rounds of `booster` on tables of feature rows.

    Each table holds the feature rows and the targets of some events, as `hour_table` returns
    them; `names` are the names of the feature columns. The loss is the Huber loss with
    threshold `huber_delta`, as in the training of the networks.
    """
    metrics = RunningMetrics(torch.device("cpu"))
    for table, targets in tables:
        if len(table) == 0:
            continue
        matrix = xgboost.DMatrix(table, feature_names=names)
        prediction = torch.from_numpy(booster.predict(matrix, iteration_range=(0, rounds)))
        target = torch.from_numpy(targets)
        loss = functional.huber_loss(prediction, target, reduction="none", delta=huber_delta)
        metrics.add(loss, prediction, target, torch.ones_like(target))
    return metrics.result()


def train_run(
    cfg: dict[str, Any],
    data: dict[str, Any],
    *,
    seed: int = 1,
    preprocessed_dir: Path = PREPROCESSED_DIR,
    runs_dir: Path = RUNS_DIR,
) -> Path:
    """Train the trees, score their best round on every split, and return the run directory.

    The tables of all splits are read once and held in host memory when they take at most the
    configured `table_gb`; otherwise XGBoost is handed one hour at a time. Boosting stops when
    the validation loss has not improved for the configured rounds. The run directory,
    `runs_dir/<UTC start time>/`, holds `config.json` with the settings, the builds and the
    hours of each split, `metrics.jsonl` with the best round and the scores of each split, and
    the trees of the best round and those before it in `model.json`. The splits are scored with
    the Huber loss of the configured threshold `huber_delta`.

    Raises:
        FileNotFoundError: If a named build does not exist.
        ValueError: If a build is not named while its category holds several, the builds do
            not fit each other or the settings, or the settings are invalid.
        FileExistsError: If a run directory of the same second exists.
    """
    params = dict(cfg["params"], seed=seed)
    device = torch.device(params.get("device", "cpu"))
    builds, dataset = open_dataset(data, device, preprocessed_dir)
    predict_every = cfg["predict_every"] or dataset.target_stride
    if predict_every % dataset.target_stride != 0:
        raise ValueError(
            f"predict_every {predict_every} is not a multiple of the target stride "
            f"{dataset.target_stride}"
        )
    sequencing = Sequencing(cfg["seq_len"], predict_every, cfg["burn_in_events"])
    settings = {"model": "gbt", "cfg": cfg, "data": data, "seed": seed}
    run_dir = start_run(runs_dir, settings, builds, dataset)

    hours = {split: list(dataset.splits[split]) for split in Split}
    names = list(dataset.feature_columns)
    max_bin = params.get("max_bin")
    tables: dict[Split, list[tuple[np.ndarray, np.ndarray]]] = {}
    if table_bytes(dataset, sequencing) <= cfg["table_gb"] * 2**30:
        tables = {split: [split_table(dataset, hours[split], sequencing)] for split in Split}
        (features, targets), (held_features, held_targets) = (
            tables[split][0] for split in (Split.TRAIN, Split.VALIDATION)
        )
        train = xgboost.QuantileDMatrix(
            features, label=targets, feature_names=names, max_bin=max_bin
        )
        validation = xgboost.QuantileDMatrix(
            held_features, label=held_targets, feature_names=names, ref=train
        )
    else:
        train = xgboost.QuantileDMatrix(
            _HourBatches(dataset, hours[Split.TRAIN], sequencing), max_bin=max_bin
        )
        validation = xgboost.QuantileDMatrix(
            _HourBatches(dataset, hours[Split.VALIDATION], sequencing), ref=train
        )
    logger.info("run %s: gbt on %d training rows", run_dir, train.num_row())
    history: dict[str, Any] = {}
    # The booster returned keeps the rounds up to the best one and records it
    stopping = EarlyStopping(rounds=cfg["early_stopping_rounds"], save_best=True)
    booster = xgboost.train(
        params,
        train,
        num_boost_round=cfg["max_rounds"],
        evals=[(validation, Split.VALIDATION.value)],
        evals_result=history,
        callbacks=[stopping],
        verbose_eval=False,
    )
    rounds = booster.num_boosted_rounds()
    boosted = len(next(iter(history[Split.VALIDATION.value].values())))
    logger.info("boosting stopped after %d rounds, the best is %d", boosted, rounds)
    booster.save_model(run_dir / "model.json")

    line: dict[str, Any] = {"rounds": rounds}
    for split in Split:
        by_hour = (hour_table(dataset, hour, sequencing) for hour in hours[split])
        line[split.value] = score(
            booster, tables.get(split, by_hour), names, rounds, cfg["huber_delta"]
        )
        logger.info(
            "%s: loss %.5f, correlation %.4f, sign accuracy %.4f",
            split.value,
            line[split.value]["loss"],
            line[split.value]["correlation"],
            line[split.value]["sign_accuracy"],
        )
    (run_dir / "metrics.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    return run_dir
