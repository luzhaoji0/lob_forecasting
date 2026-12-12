import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from lob_forecasting.config import MODELS
from lob_forecasting.data import Builds

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="training needs CUDA")

CPU = torch.device("cpu")
# Shard size that holds every split of the loader tests at once
WHOLE = 1 << 20
# Events per feature row and per target of the stored hours
FEATURE_STRIDE, TARGET_STRIDE = 2, 1
# Quantile intervals and sample rows of the scaling
QUANTILES = (256, 4_000_000)
TARGET_SCALE = "realized_volatility_half_life_500_fills"


# Row types of the three categories, as `lob preprocess` writes them
DTYPES = {
    "events": np.dtype(
        [
            ("event_type", "u1"),
            ("side", "i1"),
            ("log_depth", "<f4"),
            ("log_size", "<f4"),
            ("log_gap_ms", "<f4"),
            ("mid_change", "<f4"),
            ("at_best", "u1"),
        ]
    ),
    "features": np.dtype([("spread", "<f4"), ("imbalance_1_level", "<f4"), (TARGET_SCALE, "<f4")]),
    "targets": np.dtype([("mid_change_10_fills", "<f4")]),
}
CATEGORICAL_COLUMNS = {"event_type", "side", "at_best"}


Hour = tuple[np.ndarray, np.ndarray, np.ndarray]

# Inputs of the network tests
BATCH_SIZE, SEQ_LEN = 2, 64
PREDICTION_POSITIONS = [15, 31, 63]
EVENT_COLUMNS, FEATURE_COLUMNS = 7, 8

HOUR_EVENTS = 640


def network_hp(model: str, **changes: float) -> dict[str, Any]:
    """Settings of `model` from the configuration without dropout, with `changes`."""
    return {**MODELS[model]["hp"], "dropout": 0.0, **changes}


def definitions(dtype: np.dtype) -> list[dict[str, object]]:
    listed: list[dict[str, object]] = []
    for name in dtype.names or ():
        categorical = name in CATEGORICAL_COLUMNS
        definition: dict[str, object] = {
            "name": name,
            "dtype": dtype[name].name,
            "data_type": "categorical" if categorical else "real_valued",
        }
        if name == "event_type":
            definition["values"] = {"submit": 0, "cancel": 1, "fill": 2}
        listed.append(definition)
    return listed


def store_builds(
    root: Path,
    hours: dict[str, Hour],
    feature_stride: int = FEATURE_STRIDE,
    target_stride: int = TARGET_STRIDE,
) -> Builds:
    """Store one build per category; `hours` maps `YYYY-MM-DD/HH` to its three arrays."""
    base = {"source": "vendor/venue/perp/BTC-USD", "tick": 1.0}
    configs = {
        "events": {
            **base,
            "grid": {"max_depth_ticks": 20},
            "fields": definitions(DTYPES["events"]),
        },
        "features": {
            **base,
            "grid": {"max_depth_ticks": 20, "stride": feature_stride},
            "features": definitions(DTYPES["features"]),
        },
        "targets": {
            **base,
            "grid": {"max_depth_ticks": 20, "stride": target_stride},
            "target": definitions(DTYPES["targets"])[0],
        },
    }
    builds = {}
    for position, (category, config) in enumerate(configs.items()):
        build = root / category / "0a1b2c3d"
        build.mkdir(parents=True)
        (build / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for name, arrays in hours.items():
            path = build / f"{name}.npy"
            path.parent.mkdir(exist_ok=True)
            np.save(path, arrays[position])
        builds[category] = build
    return Builds(**builds)


def loader_hour(index: int, count: int, target_stride: int = TARGET_STRIDE) -> Hour:
    """Events that carry their position in `side` and their hour in `at_best`, which are
    categorical; feature rows `(row, hour)` with a target scale of 2; targets
    `10 * hour + row`. A row follows the first event of each stride."""
    events = np.zeros(count, dtype=DTYPES["events"])
    events["event_type"] = np.arange(count) % 3
    events["side"] = np.arange(count)
    events["at_best"] = index
    events["log_size"] = 1.0
    events["mid_change"] = np.arange(count) % 5
    rows = -(-count // FEATURE_STRIDE)
    features = np.zeros(rows, dtype=DTYPES["features"])
    features["spread"] = np.arange(rows)
    features["imbalance_1_level"] = index
    features[TARGET_SCALE] = 2.0
    rows = -(-count // target_stride)
    targets = np.zeros(rows, dtype=DTYPES["targets"])
    targets["mid_change_10_fills"] = 10 * index + np.arange(rows)
    return events, features, targets


def training_hour(seed: int) -> Hour:
    """An hour whose target is the side of its event; `imbalance_1_level` holds the side of the
    event of each feature row."""
    rng = np.random.default_rng(seed)
    events = np.zeros(HOUR_EVENTS, dtype=DTYPES["events"])
    events["event_type"] = rng.integers(0, 3, HOUR_EVENTS)
    events["side"] = rng.choice([-1, 1], HOUR_EVENTS)
    events["log_size"] = rng.exponential(1.0, HOUR_EVENTS)
    rows = -(-HOUR_EVENTS // FEATURE_STRIDE)
    features = np.zeros(rows, dtype=DTYPES["features"])
    features["spread"] = rng.normal(size=rows)
    features["imbalance_1_level"] = events["side"][::FEATURE_STRIDE]
    features[TARGET_SCALE] = 1.0
    targets = np.zeros(-(-HOUR_EVENTS // TARGET_STRIDE), dtype=DTYPES["targets"])
    targets["mid_change_10_fills"] = events["side"][::TARGET_STRIDE]
    return events, features, targets


def predict(model: nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return model(**inputs, prediction_positions=torch.tensor(PREDICTION_POSITIONS))
