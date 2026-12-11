"""Data settings of a training run."""

from typing import Any

DATA: dict[str, Any] = {
    # Build directory names under the preprocessed root; None when the category holds one
    "builds": {"events": None, "features": None, "targets": None},
    # UTC date or RFC 3339 time; start inclusive, end exclusive, None for unbounded
    "start": None,
    "end": None,
    "validation_hours": 24,
    "test_hours": 24,
    # Feature column the target is divided by: a past-only volatility at the same grid point.
    # A prediction times the column's live value is the target in price units.
    "target_scale": "realized_volatility_half_life_500_fills",
    # Device memory of one shard of hours. A split that fits in one shard is loaded once and
    # kept. A larger one is read from disk in shards on each pass, the next loaded while the
    # current one is used, so that two of its shards are on the device at a time.
    "shard_gb": 1.5,
}
