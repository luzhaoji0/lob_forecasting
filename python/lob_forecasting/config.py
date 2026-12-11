"""Data and model settings of a training run."""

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
    # A feature value is ranked among quantiles of the training rows at the probabilities
    # i / quantile_intervals, computed from about quantile_sample_rows of those rows
    "quantile_intervals": 256,
    "quantile_sample_rows": 4_000_000,
    # Device memory of one shard of hours. A split that fits in one shard is loaded once and
    # kept. A larger one is read from disk in shards on each pass, the next loaded while the
    # current one is used, so that two of its shards are on the device at a time.
    "shard_gb": 1.5,
}

MODELS: dict[str, dict[str, Any]] = {
    "event_transformer": {
        "hp": {
            "width": 16,
            "layers": 2,
            "heads": 1,
            # Events each event attends to, itself included, in every layer
            "sliding_window_size": 128,
            # Pair i of an attention head turns by rotary_base ** (-i / pairs) radians per event
            "rotary_base": 100.0,
            # Events per block of the attention mask: a block wholly outside the window is not
            # computed, and the sequence length is a multiple of it
            "attention_block_events": 64,
            "mlp_ratio": 2,
            "event_type_width": 4,
            "output_head_width": 32,
            "dropout": 0.1,
        },
    },
    "feature_perceptron": {
        "hp": {
            # Bins of the piecewise linear encoding of the rank of each feature
            "feature_bins": 16,
            "feature_width": 32,
            "feature_layers": 1,
            "output_head_width": 32,
            "dropout": 0.1,
        },
    },
    "flow_fusion": {
        "hp": {
            "width": 16,
            "layers": 2,
            "heads": 1,
            # Events each event attends to, itself included, in every layer
            "sliding_window_size": 128,
            # Pair i of an attention head turns by rotary_base ** (-i / pairs) radians per event
            "rotary_base": 100.0,
            # Events per block of the attention mask: a block wholly outside the window is not
            # computed, and the sequence length is a multiple of it
            "attention_block_events": 64,
            "mlp_ratio": 2,
            "event_type_width": 4,
            "feature_bins": 16,
            "feature_width": 32,
            "feature_layers": 1,
            "output_head_width": 32,
            "dropout": 0.1,
        },
    },
}
