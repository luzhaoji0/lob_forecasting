"""Data, model and training settings of a training run."""

from copy import deepcopy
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
        "batch_size": 128,
        "seq_len": 2048,
        "predict_every": 1,
        # Events at the start of a sequence that are not predicted: the receptive field of the
        # layers, so every predicted event sees a full window in each
        "burn_in_events": 254,
        "lr": 3e-4,
        "weight_decay": 0.01,
        # Error of a scaled target beyond which the loss grows linearly instead of quadratically
        "huber_delta": 1.0,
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
        "batch_size": 2048,
        "seq_len": 128,
        "predict_every": 1,
        "burn_in_events": 0,
        "lr": 3e-4,
        "weight_decay": 0.01,
        # Error of a scaled target beyond which the loss grows linearly instead of quadratically
        "huber_delta": 1.0,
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
        "batch_size": 2048,
        "seq_len": 128,
        "predict_every": 1,
        "burn_in_events": 0,
        "lr": 3e-4,
        "weight_decay": 0.01,
        # Error of a scaled target beyond which the loss grows linearly instead of quadratically
        "huber_delta": 1.0,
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
    "gbt": {
        # The rows are those of the events that sequences of these settings predict
        "seq_len": 128,
        "predict_every": 50,
        "burn_in_events": 0,
        # Host memory the rows of all splits may take when held at once; beyond it XGBoost is
        # handed one hour at a time
        "table_gb": 1.0,
        "max_rounds": 1000,
        # Rounds without a lower validation loss before boosting stops
        "early_stopping_rounds": 50,
        # Huber threshold the splits are scored with, in units of the scaled target
        "huber_delta": 1.0,
        # Parameters of XGBoost
        "params": {
            "objective": "reg:pseudohubererror",
            "huber_slope": 1.0,
            "eval_metric": "mphe",
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 256,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
        },
    },
}

NETWORK_TRAINING: dict[str, Any] = {
    "max_epochs": 20,
    # Epochs without a lower validation loss before training stops
    "early_stopping_patience": 2,
    # Share of the lowest validation loss so far by which a new one must be lower to count
    "early_stopping_min_improvement": 0.001,
    # Optimizer steps between two points of the per-step curves
    "log_every_steps": 10,
    # GPU memory the process may take
    "gpu_memory_gb": 9.0,
}


def resolve(model: str) -> dict[str, Any]:
    """Return a copy of the configuration of `model`.

    Raises:
        KeyError: If `model` is not in `MODELS`.
    """
    if model not in MODELS:
        raise KeyError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    return deepcopy(MODELS[model])
