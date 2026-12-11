"""Perceptron that predicts the target from the feature ranks at each predicted event."""

from itertools import pairwise

import torch
from torch import Tensor, nn


class PiecewiseLinearEncoding(nn.Module):
    """Encoding of a value between 0 and 1 by its place among `bins` equal bins.

    A value gives one number per bin: 1 for a bin below it, 0 for a bin above it, and the share
    of its own bin that lies below it.
    """

    starts: Tensor

    def __init__(self, bins: int) -> None:
        super().__init__()
        self.bins = bins
        self.register_buffer("starts", torch.arange(bins, dtype=torch.float32), persistent=False)

    def forward(self, values: Tensor) -> Tensor:
        """Return the encoding of values `[..., columns]`, `[..., columns * bins]`."""
        # Half precision does not resolve a value within a bin
        with torch.autocast(values.device.type, enabled=False):
            place = values.float()[..., None] * self.bins - self.starts
            return place.clamp(0.0, 1.0).flatten(-2)


class FeatureEncoder(nn.Module):
    """Summary of the feature ranks at each predicted event, `[batch, predictions, width]`.

    A piecewise linear encoding with `bins` bins of each rank, then `layers` linear layers with
    GELU.

    Raises:
        ValueError: If `bins` or `layers` is below 1.
    """

    def __init__(
        self,
        feature_columns: int,
        bins: int,
        width: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if bins < 1 or layers < 1:
            raise ValueError(f"a feature encoder needs a bin and a layer, not {bins} and {layers}")
        self.out_width = width
        self.encoding = PiecewiseLinearEncoding(bins)
        sizes = [feature_columns * bins, *([width] * layers)]
        self.layers = nn.Sequential(
            *(
                part
                for inputs, outputs in pairwise(sizes)
                for part in (nn.Linear(inputs, outputs), nn.GELU(), nn.Dropout(dropout))
            )
        )

    def forward(self, features: Tensor) -> Tensor:
        """Return the summary of ranks `[batch, predictions, features]`."""
        return self.layers(self.encoding(features))


class FeaturePerceptron(nn.Module):
    """Predictor of the target at the predicted events of a sequence, from their feature ranks.

    A `FeatureEncoder` followed by a regression head.

    Raises:
        ValueError: If `feature_bins` or `feature_layers` is below 1.
    """

    def __init__(
        self,
        feature_columns: int,
        feature_bins: int,
        feature_width: int,
        feature_layers: int,
        output_head_width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = FeatureEncoder(
            feature_columns, feature_bins, feature_width, feature_layers, dropout
        )
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_width, output_head_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_head_width, 1),
        )

    def forward(self, events: Tensor, features: Tensor, prediction_positions: Tensor) -> Tensor:
        """Return the prediction at each predicted event, `[batch, predictions]`.

        Args:
            events: Not read.
            features: Rank of each feature at each predicted event, between 0 and 1,
                `[batch, predictions, features]`.
            prediction_positions: Not read.
        """
        return self.head(self.encoder(features)).squeeze(-1)

    def compile_parts(self) -> None:
        """Compile the encoder and the head on their own."""
        self.encoder.compile()
        self.head.compile()
