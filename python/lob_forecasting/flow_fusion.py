"""FlowFusion: the event transformer and the feature perceptron joined before one head."""

import torch
from torch import Tensor, nn

from lob_forecasting.event_transformer import EventEncoder
from lob_forecasting.feature_perceptron import FeatureEncoder


class FlowFusion(nn.Module):
    """Predictor of the target at the predicted events of a sequence, from events and features.

    An `EventEncoder` reads the events of the sequence and a `FeatureEncoder` the feature ranks
    at each predicted event. Their summaries are joined before a regression head.

    Raises:
        ValueError: If `width` does not split into `heads` even heads of at least
            `MIN_ATTENTION_HEAD_WIDTH`, `seq_len` is not a multiple of `attention_block_events`,
            or `feature_bins` or `feature_layers` is below 1.
    """

    def __init__(
        self,
        num_event_types: int,
        event_columns: int,
        feature_columns: int,
        seq_len: int,
        width: int,
        layers: int,
        heads: int,
        sliding_window_size: int,
        rotary_base: float,
        attention_block_events: int,
        mlp_ratio: int,
        event_type_width: int,
        feature_bins: int,
        feature_width: int,
        feature_layers: int,
        output_head_width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.event_encoder = EventEncoder(
            num_event_types=num_event_types,
            event_columns=event_columns,
            seq_len=seq_len,
            width=width,
            layers=layers,
            heads=heads,
            sliding_window_size=sliding_window_size,
            rotary_base=rotary_base,
            attention_block_events=attention_block_events,
            mlp_ratio=mlp_ratio,
            event_type_width=event_type_width,
            dropout=dropout,
        )
        self.feature_encoder = FeatureEncoder(
            feature_columns, feature_bins, feature_width, feature_layers, dropout
        )
        joined = self.feature_encoder.out_width + self.event_encoder.out_width
        self.head = nn.Sequential(
            nn.Linear(joined, output_head_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_head_width, 1),
        )

    def forward(self, events: Tensor, features: Tensor, prediction_positions: Tensor) -> Tensor:
        """Return the prediction at each predicted event, `[batch, predictions]`.

        Args:
            events: Columns of each event, the event type first, `[batch, seq_len, event columns]`.
            features: Rank of each feature at each predicted event, between 0 and 1,
                `[batch, predictions, features]`.
            prediction_positions: Positions of the predicted events in a sequence, `[predictions]`.
        """
        summaries = [
            self.feature_encoder(features),
            self.event_encoder(events, prediction_positions),
        ]
        return self.head(torch.cat(summaries, dim=-1)).squeeze(-1)

    def compile_parts(self) -> None:
        """Compile each block, the feature encoder and the head on its own."""
        self.event_encoder.compile_parts()
        self.feature_encoder.compile()
        self.head.compile()
