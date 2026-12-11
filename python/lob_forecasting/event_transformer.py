"""Sliding-window transformer that predicts the target from the events of a sequence."""

import torch
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

# The compiled FlexAttention kernel rejects a head smaller than 16
MIN_ATTENTION_HEAD_WIDTH = 16


def rotation(length: int, attention_head_width: int, rotary_base: float) -> tuple[Tensor, Tensor]:
    """Return the cosine and sine of the rotary angle of each position, `[length, head / 2]`.

    Pair `i` of a head turns by `rotary_base ** (-i / pairs)` radians per position.
    """
    half = attention_head_width // 2
    frequency = rotary_base ** (-torch.arange(half) / half)
    angle = torch.arange(length)[:, None] * frequency
    return angle.cos(), angle.sin()


def _rotate(x: Tensor, rotation: tuple[Tensor, Tensor]) -> Tensor:
    cos, sin = (part.to(x.dtype) for part in rotation)
    first, second = x.chunk(2, dim=-1)
    return torch.cat([first * cos + second * sin, second * cos - first * sin], dim=-1)


class EventEmbedding(nn.Module):
    """Token of each event: its other columns joined with an embedding of its event type."""

    def __init__(
        self, num_event_types: int, event_columns: int, width: int, event_type_width: int
    ) -> None:
        super().__init__()
        self.event_type = nn.Embedding(num_event_types, event_type_width)
        self.project = nn.Linear(event_columns - 1 + event_type_width, width)

    def forward(self, events: Tensor) -> Tensor:
        """Return the tokens, `[batch, seq_len, width]`. The first column is the event type."""
        event_type = self.event_type(events[..., 0].long())
        return self.project(torch.cat([events[..., 1:], event_type], dim=-1))


class SlidingWindowAttention(nn.Module):
    """Multi-head self-attention within a block mask, with rotary positions."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width)

    def forward(self, x: Tensor, rotation: tuple[Tensor, Tensor], mask: BlockMask) -> Tensor:
        """Return the attended values of `x`, `[batch, seq_len, width]`."""
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        query, key = _rotate(query, rotation), _rotate(key, rotation)
        attended = flex_attention(query, key, value, block_mask=mask)
        return self.proj(attended.transpose(1, 2).reshape(batch, length, width))


class SlidingWindowTransformerBlock(nn.Module):
    """Pre-norm transformer block: sliding-window attention, then a GELU MLP, with residuals."""

    def __init__(self, width: int, heads: int, mlp_ratio: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = SlidingWindowAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_ratio * width), nn.GELU(), nn.Linear(mlp_ratio * width, width)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, rotation: tuple[Tensor, Tensor], mask: BlockMask) -> Tensor:
        """Return the block's output for `x`, `[batch, seq_len, width]`."""
        x = x + self.dropout(self.attn(self.norm1(x), rotation, mask))
        return x + self.dropout(self.mlp(self.norm2(x)))


class EventEncoder(nn.Module):
    """Summary of the events up to each predicted event, `[batch, predictions, width]`.

    Sliding-window transformer blocks run over the tokens of the events of a sequence.

    Raises:
        ValueError: If `width` does not split into `heads` even heads of at least
            `MIN_ATTENTION_HEAD_WIDTH`, or `seq_len` is not a multiple of `attention_block_events`.
    """

    def __init__(
        self,
        num_event_types: int,
        event_columns: int,
        seq_len: int,
        width: int,
        layers: int,
        heads: int,
        sliding_window_size: int,
        rotary_base: float,
        attention_block_events: int,
        mlp_ratio: int,
        event_type_width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        head = width // heads
        if width % heads != 0 or head % 2 != 0 or head < MIN_ATTENTION_HEAD_WIDTH:
            raise ValueError(
                f"width {width} with {heads} heads gives heads of {head}; a head must be even "
                f"and at least {MIN_ATTENTION_HEAD_WIDTH}"
            )
        if seq_len % attention_block_events != 0:
            raise ValueError(
                f"sequence length {seq_len} is not a multiple of {attention_block_events}"
            )
        self.seq_len = seq_len
        self.sliding_window_size = sliding_window_size
        self.attention_block_events = attention_block_events
        self.out_width = width
        cos, sin = rotation(seq_len, head, rotary_base)
        self.rotary_cos: Tensor
        self.rotary_sin: Tensor
        self.register_buffer("rotary_cos", cos, persistent=False)
        self.register_buffer("rotary_sin", sin, persistent=False)
        self.embedding = EventEmbedding(num_event_types, event_columns, width, event_type_width)
        self.blocks = nn.ModuleList(
            SlidingWindowTransformerBlock(width, heads, mlp_ratio, dropout) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self._mask: BlockMask | None = None

    @property
    def receptive_field(self) -> int:
        """Events before a predicted event that its summary can depend on, through every layer."""
        return len(self.blocks) * (self.sliding_window_size - 1)

    def forward(self, events: Tensor, prediction_positions: Tensor) -> Tensor:
        """Return the summary at each predicted event, `[batch, predictions, width]`.

        Args:
            events: Columns of each event, the event type first, `[batch, seq_len, event columns]`.
            prediction_positions: Positions of the predicted events in a sequence, `[predictions]`.
        """
        mask = self.attention_mask(events.device)
        tokens = self.embedding(events)
        angles = (self.rotary_cos, self.rotary_sin)
        for block in self.blocks:
            tokens = block(tokens, angles, mask)
        return self.norm(tokens[:, prediction_positions])

    def attention_mask(self, device: torch.device) -> BlockMask:
        """Return the mask that lets each event attend to itself and the events before it.

        The window holds `sliding_window_size` events. The mask is kept per block of
        `attention_block_events` queries and keys, and a block wholly outside the window is not
        computed. Built on first use and again after a move to another device.
        """
        if self._mask is None or self._mask.kv_num_blocks.device != device:
            window = self.sliding_window_size

            def in_window(_batch: Tensor, _head: Tensor, query: Tensor, key: Tensor) -> Tensor:
                return (key <= query) & (query - key < window)

            self._mask = create_block_mask(
                in_window,
                None,
                None,
                self.seq_len,
                self.seq_len,
                device=device,
                BLOCK_SIZE=self.attention_block_events,
            )
        return self._mask

    def compile_parts(self) -> None:
        """Compile each block on its own, so that a change to one recompiles only that one."""
        for block in self.blocks:
            block.compile()


class EventTransformer(nn.Module):
    """Predictor of the target at the predicted events of a sequence, from its events.

    An `EventEncoder` followed by a regression head.

    Raises:
        ValueError: If `width` does not split into `heads` even heads of at least
            `MIN_ATTENTION_HEAD_WIDTH`, or `seq_len` is not a multiple of `attention_block_events`.
    """

    def __init__(
        self,
        num_event_types: int,
        event_columns: int,
        seq_len: int,
        width: int,
        layers: int,
        heads: int,
        sliding_window_size: int,
        rotary_base: float,
        attention_block_events: int,
        mlp_ratio: int,
        event_type_width: int,
        output_head_width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = EventEncoder(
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
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_width, output_head_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_head_width, 1),
        )

    def forward(self, events: Tensor, features: Tensor, prediction_positions: Tensor) -> Tensor:
        """Return the prediction at each predicted event, `[batch, predictions]`.

        Args:
            events: Columns of each event, the event type first, `[batch, seq_len, event columns]`.
            features: Not read.
            prediction_positions: Positions of the predicted events in a sequence, `[predictions]`.
        """
        return self.head(self.encoder(events, prediction_positions)).squeeze(-1)

    def compile_parts(self) -> None:
        """Compile each block and the head on its own."""
        self.encoder.compile_parts()
        self.head.compile()
