"""Dataset of the preprocessed builds, its shards on a device and the loader of its sequences."""

import json
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from torch import Tensor

CATEGORIES = ("events", "features", "targets")
PREPROCESSED_DIR = Path("data/preprocessed")
EVENT_TYPE_COLUMN = "event_type"
CATEGORICAL = "categorical"

# Types of the scaled event and feature values and of the targets in a shard
VALUE_DTYPE = torch.float16
TARGET_DTYPE = torch.float32

# Rank that stands for a missing feature value: the median
MISSING_FEATURE_RANK = 0.5


class Split(StrEnum):
    """Part of the hours that sequences are drawn from. The parts follow each other in time."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True)
class Builds:
    """Directories of the builds a run reads, one per category."""

    events: Path
    features: Path
    targets: Path


@dataclass(frozen=True)
class Scaling:
    """Statistics of the training split that event and feature columns are scaled with.

    An event column is held as `(value - mean) / std`. Categorical event columns have mean 0
    and std 1, as does the std of a column that does not vary. A feature column is held as the
    rank of its value: the share of the training rows below it, between 0 and 1.
    """

    event_mean: list[float]
    event_std: list[float]
    # Quantiles of each feature column over the training split, at the probabilities
    # i / intervals, [feature columns][intervals + 1]
    feature_quantiles: list[list[float]]

    def rank_features(self, values: Tensor) -> Tensor:
        """Return the rank of each feature value, `[rows, feature columns]`.

        The rank is the share of the training rows below the value, interpolated between the
        quantiles of its column: 0 up to the lowest training value and 1 above the highest. A
        value that many training rows share has the share of the rows below them. A missing
        value has `MISSING_FEATURE_RANK`.
        """
        quantiles = torch.tensor(self.feature_quantiles, device=values.device)
        return _ranks(values, quantiles)

    @classmethod
    def fit(
        cls,
        files: dict[str, tuple[Path, ...]],
        dtypes: dict[str, np.dtype],
        categorical: Collection[str],
        hours: range,
        device: torch.device,
        quantile_intervals: int,
        quantile_sample_rows: int,
    ) -> Self:
        """Return the scaling of the event and feature columns of `hours`, read one at a time.

        The event columns named in `categorical` keep mean 0 and std 1. The quantiles are taken
        at the probabilities `i / quantile_intervals`, from every n-th feature row, with n
        chosen so that between `quantile_sample_rows` and twice as many rows are used.

        Raises:
            ValueError: If a file holds rows of another type than its category in `dtypes`, or
                in a byte order that is not native.
        """
        names = _model_columns(dtypes["events"])
        moments = _Moments(len(names), device)
        for hour in hours:
            rows = _load_rows(files["events"][hour], dtypes["events"], device)
            moments.add(_values(rows, dtypes["events"]))
        mean, std = moments.mean_std()
        kept = torch.tensor([name in categorical for name in names]).to(mean.device)

        # Every `step`-th row of every hour, so that an hour weighs as many rows as it holds
        counts = [len(np.load(files["features"][hour], mmap_mode="r")) for hour in hours]
        step = max(1, sum(counts) // quantile_sample_rows)
        sample = []
        for hour in hours:
            rows = _load_rows(files["features"][hour], dtypes["features"], device)
            sample.append(_values(rows, dtypes["features"])[::step])
        return cls(
            event_mean=torch.where(kept, 0.0, mean).tolist(),
            event_std=torch.where(kept, 1.0, std).tolist(),
            feature_quantiles=_quantiles(torch.cat(sample), quantile_intervals),
        )


@dataclass(frozen=True)
class StoredHour:
    """Rows of one hour as its files hold them."""

    events: np.ndarray
    features: np.ndarray
    targets: np.ndarray


@dataclass(frozen=True)
class Shard:
    """Hours of a dataset on one device.

    Event values are scaled and feature values ranked as the dataset's scaling describes; a
    missing event value is 0. A target is divided by the unscaled value of the dataset's target
    scale column in the latest feature row at its event. It is NaN when missing, when that
    value is not positive, and when its event or that feature row holds a missing value.
    """

    # [events, event columns], the event type first
    events: Tensor
    # Ranks, [feature rows, feature columns]
    features: Tensor
    # [target rows]
    targets: Tensor
    # First event of each hour, followed by the total, [hours + 1]
    hour_event: Tensor
    # First feature row and first target row of each hour, [hours]
    hour_feature_row: Tensor
    hour_target_row: Tensor


@dataclass(frozen=True)
class Dataset:
    """Hours stored in all three builds of a run.

    Hours are read from their files by `load_shard`. Feature row `r` of an hour follows event
    `feature_stride * r` of that hour, and target `r` follows event `target_stride * r`. An
    event between two feature rows has the features of the earlier one.
    """

    # Event columns of a shard and a batch, the event type first
    event_columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    num_event_types: int
    # Events per feature row and per target
    feature_stride: int
    target_stride: int
    # Event columns that are not scaled
    categorical_events: frozenset[str]
    # Device the scaling is fitted on
    device: torch.device
    # Feature column the targets are divided by
    target_scale: str
    # Intervals between the feature quantiles of the scaling, and the feature rows they are
    # computed from, to within a factor of 2
    quantile_intervals: int
    quantile_sample_rows: int
    hour_start_ms: tuple[int, ...]
    # Positions in `hour_start_ms` of the hours of each split
    splits: dict[Split, range]
    # File of each hour, by category
    files: dict[str, tuple[Path, ...]]
    # Row type of each category
    dtypes: dict[str, np.dtype]
    # First event, first feature row and first target row of each hour, followed by the
    # totals, [hours + 1]
    hour_event: np.ndarray
    hour_feature_row: np.ndarray
    hour_target_row: np.ndarray

    @classmethod
    def from_builds(
        cls,
        builds: Builds,
        device: torch.device,
        validation_hours: int,
        test_hours: int,
        target_scale: str,
        quantile_intervals: int,
        quantile_sample_rows: int,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> Self:
        """Return the dataset of the hours stored in all three builds.

        Only hours from `start_ms` (inclusive) to `end_ms` (exclusive), in ms since the epoch,
        are indexed. The last `test_hours` hours are the test split, the `validation_hours`
        before them the validation split, and the rest the training split. The scaling is
        fitted on `device` when it is first used.

        Raises:
            ValueError: If the builds differ in source, tick or depth limit, a file holds rows
                of another type than the first hour, an hour has rows that do not match its
                events, too few hours are stored for the splits, or `target_scale` is not a
                feature column.
        """
        configs = {
            category: json.loads((getattr(builds, category) / "config.json").read_text("utf-8"))
            for category in CATEGORIES
        }
        feature_stride, target_stride = _strides(configs)
        stored = {category: _hours(getattr(builds, category)) for category in CATEGORIES}
        starts = _common_starts(stored, start_ms, end_ms)
        splits = _splits(len(starts), validation_hours, test_hours)
        files = {
            category: tuple(stored[category][start] for start in starts) for category in CATEGORIES
        }
        dtypes = {
            category: np.load(files[category][0], mmap_mode="r").dtype for category in CATEGORIES
        }
        feature_columns = tuple(dtypes["features"].names or ())
        if target_scale not in feature_columns:
            raise ValueError(f"target scale {target_scale} is not a feature column")
        hour_event, hour_feature_row, hour_target_row = _offsets(
            files, dtypes, feature_stride, target_stride
        )
        event_type_field = next(
            item for item in configs["events"]["fields"] if item["name"] == EVENT_TYPE_COLUMN
        )
        return cls(
            event_columns=_model_columns(dtypes["events"]),
            feature_columns=feature_columns,
            num_event_types=max(event_type_field["values"].values()) + 1,
            feature_stride=feature_stride,
            target_stride=target_stride,
            categorical_events=frozenset(_categorical_columns(configs["events"])),
            device=device,
            target_scale=target_scale,
            quantile_intervals=quantile_intervals,
            quantile_sample_rows=quantile_sample_rows,
            hour_start_ms=tuple(starts),
            splits=splits,
            files=files,
            dtypes=dtypes,
            hour_event=hour_event,
            hour_feature_row=hour_feature_row,
            hour_target_row=hour_target_row,
        )

    @cached_property
    def scaling(self) -> Scaling:
        """Scaling of the event and feature columns, fitted on the training hours.

        The training hours are read one at a time on first use, and the result is kept.

        Raises:
            ValueError: If a file holds rows in a byte order that is not native.
        """
        hours = self.splits[Split.TRAIN]
        return Scaling.fit(
            self.files,
            self.dtypes,
            self.categorical_events,
            hours,
            self.device,
            self.quantile_intervals,
            self.quantile_sample_rows,
        )

    def window(self, split: Split) -> dict[str, object]:
        """Return the first and last hour of a split, as UTC times, and their number."""
        hours = self.splits[split]
        first, last = (
            datetime.fromtimestamp(self.hour_start_ms[hour] / 1000, UTC).isoformat()
            for hour in (hours[0], hours[-1])
        )
        return {"first_hour": first, "last_hour": last, "hours": len(hours)}

    def hour_bytes(self, hour: int) -> int:
        """Return the device memory of the hour at position `hour` in a shard."""
        events = int(self.hour_event[hour + 1] - self.hour_event[hour])
        feature_rows = int(self.hour_feature_row[hour + 1] - self.hour_feature_row[hour])
        targets = int(self.hour_target_row[hour + 1] - self.hour_target_row[hour])
        event_bytes = len(self.event_columns) * VALUE_DTYPE.itemsize
        feature_bytes = len(self.feature_columns) * VALUE_DTYPE.itemsize
        return events * event_bytes + feature_rows * feature_bytes + targets * TARGET_DTYPE.itemsize

    def read_hour(self, hour: int, *, mapped: bool = False) -> StoredHour:
        """Return the rows of the hour at position `hour`, as its files hold them.

        With `mapped` the files are mapped into memory, and only the rows that are then taken
        from the arrays are read.

        Raises:
            ValueError: If a file holds rows of another type than the first hour.
        """
        return StoredHour(
            events=_read(self.files["events"][hour], self.dtypes["events"], mapped),
            features=_read(self.files["features"][hour], self.dtypes["features"], mapped),
            targets=_read(self.files["targets"][hour], self.dtypes["targets"], mapped),
        )

    def load_shard(self, hours: Sequence[int], device: torch.device) -> Shard:
        """Return the shard of the hours at positions `hours` on `device`, in the given order.

        The hours are read from their files one at a time, so host memory holds the rows of
        one hour.

        Raises:
            ValueError: If a file holds rows of another type than the first hour.
        """
        events_dtype, features_dtype, targets_dtype = (self.dtypes[name] for name in CATEGORIES)
        chosen = np.asarray(hours, dtype=np.int64)
        hour_event, hour_feature_row, hour_target_row = (
            np.concatenate([[0], np.cumsum(first[chosen + 1] - first[chosen])])
            for first in (self.hour_event, self.hour_feature_row, self.hour_target_row)
        )

        scaling = self.scaling
        events = torch.empty(
            (int(hour_event[-1]), len(scaling.event_mean)), dtype=VALUE_DTYPE, device=device
        )
        features = torch.empty(
            (int(hour_feature_row[-1]), len(scaling.feature_quantiles)),
            dtype=VALUE_DTYPE,
            device=device,
        )
        targets = torch.empty(int(hour_target_row[-1]), dtype=TARGET_DTYPE, device=device)
        event_mean, event_std, quantiles = (
            torch.tensor(values, device=device)
            for values in (scaling.event_mean, scaling.event_std, scaling.feature_quantiles)
        )
        for position, hour in enumerate(hours):
            stored = self.read_hour(hour)
            values = _values(_row_bytes(stored.events, device), events_dtype)
            span = slice(int(hour_event[position]), int(hour_event[position + 1]))
            events[span] = _scaled(values, event_mean, event_std)
            event_missing = values.isnan().any(dim=1)

            rows = _row_bytes(stored.features, device)
            values = _values(rows, features_dtype)
            span = slice(int(hour_feature_row[position]), int(hour_feature_row[position + 1]))
            features[span] = _ranks(values, quantiles)
            feature_missing = values.isnan().any(dim=1)
            scale = _field(rows, features_dtype, self.target_scale).float()

            target = _values(_row_bytes(stored.targets, device), targets_dtype)[:, 0]
            # The event each target follows and the latest feature row at that event
            event = torch.arange(len(target), device=device) * self.target_stride
            row = event // self.feature_stride
            usable = (scale[row] > 0.0) & ~feature_missing[row] & ~event_missing[event]
            span = slice(int(hour_target_row[position]), int(hour_target_row[position + 1]))
            targets[span] = torch.where(usable, target / scale[row], torch.nan)
        return Shard(
            events=events,
            features=features,
            targets=targets,
            hour_event=torch.from_numpy(hour_event).to(device),
            hour_feature_row=torch.from_numpy(hour_feature_row[:-1]).to(device),
            hour_target_row=torch.from_numpy(hour_target_row[:-1]).to(device),
        )


def open_dataset(
    data: dict[str, Any], device: torch.device, preprocessed_dir: Path = PREPROCESSED_DIR
) -> tuple[Builds, Dataset]:
    """Return the builds named in the data configuration and the dataset of their hours.

    The scaling is fitted on `device` when it is first used.

    Raises:
        FileNotFoundError: If a named build does not exist.
        ValueError: If a build is not named while its category holds several, or the builds
            do not fit each other, the splits or the target scale.
    """
    builds = Builds(
        **{
            category: find_build(preprocessed_dir, category, data["builds"][category])
            for category in CATEGORIES
        }
    )
    dataset = Dataset.from_builds(
        builds,
        device,
        data["validation_hours"],
        data["test_hours"],
        data["target_scale"],
        data["quantile_intervals"],
        data["quantile_sample_rows"],
        _ms(data["start"]),
        _ms(data["end"]),
    )
    return builds, dataset


def find_build(root: Path, category: str, name: str | None = None) -> Path:
    """Return the directory of a build of `category` (`events`, `features` or `targets`).

    `name` may be left out when the category holds one build.

    Raises:
        FileNotFoundError: If the named build does not exist.
        ValueError: If no name is given and the category does not hold exactly one build.
    """
    if name is not None:
        build = root / category / name
        if not (build / "config.json").is_file():
            raise FileNotFoundError(f"{build} is not a build")
        return build
    found = sorted(config.parent for config in (root / category).glob("*/config.json"))
    if len(found) != 1:
        names = ", ".join(build.name for build in found) or "none"
        raise ValueError(f"{root / category} holds {len(found)} builds ({names}); name one")
    return found[0]


@dataclass(frozen=True)
class Sequencing:
    """Rule for cutting an hour into sequences and choosing the predicted events of a sequence.

    A sequence is `seq_len` consecutive events of one hour. Its predicted events are every
    `predict_every`-th event of the sequence, counted from its first, that lies at least
    `burn_in_events` after its start. Consecutive sequences start `advance_events` apart, so
    that each predicted event belongs to one sequence.

    Raises:
        ValueError: If `predict_every` is below 1, `burn_in_events` is negative, or a sequence
            holds no predicted event.
    """

    seq_len: int
    predict_every: int
    burn_in_events: int = 0

    def __post_init__(self) -> None:
        if self.predict_every < 1 or self.burn_in_events < 0:
            raise ValueError("predict_every must be at least 1 and burn_in_events at least 0")
        if not self.prediction_positions:
            raise ValueError(
                f"a sequence of {self.seq_len} events has no predicted event after a burn-in of "
                f"{self.burn_in_events} with one predicted event in {self.predict_every}"
            )

    @property
    def prediction_positions(self) -> list[int]:
        """Positions of the predicted events in a sequence, from 0."""
        first = -(-self.burn_in_events // self.predict_every) * self.predict_every
        return list(range(first, self.seq_len, self.predict_every))

    @property
    def advance_events(self) -> int:
        """Events from the start of one sequence to the start of the next."""
        return len(self.prediction_positions) * self.predict_every

    def sequence_count(self, events: int) -> int:
        """Return the number of sequences cut in order from an hour of `events` events."""
        return max(0, (events - self.seq_len) // self.advance_events + 1)

    def predicted_events(self, events: int) -> np.ndarray:
        """Return the events that sequences cut in order predict in an hour of `events` events."""
        steps = np.arange(self.sequence_count(events) * len(self.prediction_positions))
        return self.prediction_positions[0] + self.predict_every * steps


@dataclass(frozen=True)
class Batch:
    """Sequences of one step."""

    # Scaled event columns, the event type first, [batch, seq_len, event columns]
    events: Tensor
    # Rank of each feature at each predicted event, [batch, predictions, features]
    features: Tensor
    # Scaled targets, 0 where there is none, [batch, predictions]
    targets: Tensor
    # 0 where a predicted event has no target or its sequence is padding, else 1,
    # [batch, predictions]
    weight: Tensor
    # Positions of the predicted events in a sequence, [predictions]
    prediction_positions: Tensor


class SequenceLoader:
    """Iterates the sequences of one split in batches of `batch_size`, from shards of its hours.

    A shard is a group of hours loaded on `device` that takes at most `shard_bytes`. A split
    that fits in one shard is loaded on the first pass and kept. Otherwise each pass loads its
    shards one after another, the next on a background thread while the current one is used,
    so that two shards of the split are on `device` at a time. Hours are read from their files
    one at a time.

    With `shuffle` the hours are shuffled into new shards on each pass, the sequences of a shard
    are shuffled, and the cut of each hour starts at a random predicted event, drawn from
    `generator` or the default generator. Without it the hours and sequences come in order. With
    `drop_last` the sequences of a shard that do not fill a batch are left out; without it the
    last batch of each shard is padded with sequences of weight 0.

    Raises:
        ValueError: If `predict_every` is not a multiple of the target stride, an hour takes
            more than `shard_bytes`, or a pass holds no batch.
    """

    def __init__(
        self,
        dataset: Dataset,
        split: Split,
        sequencing: Sequencing,
        *,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
        device: torch.device,
        shard_bytes: int,
    ) -> None:
        if sequencing.predict_every % dataset.target_stride != 0:
            raise ValueError(
                f"predict_every {sequencing.predict_every} is not a multiple of the target "
                f"stride {dataset.target_stride}"
            )
        self.hour_sizes = {hour: dataset.hour_bytes(hour) for hour in dataset.splits[split]}
        for hour, size in self.hour_sizes.items():
            if size > shard_bytes:
                start = datetime.fromtimestamp(dataset.hour_start_ms[hour] / 1000, UTC)
                raise ValueError(
                    f"the hour from {start.isoformat()} takes {size} bytes, more than a shard of "
                    f"{shard_bytes}"
                )
        self.dataset = dataset
        self.split = split
        self.sequencing = sequencing
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.generator = generator
        self.device = device
        self.shard_bytes = shard_bytes
        self.prediction_positions = torch.tensor(sequencing.prediction_positions, device=device)
        self._event_offsets = torch.arange(sequencing.seq_len, device=device)
        self._kept_shard: Shard | None = None

    def __iter__(self) -> Iterator[Batch]:
        start_offset = 0
        if self.shuffle:
            count = len(self.sequencing.prediction_positions)
            nth = torch.randint(count, (1,), generator=self.generator, device=self.device)
            start_offset = int(nth) * self.sequencing.predict_every
        batches = 0
        hours = list(self.dataset.splits[self.split])
        if sum(self.hour_sizes.values()) <= self.shard_bytes:
            if self._kept_shard is None:
                self._kept_shard = self.dataset.load_shard(hours, self.device)
            for batch in self._batches(self._kept_shard, start_offset):
                batches += 1
                yield batch
        else:
            groups = self._shard_groups(hours)
            load = self.dataset.load_shard
            with ThreadPoolExecutor(max_workers=1) as worker:
                pending = [worker.submit(load, groups[0], self.device)]
                for following in [*groups[1:], []]:
                    shard = pending.pop().result()
                    if following:
                        pending.append(worker.submit(load, following, self.device))
                    for batch in self._batches(shard, start_offset):
                        batches += 1
                        yield batch
                    # The shard leaves the device before the one after the next is loaded there
                    del shard
        if batches == 0:
            raise ValueError(f"the {self.split} hours hold no batch of {self.batch_size} sequences")

    def _shard_groups(self, hours: list[int]) -> list[list[int]]:
        """Return the hours of each shard of a pass, shuffled with `shuffle`."""
        if self.shuffle:
            order = torch.randperm(len(hours), generator=self.generator, device=self.device)
            hours = [hours[position] for position in order.tolist()]
        groups: list[list[int]] = [[]]
        size = 0
        for hour in hours:
            if groups[-1] and size + self.hour_sizes[hour] > self.shard_bytes:
                groups.append([])
                size = 0
            groups[-1].append(hour)
            size += self.hour_sizes[hour]
        return groups

    def _batches(self, shard: Shard, start_offset: int) -> Iterator[Batch]:
        starts, hours, offsets = self._sequence_starts(shard, start_offset)
        count = len(starts)
        order = torch.arange(count, device=self.device)
        if self.shuffle:
            order = torch.randperm(count, generator=self.generator, device=self.device)
        if self.drop_last:
            count -= count % self.batch_size
        for first in range(0, count, self.batch_size):
            index = order[first : first + self.batch_size]
            yield self._batch(shard, starts, hours, offsets, index)

    def _sequence_starts(self, shard: Shard, start_offset: int) -> tuple[Tensor, Tensor, Tensor]:
        """Return the first event of each sequence, its hour and its place in that hour."""
        length = shard.hour_event[1:] - shard.hour_event[:-1]
        advance = self.sequencing.advance_events
        count = ((length - start_offset - self.sequencing.seq_len) // advance + 1).clamp(min=0)
        hour = torch.repeat_interleave(torch.arange(len(length), device=self.device), count)
        nth = torch.arange(int(count.sum()), device=self.device) - (count.cumsum(0) - count)[hour]
        offset = start_offset + nth * advance
        return shard.hour_event[hour] + offset, hour, offset

    def _batch(
        self, shard: Shard, starts: Tensor, hours: Tensor, offsets: Tensor, index: Tensor
    ) -> Batch:
        """Return the batch of the sequences at `index`, padded with sequences of weight 0."""
        real = torch.ones(self.batch_size, dtype=torch.bool, device=index.device)
        if len(index) < self.batch_size:
            real[len(index) :] = False
            index = torch.cat([index, index.new_zeros(self.batch_size - len(index))])
        event = starts[index, None] + self._event_offsets
        # Place in its hour of each predicted event, then its target and latest feature row
        place = offsets[index, None] + self.prediction_positions
        hour = hours[index, None]
        target_row = shard.hour_target_row[hour] + place // self.dataset.target_stride
        feature_row = shard.hour_feature_row[hour] + place // self.dataset.feature_stride
        targets = shard.targets[target_row]
        weight = targets.isfinite() & real[:, None]
        return Batch(
            events=shard.events[event].float(),
            features=shard.features[feature_row].float(),
            targets=torch.where(weight, targets, 0.0),
            weight=weight.float(),
            prediction_positions=self.prediction_positions,
        )


def make_loaders(
    dataset: Dataset,
    cfg: dict[str, Any],
    generator: torch.Generator,
    device: torch.device,
    shard_bytes: int,
) -> dict[Split, SequenceLoader]:
    """Return a loader per split for the sequencing of the model configuration `cfg`.

    Only the training loader shuffles, with `generator`, and drops the sequences that do not fill
    a batch.

    Raises:
        ValueError: If the sequencing is invalid, `predict_every` is not a multiple of the target
            stride, or an hour takes more than `shard_bytes`.
    """
    sequencing = Sequencing(
        cfg["seq_len"], cfg["predict_every"] or dataset.target_stride, cfg["burn_in_events"]
    )
    return {
        split: SequenceLoader(
            dataset,
            split,
            sequencing,
            batch_size=cfg["batch_size"],
            shuffle=split == Split.TRAIN,
            drop_last=split == Split.TRAIN,
            generator=generator if split == Split.TRAIN else None,
            device=device,
            shard_bytes=shard_bytes,
        )
        for split in Split
    }


def _ms(time: str | None) -> int | None:
    """Return a UTC date or RFC 3339 time in ms since the epoch."""
    if time is None:
        return None
    parsed = datetime.fromisoformat(time)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp() * 1000)


def _hours(build: Path) -> dict[int, Path]:
    """Return the file of each stored hour by its start in ms since the epoch."""
    hours = {}
    for path in build.glob("*/*.npy"):
        start = datetime.strptime(f"{path.parent.name} {path.stem}", "%Y-%m-%d %H")
        hours[int(start.replace(tzinfo=UTC).timestamp()) * 1000] = path
    return hours


def _strides(configs: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """Return the strides of the features and targets builds, after checking the builds agree."""
    events, features, targets = (configs[name] for name in CATEGORIES)
    for key in ("source", "tick"):
        if not events[key] == features[key] == targets[key]:
            raise ValueError(f"the events, features and targets builds differ in {key}")
    if len({config["grid"]["max_depth_ticks"] for config in configs.values()}) != 1:
        raise ValueError("the events, features and targets builds differ in their depth limit")
    return features["grid"]["stride"], targets["grid"]["stride"]


def _common_starts(
    files: dict[str, dict[int, Path]], start_ms: int | None, end_ms: int | None
) -> list[int]:
    """Return the starts of the hours stored in every category within the bounds, in order."""
    return sorted(
        start
        for start in set.intersection(*(set(hours) for hours in files.values()))
        if (start_ms is None or start >= start_ms) and (end_ms is None or start < end_ms)
    )


def _splits(hours: int, validation_hours: int, test_hours: int) -> dict[Split, range]:
    train_hours = hours - validation_hours - test_hours
    if train_hours < 1 or validation_hours < 1 or test_hours < 1:
        raise ValueError(
            f"{hours} stored hours do not hold {validation_hours} validation hours, "
            f"{test_hours} test hours and a training hour"
        )
    return {
        Split.TRAIN: range(train_hours),
        Split.VALIDATION: range(train_hours, train_hours + validation_hours),
        Split.TEST: range(train_hours + validation_hours, hours),
    }


def _offsets(
    files: dict[str, tuple[Path, ...]],
    dtypes: dict[str, np.dtype],
    feature_stride: int,
    target_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the first event, feature row and target row of each hour, then the totals.

    Only the file headers are read.
    """
    counts: dict[str, np.ndarray] = {}
    for category in CATEGORIES:
        rows = []
        for path in files[category]:
            array = np.load(path, mmap_mode="r")
            if array.dtype != dtypes[category]:
                raise ValueError(f"{path} holds rows of {array.dtype}, not {dtypes[category]}")
            rows.append(len(array))
        counts[category] = np.array(rows, dtype=np.int64)
    # A row follows the first event of every stride, so the last stride may be short
    expected = {
        "features": -(-counts["events"] // feature_stride),
        "targets": -(-counts["events"] // target_stride),
    }
    for category, stride in (("features", feature_stride), ("targets", target_stride)):
        for hour in np.flatnonzero(counts[category] != expected[category]):
            raise ValueError(
                f"{files['events'][hour]} has {counts['events'][hour]} events, which is "
                f"{expected[category][hour]} rows of {category} at stride {stride}, but its "
                f"{category} have {counts[category][hour]} rows"
            )
    hour_event, hour_feature_row, hour_target_row = (
        np.concatenate([[0], np.cumsum(counts[category])]) for category in CATEGORIES
    )
    return hour_event, hour_feature_row, hour_target_row


def _categorical_columns(config: dict[str, Any]) -> set[str]:
    """Return the categorical columns listed in the `config.json` of a build."""
    definitions = config.get("fields") or config.get("features") or [config["target"]]
    return {
        definition.get("column", definition["name"])
        for definition in definitions
        if definition["data_type"] == CATEGORICAL
    }


class _Moments:
    """Running mean and standard deviation of each column, over its finite values."""

    def __init__(self, width: int, device: torch.device) -> None:
        self._sums = torch.zeros((3, width), dtype=torch.float64, device=device)

    def add(self, values: Tensor) -> None:
        finite = values.isfinite()
        clean = torch.where(finite, values, 0.0).double()
        self._sums += torch.stack([finite.sum(0).double(), clean.sum(0), (clean * clean).sum(0)])

    def mean_std(self) -> tuple[Tensor, Tensor]:
        """Return the mean and the standard deviation; 1 for a column that does not vary."""
        count, total, squares = self._sums
        count = count.clamp(min=1.0)
        mean = total / count
        std = (squares / count - mean * mean).clamp(min=0.0).sqrt()
        return mean.float(), torch.where(std > 0.0, std, 1.0).float()


def _scaled(values: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return ((values - mean) / std).nan_to_num(0.0)


def _quantiles(values: Tensor, intervals: int) -> list[list[float]]:
    """Return the quantiles of the finite values of each column.

    The quantiles are taken at the probabilities `i / intervals`; a column without a finite
    value has quantiles of 0.
    """
    quantiles = []
    for column in values.unbind(dim=1):
        ordered = column[column.isfinite()].sort().values
        if len(ordered) == 0:
            quantiles.append([0.0] * (intervals + 1))
            continue
        places = torch.linspace(0, len(ordered) - 1, intervals + 1, dtype=torch.float64)
        quantiles.append(ordered[places.round().long().to(ordered.device)].tolist())
    return quantiles


def _ranks(values: Tensor, quantiles: Tensor) -> Tensor:
    """Return the rank of each value among the quantiles of its column, `[rows, columns]`.

    `quantiles` holds the rising quantiles of each column, `[columns][intervals + 1]`.
    """
    intervals = quantiles.shape[1] - 1
    columns = values.T.contiguous()
    # The quantiles below and above each value; a value outside all of them takes the outer two
    above = torch.searchsorted(quantiles, columns).clamp(1, intervals)
    lower = quantiles.gather(1, above - 1)
    width = quantiles.gather(1, above) - lower
    # Quantiles that many rows share have no width; a value there has the share below them
    share = ((columns - lower) / width.clamp(min=torch.finfo(width.dtype).tiny)).clamp(0.0, 1.0)
    ranks = (above - 1 + share) / intervals
    return torch.where(columns.isnan(), MISSING_FEATURE_RANK, ranks).T


def _read(path: Path, dtype: np.dtype, mapped: bool = False) -> np.ndarray:
    array = np.load(path, mmap_mode="r" if mapped else None)
    if array.dtype != dtype:
        raise ValueError(f"{path} holds rows of {array.dtype}, not {dtype}")
    return array


def _load_rows(path: Path, dtype: np.dtype, device: torch.device) -> Tensor:
    """Return the rows of an array file as bytes on `device`, `[rows, row bytes]`.

    Raises:
        ValueError: If the file holds rows of another type than `dtype`.
    """
    return _row_bytes(_read(path, dtype), device)


def _row_bytes(array: np.ndarray, device: torch.device) -> Tensor:
    contiguous = np.ascontiguousarray(array)
    rows = contiguous.view(np.uint8).reshape(len(array), array.dtype.itemsize)
    return torch.from_numpy(rows).to(device)


def _field(rows: Tensor, dtype: np.dtype, name: str) -> Tensor:
    """Return one field of rows held as bytes, in its stored type, `[rows]`.

    Raises:
        ValueError: If the field is not stored in native byte order.
    """
    layout: dict[str, tuple[np.dtype, int]] = {
        key: (value[0], value[1]) for key, value in (dtype.fields or {}).items()
    }
    stored, offset = layout[name]
    if not stored.isnative:
        raise ValueError(f"field {name} is stored as {stored}, which is not native")
    torch_type = torch.from_numpy(np.empty(0, dtype=stored)).dtype
    return rows[:, offset : offset + stored.itemsize].contiguous().view(torch_type)[:, 0]


def _columns(rows: Tensor, dtype: np.dtype, names: tuple[str, ...]) -> Tensor:
    """Return fields of rows held as bytes as float32 columns, `[rows, len(names)]`."""
    return torch.stack([_field(rows, dtype, name).float() for name in names], dim=1)


def _values(rows: Tensor, dtype: np.dtype) -> Tensor:
    """Return every column of rows held as bytes, the event type first, `[rows, columns]`."""
    return _columns(rows, dtype, _model_columns(dtype))


def _model_columns(dtype: np.dtype) -> tuple[str, ...]:
    """Return the columns of a row type, the event type first where there is one."""
    names = dtype.names or ()
    return tuple(name for name in names if name == EVENT_TYPE_COLUMN) + tuple(
        name for name in names if name != EVENT_TYPE_COLUMN
    )
