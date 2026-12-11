import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch
from support import (
    CPU,
    FEATURE_STRIDE,
    QUANTILES,
    TARGET_SCALE,
    TARGET_STRIDE,
    WHOLE,
    loader_hour,
    store_builds,
)

from lob_forecasting.data import (
    Batch,
    Dataset,
    Scaling,
    SequenceLoader,
    Sequencing,
    Split,
    find_build,
)


def positions(batch: Batch, dataset: Dataset) -> list[list[tuple[int, int]]]:
    """The (hour, position in hour) of every event of every sequence."""
    names = dataset.event_columns
    hours = batch.events[..., names.index("at_best")].int()
    events = batch.events[..., names.index("side")].int()
    return [
        list(zip(h.tolist(), e.tolist(), strict=True)) for h, e in zip(hours, events, strict=True)
    ]


def loader(
    dataset: Dataset,
    split: Split,
    sequencing: Sequencing,
    batch_size: int,
    shard_bytes: int = WHOLE,
    generator: torch.Generator | None = None,
) -> SequenceLoader:
    """A loader that shuffles and drops the last batch with a generator."""
    return SequenceLoader(
        dataset,
        split,
        sequencing,
        batch_size=batch_size,
        shuffle=generator is not None,
        drop_last=generator is not None,
        generator=generator,
        device=CPU,
        shard_bytes=shard_bytes,
    )


def feature_ranks(dataset: Dataset, rows: list[tuple[int, int]]) -> torch.Tensor:
    """The ranks a shard holds for the first two features of the loader rows `(row, hour)`."""
    values = torch.tensor([[row, hour, 2.0] for row, hour in rows])
    return dataset.scaling.rank_features(values)[:, :2].half().float()


@pytest.mark.parametrize(
    ("sequence", "burn_in", "every", "first", "count", "advance"),
    [
        (128, 0, 1, 0, 128, 128),
        (128, 0, 5, 0, 26, 130),
        (4096, 254, 10, 260, 384, 3840),
        (8, 3, 2, 4, 2, 4),
    ],
)
def test_prediction_positions_follow_the_burn_in(
    sequence: int, burn_in: int, every: int, first: int, count: int, advance: int
) -> None:
    sequencing = Sequencing(sequence, every, burn_in)

    offsets = sequencing.prediction_positions

    assert (offsets[0], len(offsets), sequencing.advance_events) == (
        first,
        count,
        advance,
    )
    assert all(later - earlier == every for earlier, later in pairwise(offsets))
    # The first predicted event of the next sequence follows the last of this one
    assert offsets[0] + advance - offsets[-1] == every


def test_sequence_without_a_predicted_event_is_rejected() -> None:
    with pytest.raises(ValueError, match="has no predicted event"):
        Sequencing(seq_len=8, burn_in_events=8, predict_every=2)


def test_predicted_events_are_those_of_sequences_cut_in_order() -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    # Hours of 12 and 11 events hold three sequences and two
    assert [sequencing.sequence_count(events) for events in (12, 11, 3)] == [3, 2, 0]
    assert sequencing.predicted_events(12).tolist() == [0, 2, 4, 6, 8, 10]
    assert sequencing.predicted_events(11).tolist() == [0, 2, 4, 6]
    assert Sequencing(8, 2, burn_in_events=3).predicted_events(15).tolist() == [4, 6, 8, 10]
    assert sequencing.predicted_events(3).tolist() == []


def test_load_splits_the_hours_in_time_order(dataset: Dataset) -> None:
    assert dataset.splits == {
        Split.TRAIN: range(2),
        Split.VALIDATION: range(2, 3),
        Split.TEST: range(3, 4),
    }
    assert dataset.hour_start_ms[0] == 1_767_225_600_000
    assert dataset.num_event_types == 3
    assert (dataset.feature_stride, dataset.target_stride) == (FEATURE_STRIDE, TARGET_STRIDE)
    assert dataset.event_columns == (
        "event_type",
        "side",
        "log_depth",
        "log_size",
        "log_gap_ms",
        "mid_change",
        "at_best",
    )
    # A feature row follows every second event and a target every event
    assert dataset.hour_event.tolist() == [0, 12, 23, 35, 47]
    assert dataset.hour_feature_row.tolist() == [0, 6, 12, 18, 24]
    assert dataset.hour_target_row.tolist() == [0, 12, 23, 35, 47]


def test_load_scales_the_real_valued_columns_with_the_training_hours(dataset: Dataset) -> None:
    names = dataset.event_columns
    scaling = dataset.scaling

    # Hours 0 and 1 hold positions 0..11 and 0..10 with mid_change = position % 5
    train = np.concatenate([np.arange(12) % 5, np.arange(11) % 5])
    column = names.index("mid_change")
    assert scaling.event_mean[column] == pytest.approx(train.mean())
    assert scaling.event_std[column] == pytest.approx(train.std())
    # A column without spread keeps a std of 1
    assert (
        scaling.event_mean[names.index("log_size")],
        scaling.event_std[names.index("log_size")],
    ) == (1.0, 1.0)
    for categorical in ("side", "at_best"):
        assert (
            scaling.event_mean[names.index(categorical)],
            scaling.event_std[names.index(categorical)],
        ) == (0.0, 1.0)


def test_scaling_is_fitted_on_first_use_and_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = []
    fit = Scaling.fit
    monkeypatch.setattr(
        Scaling, "fit", classmethod(lambda _cls, *args: fits.append(args[3]) or fit(*args))
    )
    hours = {f"2026-01-01/0{index}": loader_hour(index, 12) for index in range(3)}
    builds = store_builds(tmp_path, hours)

    dataset = Dataset.from_builds(builds, CPU, 1, 1, TARGET_SCALE, *QUANTILES)

    assert fits == []
    assert dataset.scaling is dataset.scaling
    # The one fit read the training hours
    assert fits == [range(1)]


def test_load_keeps_the_quantiles_of_the_training_features(dataset: Dataset) -> None:
    quantiles = dataset.scaling.feature_quantiles[dataset.feature_columns.index("spread")]

    # Hours 0 and 1 hold rows 0..5 each with spread = row: lowest 0, middle 3, highest 5
    assert (len(quantiles), quantiles[0], quantiles[128], quantiles[256]) == (257, 0.0, 3.0, 5.0)


def test_features_are_ranked_among_the_training_rows(dataset: Dataset) -> None:
    values = torch.tensor(
        [[-1.0, 0.0, 2.0], [2.0, 1.0, 2.0], [5.0, 3.0, 2.0], [9.0, 0.0, torch.nan]]
    )

    ranks = dataset.scaling.rank_features(values)

    # The training rows hold spread 0..5 twice, imbalance_1_level of 0 or 1 and a scale of 2 but for
    # one 0. A value has the share of the rows below it, 1 above them all, and 0.5 when missing
    assert ranks.tolist() == [
        [0.0, 0.0, 12 / 256],
        [82 / 256, 0.5, 12 / 256],
        [222 / 256, 1.0, 12 / 256],
        [1.0, 0.0, 0.5],
    ]


def test_load_divides_the_targets_by_the_target_scale(dataset: Dataset) -> None:
    shard = dataset.load_shard([0, 1], CPU)

    hour_0, hour_1 = shard.targets[:12], shard.targets[12:23]

    # The target of event 2 of hour 0 is missing, and the first feature row of hour 1, which
    # events 0 and 1 read, has a scale of 0
    assert hour_0.nan_to_num(-1.0).tolist() == [0, 0.5, -1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5]
    assert hour_1.nan_to_num(-1.0).tolist() == [-1, -1, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10]


def test_batches_cut_each_hour_into_sequences(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    batches = list(loader(dataset, Split.TRAIN, sequencing, 3))

    # Hour 0 has 12 events and hour 1 has 11: three sequences and two; the last batch is padded
    assert [positions(batch, dataset) for batch in batches] == [
        [[(0, e) for e in range(s, s + 4)] for s in (0, 4, 8)],
        [[(1, e) for e in range(s, s + 4)] for s in (0, 4)] + [[(0, e) for e in range(4)]],
    ]
    assert batches[0].events[..., 0].tolist() == [[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2]]
    # Predicted events 0 and 2 of a sequence that starts at s have targets s and s + 2
    assert (batches[0].targets * 2).tolist() == [[0, 0], [4, 6], [8, 10]]
    assert (batches[1].targets * 2).tolist() == [[0, 12], [14, 16], [0, 0]]
    # Two targets are missing, and the last sequence is padding
    assert batches[0].weight.tolist() == [[1, 0], [1, 1], [1, 1]]
    assert batches[1].weight.tolist() == [[0, 1], [1, 1], [0, 0]]


def test_features_are_the_row_of_the_predicted_event(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    train = list(loader(dataset, Split.TRAIN, sequencing, 3))
    validation = next(iter(loader(dataset, Split.VALIDATION, sequencing, 3)))

    # Predicted events 0 and 2 of a sequence that starts at s read rows s/2 and s/2 + 1
    first = feature_ranks(dataset, [(row, 0) for row in range(6)])
    assert torch.equal(train[0].features[..., :2], first.reshape(3, 2, 2))
    second = feature_ranks(dataset, [(row, 1) for row in range(4)])
    assert torch.equal(train[1].features[:2, :, :2], second.reshape(2, 2, 2))
    assert torch.equal(validation.features[0, :, :2], feature_ranks(dataset, [(0, 2), (1, 2)]))


def test_event_between_two_feature_rows_reads_the_earlier_one(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=1)

    batch = next(iter(loader(dataset, Split.TRAIN, sequencing, 3)))

    # Events 2r and 2r + 1 read feature row r, and each event has its own target
    rows = [(event // 2, 0) for event in range(12)]
    assert torch.equal(batch.features[..., :2], feature_ranks(dataset, rows).reshape(3, 4, 2))
    assert (batch.targets * 2).tolist() == [[0, 1, 0, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    assert batch.weight.tolist() == [[1, 1, 0, 1], [1, 1, 1, 1], [1, 1, 1, 1]]


def test_event_with_a_missing_input_is_not_predicted(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    batch = next(iter(loader(dataset, Split.VALIDATION, sequencing, 3)))

    # Feature row 3, which event 6 reads, and event 8 hold a missing value
    assert batch.weight.tolist() == [[1, 1], [1, 0], [0, 1]]
    assert (batch.targets * 2).tolist() == [[20, 22], [24, 0], [0, 30]]


def test_shuffled_batches_hold_each_sequence_once(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)
    generator = torch.Generator().manual_seed(3)

    batches = list(loader(dataset, Split.TRAIN, sequencing, 2, generator=generator))

    sequences = [tuple(sequence) for batch in batches for sequence in positions(batch, dataset)]
    assert len(sequences) == len(set(sequences)) == 4
    assert all(batch.weight.shape == (2, 2) for batch in batches)
    # Every sequence starts on a predicted event of its hour
    assert all(sequence[0][1] % 2 == 0 for sequence in sequences)


@pytest.mark.parametrize("mapped", [False, True])
def test_hour_is_read_as_its_files_hold_it(dataset: Dataset, mapped: bool) -> None:
    stored = dataset.read_hour(1, mapped=mapped)

    assert (len(stored.events), len(stored.features), len(stored.targets)) == (11, 6, 11)
    assert stored.features["spread"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert stored.targets["mid_change_10_fills"].tolist() == list(range(10, 21))


def test_shard_holds_its_hours_in_the_given_order(dataset: Dataset) -> None:
    shard = dataset.load_shard([1, 3, 2], CPU)

    assert shard.hour_event.tolist() == [0, 11, 23, 35]
    assert shard.hour_feature_row.tolist() == [0, 6, 12]
    assert shard.hour_target_row.tolist() == [0, 11, 23]
    held = shard.features[[0, 5, 6, 11, 12], :2].float()
    assert torch.equal(held, feature_ranks(dataset, [(0, 1), (5, 1), (0, 3), (5, 3), (0, 2)]))
    # The first target of hour 1 has a scale of 0
    assert (shard.targets[[0, 11, 23]].nan_to_num(-0.5) * 2).tolist() == [-1.0, 30.0, 20.0]


def sequence_records(batches: list[Batch], dataset: Dataset) -> list[tuple]:
    """Positions, features and targets of each sequence that is not padding, in batch order."""
    return [
        (tuple(sequence), rows.tolist(), targets.tolist())
        for batch in batches
        for sequence, rows, targets, weight in zip(
            positions(batch, dataset),
            batch.features,
            batch.targets,
            batch.weight,
            strict=True,
        )
        if weight.any()
    ]


def test_shards_of_one_hour_give_the_sequences_of_the_whole_split(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)
    hour = max(dataset.hour_bytes(hour) for hour in range(2))

    whole = list(loader(dataset, Split.TRAIN, sequencing, 2))
    sharded = list(loader(dataset, Split.TRAIN, sequencing, 2, shard_bytes=hour))

    assert sequence_records(sharded, dataset) == sequence_records(whole, dataset)
    # Each shard pads its last batch: hour 0 has three sequences
    assert [batch.weight.any(1).tolist() for batch in sharded] == [
        [True, True],
        [True, False],
        [True, True],
    ]


def test_shuffled_shards_hold_the_sequences_of_the_whole_split(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)
    hour = max(dataset.hour_bytes(hour) for hour in range(2))

    # The same seed draws the same start of the cut in both
    whole = loader(dataset, Split.TRAIN, sequencing, 1, generator=torch.Generator().manual_seed(3))
    sharded = loader(dataset, Split.TRAIN, sequencing, 1, hour, torch.Generator().manual_seed(3))

    records = [
        sorted(map(repr, sequence_records(list(each), dataset))) for each in (whole, sharded)
    ]
    assert records[0] == records[1]
    assert len(records[0]) == len(set(records[0]))


def test_split_that_fits_a_shard_is_loaded_once_and_others_on_each_pass(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads = []
    load_shard = Dataset.load_shard
    monkeypatch.setattr(
        Dataset,
        "load_shard",
        lambda *args: loads.append(list(args[1])) or load_shard(*args),
    )
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)
    hour = max(dataset.hour_bytes(hour) for hour in range(2))
    whole = loader(dataset, Split.TRAIN, sequencing, 2)
    sharded = loader(dataset, Split.TRAIN, sequencing, 2, shard_bytes=hour)

    for _ in range(2):
        list(whole)
        list(sharded)

    assert loads == [[0, 1], [0], [1], [0], [1]]


def test_hour_larger_than_a_shard_is_rejected(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    with pytest.raises(ValueError, match=r"2026-01-01T00:00:00\+00:00 takes 252 bytes"):
        loader(dataset, Split.TRAIN, sequencing, 2, shard_bytes=100)


def test_predict_every_off_the_target_stride_is_rejected(tmp_path: Path) -> None:
    hours = {f"2026-01-01/0{index}": loader_hour(index, 12, target_stride=2) for index in range(3)}
    builds = store_builds(tmp_path, hours, target_stride=2)
    dataset = Dataset.from_builds(builds, CPU, 1, 1, TARGET_SCALE, *QUANTILES)
    sequencing = Sequencing(seq_len=6, burn_in_events=0, predict_every=3)

    with pytest.raises(ValueError, match="not a multiple of the target stride 2"):
        loader(dataset, Split.TRAIN, sequencing, 1)


def test_builds_with_different_depth_limits_are_rejected(
    tmp_path: Path,
) -> None:
    hours = {f"2026-01-01/0{index}": loader_hour(index, 12) for index in range(3)}
    builds = store_builds(tmp_path, hours)
    path = builds.features / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["grid"]["max_depth_ticks"] = 10
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="differ in their depth limit"):
        Dataset.from_builds(builds, CPU, 1, 1, TARGET_SCALE, *QUANTILES)


def test_hour_with_rows_off_its_events_is_rejected(
    tmp_path: Path,
) -> None:
    hours = {f"2026-01-01/0{index}": loader_hour(index, 12) for index in range(3)}
    events, features, targets = hours["2026-01-01/01"]
    hours["2026-01-01/01"] = (events, features[:-1], targets)
    builds = store_builds(tmp_path, hours)

    message = "12 events, which is 6 rows of features at stride 2, but its features have 5"
    with pytest.raises(ValueError, match=message):
        Dataset.from_builds(builds, CPU, 1, 1, TARGET_SCALE, *QUANTILES)


def test_too_few_hours_for_the_splits_are_rejected(
    tmp_path: Path,
) -> None:
    hours = {f"2026-01-01/0{index}": loader_hour(index, 12) for index in range(2)}
    builds = store_builds(tmp_path, hours)

    with pytest.raises(ValueError, match="2 stored hours do not hold"):
        Dataset.from_builds(builds, CPU, 1, 1, TARGET_SCALE, *QUANTILES)


def test_find_build_needs_a_name_when_several_are_stored(
    tmp_path: Path,
) -> None:
    builds = store_builds(tmp_path, {"2026-01-01/00": loader_hour(0, 12)})
    other = tmp_path / "events" / "ffffffff"
    other.mkdir()
    (other / "config.json").write_text("{}", encoding="utf-8")

    assert find_build(tmp_path, "features") == builds.features
    assert find_build(tmp_path, "events", "ffffffff") == other
    with pytest.raises(ValueError, match=r"holds 2 builds \(0a1b2c3d, ffffffff\)"):
        find_build(tmp_path, "events")
    with pytest.raises(FileNotFoundError, match="is not a build"):
        find_build(tmp_path, "events", "00000000")


def test_target_scale_off_the_features_is_rejected(tmp_path: Path) -> None:
    hours = {f"2026-01-01/0{index}": loader_hour(index, 12) for index in range(3)}
    builds = store_builds(tmp_path, hours)

    with pytest.raises(ValueError, match="target scale spread_5 is not a feature column"):
        Dataset.from_builds(builds, CPU, 1, 1, "spread_5", *QUANTILES)
