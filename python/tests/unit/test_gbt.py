from lob_forecasting.data import Dataset, Sequencing
from lob_forecasting.gbt import hour_table, split_table, table_bytes


def test_hour_table_holds_the_rows_of_the_predicted_events_that_have_a_target(
    dataset: Dataset,
) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    features, targets = hour_table(dataset, 0, sequencing)

    # Sequences predict events 0, 2, ... 10 of hour 0, which read feature rows 0..5 with
    # features (row, hour, scale 2) and have targets event / 2; the target of event 2 is missing
    assert features.tolist() == [[row, 0.0, 2.0] for row in (0.0, 2.0, 3.0, 4.0, 5.0)]
    assert targets.tolist() == [0.0, 2.0, 3.0, 4.0, 5.0]
    # Hour 1 has 11 events, so sequences predict events 0, 2, 4 and 6; the scale of row 0 is 0
    features, targets = hour_table(dataset, 1, sequencing)
    assert features[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert targets.tolist() == [6.0, 7.0, 8.0]
    # In hour 2, feature row 3, which event 6 reads, and event 8 hold a missing value
    features, targets = hour_table(dataset, 2, sequencing)
    assert features[:, 0].tolist() == [0.0, 1.0, 2.0, 5.0]
    assert targets.tolist() == [10.0, 11.0, 12.0, 15.0]


def test_split_table_joins_the_tables_of_its_hours(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    features, targets = split_table(dataset, [0, 1], sequencing)

    assert features[:, 0].tolist() == [0.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0]
    assert targets.tolist() == [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def test_table_bytes_count_every_predicted_event(dataset: Dataset) -> None:
    sequencing = Sequencing(seq_len=4, burn_in_events=0, predict_every=2)

    # Hours of 12, 11, 12 and 12 events hold 3, 2, 3 and 3 sequences of two predicted events,
    # each with three features and a target of four bytes
    assert table_bytes(dataset, sequencing) == 22 * 4 * 4
