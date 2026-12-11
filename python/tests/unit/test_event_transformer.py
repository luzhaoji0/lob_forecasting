import pytest
import torch
from support import BATCH_SIZE, EVENT_COLUMNS, PREDICTION_POSITIONS, SEQ_LEN, network_hp, predict

from lob_forecasting.event_transformer import EventTransformer

# Tests run the block mask without compiling, which FlexAttention warns about
pytestmark = pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")


@pytest.fixture
def model() -> EventTransformer:
    torch.manual_seed(0)
    hp = network_hp("event_transformer", sliding_window_size=4)
    return EventTransformer(3, EVENT_COLUMNS, SEQ_LEN, **hp).eval()


def test_prediction_for_each_predicted_event(
    model: EventTransformer, inputs: dict[str, torch.Tensor]
) -> None:
    prediction = predict(model, inputs)

    assert prediction.shape == (BATCH_SIZE, len(PREDICTION_POSITIONS))
    assert prediction.isfinite().all()


def test_prediction_ignores_later_events(
    model: EventTransformer, inputs: dict[str, torch.Tensor]
) -> None:
    changed = {**inputs, "events": inputs["events"].clone()}
    changed["events"][:, 32:, 1:] += 1.0
    changed["events"][:, 32:, 0] = (changed["events"][:, 32:, 0] + 1) % 3

    before, after = predict(model, inputs), predict(model, changed)

    assert torch.equal(before[:, :2], after[:, :2])
    assert not torch.allclose(before[:, 2], after[:, 2])


@pytest.mark.parametrize(("event", "reaches"), [(24, False), (25, True), (31, True)])
def test_prediction_depends_on_the_events_within_reach(
    model: EventTransformer, inputs: dict[str, torch.Tensor], event: int, reaches: bool
) -> None:
    # Two layers with a window of 4 reach 6 events back: the event predicted at 31 sees 25..31
    assert model.encoder.receptive_field == 6
    changed = {**inputs, "events": inputs["events"].clone()}
    changed["events"][:, event, 1:] += 1.0

    before, after = predict(model, inputs)[:, 1], predict(model, changed)[:, 1]

    assert torch.equal(before, after) != reaches


def test_prediction_ignores_the_features(
    model: EventTransformer, inputs: dict[str, torch.Tensor]
) -> None:
    changed = {**inputs, "features": 1.0 - inputs["features"]}

    assert torch.equal(predict(model, inputs), predict(model, changed))


def test_head_below_the_kernel_minimum_is_rejected() -> None:
    with pytest.raises(ValueError, match="gives heads of 4"):
        EventTransformer(3, EVENT_COLUMNS, 64, **network_hp("event_transformer", heads=4))


def test_sequence_length_off_the_mask_blocks_is_rejected() -> None:
    with pytest.raises(ValueError, match="sequence length 100 is not a multiple of 64"):
        EventTransformer(3, EVENT_COLUMNS, 100, **network_hp("event_transformer"))
