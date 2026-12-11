import pytest
import torch
from support import (
    BATCH_SIZE,
    EVENT_COLUMNS,
    FEATURE_COLUMNS,
    PREDICTION_POSITIONS,
    SEQ_LEN,
    network_hp,
    predict,
)

from lob_forecasting.flow_fusion import FlowFusion

# Tests run the block mask without compiling, which FlexAttention warns about
pytestmark = pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")


@pytest.fixture
def model() -> FlowFusion:
    torch.manual_seed(0)
    hp = network_hp("flow_fusion", sliding_window_size=4)
    return FlowFusion(3, EVENT_COLUMNS, FEATURE_COLUMNS, SEQ_LEN, **hp).eval()


def test_prediction_for_each_predicted_event(
    model: FlowFusion, inputs: dict[str, torch.Tensor]
) -> None:
    prediction = predict(model, inputs)

    assert prediction.shape == (BATCH_SIZE, len(PREDICTION_POSITIONS))
    assert prediction.isfinite().all()


def test_prediction_ignores_later_events(
    model: FlowFusion, inputs: dict[str, torch.Tensor]
) -> None:
    changed = {**inputs, "events": inputs["events"].clone()}
    changed["events"][:, 32:, 1:] += 1.0
    changed["events"][:, 32:, 0] = (changed["events"][:, 32:, 0] + 1) % 3

    before, after = predict(model, inputs), predict(model, changed)

    assert torch.equal(before[:, :2], after[:, :2])
    assert not torch.allclose(before[:, 2], after[:, 2])


def test_prediction_reads_the_features_of_its_own_event(
    model: FlowFusion, inputs: dict[str, torch.Tensor]
) -> None:
    changed = {**inputs, "features": inputs["features"].clone()}
    changed["features"][:, 0] = 1.0 - changed["features"][:, 0]

    before, after = predict(model, inputs), predict(model, changed)

    assert torch.equal(before[:, 1:], after[:, 1:])
    assert not torch.allclose(before[:, 0], after[:, 0])


def test_prediction_is_the_head_over_the_summaries_of_both_encoders(
    model: FlowFusion, inputs: dict[str, torch.Tensor]
) -> None:
    positions = torch.tensor(PREDICTION_POSITIONS)

    with torch.no_grad():
        events = model.event_encoder(inputs["events"], positions)
        features = model.feature_encoder(inputs["features"])
        expected = model.head(torch.cat([features, events], dim=-1)).squeeze(-1)

    assert events.shape == (BATCH_SIZE, len(PREDICTION_POSITIONS), 16)
    assert features.shape == (BATCH_SIZE, len(PREDICTION_POSITIONS), 32)
    assert torch.equal(predict(model, inputs), expected)
