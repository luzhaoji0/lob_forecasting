import pytest
import torch
from support import BATCH_SIZE, FEATURE_COLUMNS, PREDICTION_POSITIONS, network_hp, predict

from lob_forecasting.feature_perceptron import FeaturePerceptron, PiecewiseLinearEncoding


@pytest.fixture
def model() -> FeaturePerceptron:
    torch.manual_seed(0)
    return FeaturePerceptron(FEATURE_COLUMNS, **network_hp("feature_perceptron")).eval()


def test_prediction_for_each_predicted_event(
    model: FeaturePerceptron, inputs: dict[str, torch.Tensor]
) -> None:
    prediction = predict(model, inputs)

    assert prediction.shape == (BATCH_SIZE, len(PREDICTION_POSITIONS))
    assert prediction.isfinite().all()


def test_prediction_reads_the_features_of_its_own_event(
    model: FeaturePerceptron, inputs: dict[str, torch.Tensor]
) -> None:
    changed = {**inputs, "features": inputs["features"].clone()}
    changed["features"][:, 0] = 1.0 - changed["features"][:, 0]

    before, after = predict(model, inputs), predict(model, changed)

    assert torch.equal(before[:, 1:], after[:, 1:])
    assert not torch.allclose(before[:, 0], after[:, 0])


def test_prediction_ignores_the_events(
    model: FeaturePerceptron, inputs: dict[str, torch.Tensor]
) -> None:
    changed = {**inputs, "events": inputs["events"] + 1.0}

    assert torch.equal(predict(model, inputs), predict(model, changed))


def test_encoder_without_a_layer_is_rejected() -> None:
    with pytest.raises(ValueError, match="needs a bin and a layer, not 16 and 0"):
        FeaturePerceptron(FEATURE_COLUMNS, **network_hp("feature_perceptron", feature_layers=0))


def test_piecewise_linear_encoding_places_a_value_among_equal_bins() -> None:
    encoding = PiecewiseLinearEncoding(4)

    encoded = encoding(torch.tensor([[0.375, 0.0], [1.0, 0.5], [-1.0, 2.0]]))

    # Per bin: 1 below the value, the share below it of the bin it lies in, 0 above it
    assert encoded.tolist() == [
        [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    ]
