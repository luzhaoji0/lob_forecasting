import json
from pathlib import Path

import pytest
import xgboost
from support import FEATURE_STRIDE, TARGET_SCALE

from lob_forecasting.config import DATA, resolve
from lob_forecasting.data import Scaling
from lob_forecasting.gbt import train_run


# Tables held in memory at once, and tables handed over one hour at a time
@pytest.fixture(scope="module", params=[1.0, 0.0], ids=["held", "by_hour"])
def run_dir(
    request: pytest.FixtureRequest, training_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    cfg = resolve("gbt")
    # Only an event with a feature row of its own has its target among its features
    cfg.update(seq_len=64, predict_every=FEATURE_STRIDE, max_rounds=20, early_stopping_rounds=5)
    cfg["table_gb"] = request.param
    cfg["params"]["device"] = "cpu"
    builds = dict.fromkeys(DATA["builds"])
    data = dict(DATA, builds=builds, validation_hours=1, test_hours=1)
    runs_dir = tmp_path_factory.mktemp("gbt") / "runs"
    with pytest.MonkeyPatch.context() as patch:
        # The trees read the features as stored, so a run must not fit the scaling
        patch.setattr(Scaling, "fit", None)
        return train_run(
            cfg,
            data,
            preprocessed_dir=training_root,
            runs_dir=runs_dir,
        )


def test_run_directory_holds_the_three_outputs(run_dir: Path) -> None:
    assert run_dir.parent.name == "runs"
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "config.json",
        "metrics.jsonl",
        "model.json",
    ]


def test_config_records_the_settings_the_builds_and_the_hours(run_dir: Path) -> None:
    record = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))

    assert record["settings"]["model"] == "gbt"
    assert record["settings"]["cfg"]["max_rounds"] == 20
    assert record["settings"]["data"]["target_scale"] == TARGET_SCALE
    assert record["builds"] == {"events": "0a1b2c3d", "features": "0a1b2c3d", "targets": "0a1b2c3d"}
    assert record["hours"]["train"]["hours"] == 3


def test_metrics_hold_the_rounds_and_the_scores_of_each_split(run_dir: Path) -> None:
    (line,) = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()

    metrics = json.loads(line)

    assert metrics.keys() == {"rounds", "train", "validation", "test"}
    assert 1 <= metrics["rounds"] <= 20
    # The saved trees end at the best round, which the model records
    booster = xgboost.Booster(model_file=run_dir / "model.json")
    assert booster.num_boosted_rounds() == metrics["rounds"] == booster.best_iteration + 1
    assert metrics["test"].keys() == {"loss", "correlation", "sign_accuracy"}
    # A feature holds the target, so a few rounds find it
    assert metrics["validation"]["correlation"] > 0.9
    assert metrics["validation"]["sign_accuracy"] == 1.0
