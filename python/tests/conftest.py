from pathlib import Path

import numpy as np
import pytest
import torch
from support import (
    BATCH_SIZE,
    CPU,
    EVENT_COLUMNS,
    FEATURE_COLUMNS,
    PREDICTION_POSITIONS,
    QUANTILES,
    SEQ_LEN,
    TARGET_SCALE,
    loader_hour,
    store_builds,
)

from lob_forecasting.data import Dataset


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    # Hour 02 is missing, so hours 00-01 and 03-04 are two runs
    hours = {
        "2026-01-01/00": loader_hour(0, 12),
        "2026-01-01/01": loader_hour(1, 11),
        "2026-01-01/03": loader_hour(2, 12),
        "2026-01-01/04": loader_hour(3, 12),
    }
    # The target of event 2 of hour 00 is missing, and the first feature row of hour 01 has a
    # scale of 0. In hour 03, feature row 3 and event 8 hold a missing value
    hours["2026-01-01/00"][2]["mid_change_10_fills"][2] = np.nan
    hours["2026-01-01/01"][1][TARGET_SCALE][0] = 0.0
    hours["2026-01-01/03"][1]["spread"][3] = np.nan
    hours["2026-01-01/03"][0]["log_size"][8] = np.nan
    builds = store_builds(tmp_path, hours)
    return Dataset.from_builds(builds, CPU, 1, 1, TARGET_SCALE, *QUANTILES)


@pytest.fixture
def inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    event_type = torch.randint(3, (BATCH_SIZE, SEQ_LEN, 1), generator=generator).float()
    values = torch.randn((BATCH_SIZE, SEQ_LEN, EVENT_COLUMNS - 1), generator=generator)
    shape = (BATCH_SIZE, len(PREDICTION_POSITIONS), FEATURE_COLUMNS)
    return {
        "events": torch.cat([event_type, values], -1),
        "features": torch.rand(shape, generator=generator),
    }
