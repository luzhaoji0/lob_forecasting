from pathlib import Path

import pytest
from support import store_builds, training_hour


@pytest.fixture(scope="session")
def training_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Preprocessed root of five hours whose target the events and the features hold."""
    root = tmp_path_factory.mktemp("preprocessed")
    hours = {f"2026-01-01/0{index}": training_hour(index) for index in range(5)}
    store_builds(root, hours)
    return root
