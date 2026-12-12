"""Directories of training runs, one per run, shared by the networks and the trees."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lob_forecasting.data import CATEGORIES, Builds, Dataset, Split

RUNS_DIR = Path("runs")
RUN_NAME_FORMAT = "%Y-%m-%d_%H%M%S"


def build_names(builds: Builds) -> dict[str, str]:
    """Return the directory name of the build of each category."""
    return {category: getattr(builds, category).name for category in CATEGORIES}


def start_run(runs_dir: Path, settings: dict[str, Any], builds: Builds, dataset: Dataset) -> Path:
    """Create the directory of a run, `runs_dir/<UTC start time>/`, and return it.

    Its `config.json` holds the settings, the builds and the hours of each split.

    Raises:
        FileExistsError: If a run directory of the same second exists.
    """
    run_dir = runs_dir / datetime.now(UTC).strftime(RUN_NAME_FORMAT)
    run_dir.mkdir(parents=True)
    record = {
        "settings": settings,
        "builds": build_names(builds),
        "hours": {split: dataset.window(split) for split in Split},
    }
    (run_dir / "config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return run_dir
