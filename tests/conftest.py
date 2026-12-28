from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="retention-"))
small = {"CENTRES": 250, "TRIES": 2, "TIMES": 30, "YEARS": 300, "FOLDS": 2, "TREES": 40, "WORKERS": 2, "ARTIFACTS": HOME / "artifacts", "REPORTS": HOME / "reports"}
os.environ.update({f"RETENTION_{k}": str(v) for k, v in small.items()})  # before the program is read, because it takes its settings from here
os.environ.update({f"RETENTION_{k}": str(HOME / "raw") for k in ("TELEPHONE", "AIRLINE", "CAMPAIGN", "SHOP")})
sys.path.insert(0, str(Path(__file__).parent))

import pytest  # noqa: E402

import small_data  # noqa: E402
from retention_intelligence import pipeline, settings, tuning, uplift  # noqa: E402


@pytest.fixture(scope="session")
def files():
    return small_data.write(settings.TELEPHONE)


@pytest.fixture(scope="session")
def world(files):
    """The invented world after all steps."""
    tuning.SMALL, tuning.FOLDS = 150, 2
    uplift.CausalMachine.ridges = (100.0,)
    for step in pipeline.STEPS:
        if step != "evals":
            pipeline.STEPS[step]()
    return files
