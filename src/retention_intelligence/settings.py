"""Every path and every choice a person might want to change, in one place."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("RETENTION_HOME", Path(__file__).resolve().parents[2]))
SQL = ROOT / "sql"
RAW = ROOT / "data" / "raw"
# The folders with the original files. They are read where they are and never copied
TELEPHONE = Path(os.environ.get("RETENTION_TELEPHONE", RAW / "telephone"))  # Client.csv and Record.csv
AIRLINE = Path(os.environ.get("RETENTION_AIRLINE", RAW / "airline"))  # Customer Loyalty History.csv and Customer Flight Activity.csv
CAMPAIGN = Path(os.environ.get("RETENTION_CAMPAIGN", RAW / "campaign"))  # churn-uplift.pq
SHOP = Path(os.environ.get("RETENTION_SHOP", RAW / "shop"))  # h.csv
ARTIFACTS = Path(os.environ.get("RETENTION_ARTIFACTS", ROOT / "artifacts"))
REPORTS = Path(os.environ.get("RETENTION_REPORTS", ROOT / "reports"))
MEMORY = os.environ.get("RETENTION_MEMORY", "1500MB")  # what DuckDB may use
WORKERS = int(os.environ.get("RETENTION_WORKERS", max(1, (os.cpu_count() or 2) // 2)))

SEED = 7
SPLIT = 2026  # the split of the first version of this project, kept so that its results stay comparable
CHURN = 0.02  # customers who leave in a month. The sample holds half leavers on purpose, so the real share has to come from outside

# ---- What the data doesn't say. These are assumptions, and notebook 5 shows what happens when they are wrong. ----
MARGIN = 0.387  # the part of a bill that is left after the costs of serving the customer
HORIZON = 12  # months for which a kept customer counts
DISCOUNT = 0.10  # what money costs in a year
CONTACT = 5.0  # dollars for one contact: the call and the small gift
HOPE = 0.8  # the first version of this project assumed that an offer multiplies the hazard by this
WEATHER = 0.25  # how much a whole year can be worse or better for everybody (standard deviation of the common factor's logarithm)
PORTFOLIO = 100_000  # subscribers
CENTRES = int(os.environ.get("RETENTION_CENTRES", 6000))  # customers whom the final machine remembers. The tests work with fewer
TREES = int(os.environ.get("RETENTION_TREES", 1500))  # at most so many trees in any rival
FOLDS = int(os.environ.get("RETENTION_FOLDS", 5))  # in the race between the models
TRIES = int(os.environ.get("RETENTION_TRIES", 12))  # settings in the search, for each model
TIMES = int(os.environ.get("RETENTION_TIMES", 400))  # bootstrap repetitions
YEARS = int(os.environ.get("RETENTION_YEARS", 10_000))  # invented years for the value at risk
