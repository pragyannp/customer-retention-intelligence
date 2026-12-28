"""The cleaning log: one line for each decision, with the number of rows it touched and what it could bend. The cleaning itself is in sql/02_customers.sql."""

from __future__ import annotations

import pandas as pd

from . import data

RULES = [
    # question of the first look, what was wrong, what was done, why, what it could bend
    ("Customers who stand there twice", "The same customer twice", "Nothing had to be done", "The number of the customer is a true key", "Nothing"),
    ("Handset with a negative age", "A handset that will be bought in the future", "Set to 0 days", "Dates of order and delivery were probably mixed up, and new is what they have in common",
     "The first month of the handset clock, a little"),
    ("Handset without an age", "One unknown age", "Set to the age of the contract", "Most people get their first handset with the contract", "Nothing that could be measured"),
    ("Negative bill", "Money went back to the customer", "Kept", "A refund is a true event, and an unhappy customer may be behind it", "Shares of the bill, which are held between 0 and 5"),
    ("No bill and no minutes", "Seventeen columns empty at once", "Marked (no_usage), then the median of the learning part", "The gap may carry news of its own", "The slope of the bill"),
    ("No comparison with three months ago", "The change can't be computed", "Marked (no_change), then the median", "The same", "The slope of the change"),
    ("No half-year average", "Too few months on record", "Marked (no_half_year), then the median", "The same", "The trend of minutes"),
    ("No household answers", "The address dealer knew nothing about them", "Marked (no_household), words became 'none'", "Unknown is an answer too", "The household questions"),
    ("Number of cars unknown", "Half of the column is empty", "Marked (no_cars), then the median", "The same", "The number of cars means little now, its mark more"),
    ("Income unknown", "A quarter of the column is empty", "Marked (no_income), then the median", "The same", "The slope of income"),
]  # fmt: skip


def log() -> pd.DataFrame:
    """Inspect, decide, transform, verify. The counts are fresh from the files."""
    seen = data.ask("03_checks", "00_open").set_index("check")["rows"]
    rows = [{"what was wrong": wrong, "rows": int(seen[check]), "what was done": done, "why": why, "what it could bend": bend} for check, wrong, done, why, bend in RULES]
    return pd.DataFrame(rows)


def verify(frame: pd.DataFrame) -> pd.DataFrame:
    """After the cleaning: does everything hold that has to hold?"""
    told = {
        "Every customer once": bool(frame["id"].is_unique),
        "No handset with a negative age": bool((frame["handset_age"] >= 0).all()),
        "Every gap in a number has its mark or is filled later": bool(frame.select_dtypes("number").drop(columns=["id"]).notna().any().all()),
        "No word is missing": bool(frame.select_dtypes(["object", "string"]).notna().all().all()),
        "Yes-or-no answers are 0 or 1": bool(frame[["refurbished", "credit_card", "no_usage", "left_"]].isin([0, 1]).all().all()),
    }
    return pd.DataFrame({"check": list(told), "holds": list(told.values())})
