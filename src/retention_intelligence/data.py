"""Reads every original file where it is. DuckDB does the joining and the counting, so nothing has to be copied."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import settings


def connect(*views: str) -> duckdb.DuckDBPyConnection:
    db = duckdb.connect(config={"memory_limit": settings.MEMORY, "threads": settings.WORKERS})
    for name, folder in (("telephone", settings.TELEPHONE), ("airline", settings.AIRLINE)):
        db.execute(f"set variable {name} = ?", [folder.as_posix()])
    for view in views:
        db.execute((settings.SQL / f"{view}.sql").read_text(encoding="utf-8"))
    return db


def ask(name: str, *views: str) -> pd.DataFrame:
    """The answer to one of the questions in sql/."""
    with connect(*views) as db:
        return db.sql((settings.SQL / f"{name}.sql").read_text(encoding="utf-8")).df()


def telephone() -> pd.DataFrame:
    """100,000 customers. Rounded to 32 bits, so that two runs on several threads give the same table."""
    if not (settings.TELEPHONE / "Client.csv").exists():
        raise FileNotFoundError(f"Client.csv not found in {settings.TELEPHONE}. data/README.md says where every file comes from.")
    frame = ask("02_customers", "00_open")
    numbers = frame.select_dtypes("number").columns.difference(["id", "left_", "tenure"])
    frame[numbers] = frame[numbers].astype(np.float32)
    return frame


def split(left: np.ndarray) -> dict[str, np.ndarray]:
    """Three parts, three jobs: 60% to learn, 20% to set the level and the cut, 20% for the exam. Stratified by leaving.
    These are the same rows as in the first version of this project, so that both can be compared."""
    rows = np.arange(len(left))
    rest, exam = train_test_split(rows, test_size=0.2, stratify=left, random_state=settings.SPLIT)
    learn, level = train_test_split(rest, test_size=0.25, stratify=left[rest], random_state=settings.SPLIT)
    return {"learn": learn, "set": level, "exam": exam}


def shop() -> pd.DataFrame:
    """The clothing shop: 64,000 customers, a third got the men's e-mail, a third the women's, a third none, by lot (Hillstrom, 2008)."""
    h = pd.read_csv(settings.SHOP / "h.csv")
    return pd.DataFrame(
        {
            "recency": h["recency"].astype(float),
            "money": np.log(h["history"]),
            "bought_mens": h["mens"].astype(float),
            "bought_womens": h["womens"].astype(float),
            "newcomer": h["newbie"].astype(float),
            "rural": (h["zip_code"] == "Rural").astype(float),
            "city": (h["zip_code"] == "Urban").astype(float),
            "by_web": (h["channel"] == "Web").astype(float),
            "by_both": (h["channel"] == "Multichannel").astype(float),
            "spent": h["history"].astype(float),
            "mail": h["segment"].map({"No E-Mail": "none", "Mens E-Mail": "mens", "Womens E-Mail": "womens"}),
            "visit": h["visit"].astype(int),
            "bought": h["conversion"].astype(int),
            "spend": h["spend"].astype(float),
        }
    )


def campaign() -> pd.DataFrame:
    """The Belgian telephone company: 11,896 customers at risk, three in four were called, by lot (Verhelst and others, 2023)."""
    d = pd.read_parquet(settings.CAMPAIGN / "churn-uplift.pq")
    return d.rename(columns={"t": "called", "y": "left_"}).astype({"called": int, "left_": int})


def members() -> pd.DataFrame:
    with connect("01_airline") as db:
        return db.sql("select * from members order by id").df().astype({"cancelled": float})


def months() -> pd.DataFrame:
    with connect("01_airline") as db:
        return db.sql("select * from months order by id, month").df()
