"""The search for the settings. Every try stands in reports/tuning.csv, those chosen by hand too, and all of them on the same three folds."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from . import hazard, settings
from .features import prepare
from .model import CoxMachine
from .rivals import BoostedCox

log = logging.getLogger(__name__)
FILE = settings.REPORTS / "tuning.csv"
MARKS = {"Cox with the feature machine": "machine", "Boosted Cox": "cox", "Boosted trees (XGBoost)": "trees"}
FOLDS = 3
SMALL = 1500  # centres during the search. The final machine remembers more, and tuning_centres.csv shows what that brings

MACHINE, COX, TREES = "Cox with the feature machine", "Boosted Cox", "Boosted trees (XGBoost)"
BY_HAND = {
    MACHINE: {"width": 1.0, "ridge": 0.75, "line": 10.0, "rounds": 2},
    COX: {"depth": 4, "eta": 0.05, "child": 20.0, "rows": 0.8, "columns": 0.6, "ridge": 10.0, "trees": 700},
    TREES: {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 10.0, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 10.0, "n_estimators": 700},
}


def draws(who: str, tries: int) -> list[dict]:
    """The settings by hand first, then random ones. A random search finds the settings that matter faster than a grid (Bergstra and Bengio, 2012)."""
    rng, out = np.random.default_rng(settings.SEED), [BY_HAND[who]]
    between = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    for _ in range(tries - 1):
        if who == MACHINE:
            out.append({"width": between(0.4, 4), "ridge": between(0.05, 5), "line": between(1, 100), "rounds": int(rng.integers(0, 4))})
        else:
            depth, eta = int(rng.integers(2, 8)), between(0.02, 0.1)
            numbers = [depth, eta, between(5, 100), float(rng.uniform(0.6, 1)), float(rng.uniform(0.3, 0.9)), between(1, 100), int(np.clip(rng.integers(20, 50) / eta, 200, 1500))]
            out.append(dict(zip(BY_HAND[who], numbers, strict=True)))
    return out


def folds(frame: pd.DataFrame, y: np.ndarray, count: int = FOLDS) -> list[tuple[np.ndarray, ...]]:
    """Caps, gaps, scales, words and clocks are learnt again inside every fold, so that nothing leaks from the part that judges."""
    out = []
    for a, b in StratifiedKFold(count, shuffle=True, random_state=settings.SEED).split(frame, y):
        ready = prepare()
        out.append((ready.fit_transform(frame.iloc[a], y[a]).astype(np.float32), y[a], ready.transform(frame.iloc[b]).astype(np.float32), y[b]))
    return out


def one(who: str, told: dict, parts: list[tuple[np.ndarray, ...]]) -> tuple[np.ndarray, float]:
    """The loss on every fold that wasn't used for learning, on the scale of the sample."""
    out, start = [], time.time()
    for x, y, seen, came in parts:
        if who == MACHINE:
            m = CoxMachine(centres=SMALL, **told).fit(x, y)
            out.append(hazard.loss(m.eta(seen), came, m.log_r_))
        elif who == COX:
            m = BoostedCox(**told).fit(x, y)
            out.append(hazard.loss(m.eta_(seen), came, m.log_r_))
        else:
            p = xgb.XGBClassifier(**{**told, "n_estimators": min(told["n_estimators"], settings.TREES)}, n_jobs=settings.WORKERS, random_state=settings.SEED).fit(x, y).predict_proba(seen)[:, 1]
            out.append(float(-np.log(np.where(came == 1, p, 1 - p)).mean()))
    return np.array(out), time.time() - start


def search(frame: pd.DataFrame, y: np.ndarray, tries: int = 12, only: tuple[str, ...] = ()) -> pd.DataFrame:
    """Goes on where it stopped, because every try is written down at once. Each model has a file of its own, so that two searches can run side by side."""
    parts, found = folds(frame, y), []
    settings.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for who in only or tuple(MARKS):
        file = settings.ARTIFACTS / f"tuning_{MARKS[who]}.csv"
        rows = pd.read_csv(file).to_dict("records") if file.exists() else []
        for i, told in list(enumerate(draws(who, tries)))[len(rows) :]:
            loss, seconds = one(who, told, parts)
            rows.append(
                {
                    "model": who,
                    "try": i,
                    "how": "by hand" if i == 0 else "random",
                    "loss": loss.mean(),
                    "spread": loss.std(ddof=1),
                    "seconds": seconds,
                    "settings": json.dumps({k: round(v, 5) for k, v in told.items()}),
                }
            )
            pd.DataFrame(rows).to_csv(file, index=False, lineterminator="\n")
            log.info("%s %d  %.5f  %.0f s", who, i, loss.mean(), seconds)
        found.append(pd.DataFrame(rows))
    return pd.concat(found, ignore_index=True)


def best() -> dict[str, dict]:
    """The winner of the search for each model."""
    t = pd.read_csv(FILE)
    return {who: json.loads(g.loc[g["loss"].idxmin(), "settings"]) for who, g in t.groupby("model")}
