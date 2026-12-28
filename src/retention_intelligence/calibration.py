"""From a score to a chance that is true: when the model says 2 in 100, two of a hundred have to leave.

Two things are done here, and they are different. The first corrects the sample: it holds half leavers on purpose, the world holds two in a hundred
(King and Zeng, 2001). That happens inside the hazard, with one number, and changes nobody's place in the line. The second asks whether the
model is too bold or too shy, on customers it hasn't learnt from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class Nothing:
    def fit(self, p, y):
        return self

    def __call__(self, p):
        return p


class Platt:
    """A straight line on the log odds. A slope below 1 means that the model was too bold."""

    def fit(self, p, y):
        self.line = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
        self.slope, self.level = float(self.line.coef_[0, 0]), float(self.line.intercept_[0])
        return self

    def __call__(self, p):
        return self.line.predict_proba(logit(p)[:, None])[:, 1]


class Isotonic:
    """Any staircase that never goes down."""

    def fit(self, p, y):
        self.stairs = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(p, y)
        return self

    def __call__(self, p):
        return self.stairs.predict(p)


WAYS = {"Nothing": Nothing, "Platt's line": Platt, "Isotonic stairs": Isotonic}


def ece(p: np.ndarray, y: np.ndarray, bins: int = 20) -> float:
    """Average gap between what was promised and what happened, over groups of equal size."""
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(g) * abs(p[g].mean() - y[g].mean()) for g in parts) / len(p))


def judge(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return {"promised": float(p.mean()), "real": float(y.mean()), "gap": ece(p, y), "log loss": float(-np.log(np.where(y == 1, p, 1 - p)).mean()), "brier": float(((p - y) ** 2).mean())}


def compare(p_set: np.ndarray, y_set: np.ndarray, p_exam: np.ndarray, y_exam: np.ndarray) -> pd.DataFrame:
    """Every way learns on the part that sets the level, and is judged on the exam."""
    return pd.DataFrame([{"way": name, **judge(make().fit(p_set, y_set)(p_exam), y_exam)} for name, make in WAYS.items()])


def curve(p: np.ndarray, y: np.ndarray, bins: int = 15) -> pd.DataFrame:
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return pd.DataFrame([{"promised": p[g].mean(), "real": y[g].mean(), "error": np.sqrt(y[g].mean() * (1 - y[g].mean()) / len(g)), "people": len(g)} for g in parts])
