"""How good is a ranking? Every number with its range, from the same customers drawn again and again."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings
from .calibration import ece
from .threshold import weights


def auc(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """The chance that a leaver stands before a stayer. Ties count half."""
    w = np.ones(len(y)) if w is None else w
    o = np.argsort(p, kind="stable")
    p, y, w = p[o], y[o], w[o]
    first = np.r_[True, p[1:] != p[:-1]]
    group = np.cumsum(first) - 1
    stay, go = np.bincount(group, w * (y == 0)), np.bincount(group, w * (y == 1))
    return float((go * (np.cumsum(stay) - stay / 2)).sum() / (go.sum() * stay.sum()))


def nll(q: np.ndarray, y: np.ndarray) -> float:
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return float(-np.log(np.where(y == 1, q, 1 - q)).mean())


def lift(p: np.ndarray, y: np.ndarray, share: float = 0.1) -> float:
    """How many times more leavers are in the riskiest tenth than among everybody, in the world and not in the sample."""
    w = weights(y)
    o = np.argsort(-p, kind="stable")
    top = o[np.cumsum(w[o]) <= share]
    return float((w * y)[top].sum() / w[top].sum() / (w * y).sum())


def judge(q: dict[str, np.ndarray], y: np.ndarray, centre: str, times: int = settings.TIMES, seed: int = settings.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`q` holds the chances in the sample. Returns one line for each model, and the difference to the centre on the same draws."""
    rng, n = np.random.default_rng(seed), len(y)
    drawn = {k: np.empty((times, 2)) for k in q}
    for i in range(times):
        w = rng.multinomial(n, np.full(n, 1 / n)).astype(float)
        for k, v in q.items():
            c = np.clip(v, 1e-9, 1 - 1e-9)
            drawn[k][i] = auc(v, y, w), -(w * np.log(np.where(y == 1, c, 1 - c))).sum() / n
    ends = lambda v: np.quantile(v, [0.025, 0.975])
    lines, against = [], []
    for k, v in q.items():
        (a, b), d = ends(drawn[k][:, 0]), drawn[centre] - drawn[k]
        lines.append({"model": k, "auc": auc(v, y), "auc low": a, "auc high": b, "log loss": nll(v, y), "lift of the first tenth": lift(v, y), "gap": ece(v, y)})
        if k != centre:
            (a, b), (c, e) = ends(d[:, 0]), ends(d[:, 1])
            against.append({"rival": k, "auc won": auc(q[centre], y) - auc(v, y), "low": a, "high": b, "log loss won": nll(v, y) - nll(q[centre], y), "loss low": -e, "loss high": -c})
    return pd.DataFrame(lines), pd.DataFrame(against)
