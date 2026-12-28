"""The alarms. Both tables of the telephone company are one photograph, so that ageing can't be measured here. What can be checked is
whether new customers still look like the ones the model has learnt from, and whether the promised number of leavers really leaves."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson

WATCH, STOP = 0.1, 0.25  # the usual borders of the stability index


def psi(old: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population stability index. It has only its three letters in common with the psi of the offer."""
    old, new = old[~np.isnan(old)], new[~np.isnan(new)]
    edges = np.unique(np.quantile(old, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(edges, old, side="right"), minlength=len(edges) + 1) / max(len(old), 1)
    b = np.bincount(np.searchsorted(edges, new, side="right"), minlength=len(edges) + 1) / max(len(new), 1)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


def leavers(promised: float, real: int, alpha: float = 0.01) -> dict[str, float | bool]:
    """Promised and real leavers of a month. The alarm goes when so many, or so few, would be seen in fewer than one month in a hundred."""
    chance = 2 * min(poisson.cdf(real, promised), poisson.sf(real - 1, promised))
    return {"promised": promised, "real": real, "chance": min(1.0, float(chance)), "alarm": chance < alpha}


def look(old: pd.DataFrame, new: pd.DataFrame, promised: float, real: int) -> pd.DataFrame:
    """One month: every question, and the number of leavers."""
    rows = [{"what": n, "value": (v := psi(old[n].to_numpy(float), new[n].to_numpy(float))), "verdict": "stop" if v > STOP else "watch" if v > WATCH else "fine"} for n in old.columns]
    told = leavers(promised, real)
    return pd.DataFrame([*rows, {"what": "leavers, chance of such a gap", "value": told["chance"], "verdict": "stop" if told["alarm"] else "fine"}])


def how_soon(customers: int, churn: float, worse: float, alpha: float = 0.01, times: int = 4000, seed: int = 0) -> float:
    """How often the alarm goes in one month when leaving has become `worse` times as frequent."""
    real = np.random.default_rng(seed).poisson(customers * churn * worse, times)
    promised = customers * churn
    chance = 2 * np.minimum(poisson.cdf(real, promised), poisson.sf(real - 1, promised))
    return float((chance < alpha).mean())
