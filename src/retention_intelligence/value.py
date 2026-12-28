"""Value at risk of a whole portfolio of customers: how much margin can a year of leaving cost, and how sure are we?

    L = sum over customers of  margin_i * (what is left of the year after they have left)
    VaR_95 = the loss that only one year in twenty exceeds,      CVaR_95 = the average of those years

Three kinds of doubt go in one after the other: luck (who happens to leave), the model (each year draws another opinion from the posterior of the
hazard) and the weather, a factor that makes a whole year worse or better for everybody. The last one can't be learnt from one photo, so it is assumed.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pandas as pd

from . import settings
from .cpp import library

LEVEL = 0.95


def left_over(months: int = settings.HORIZON, rate: float = settings.DISCOUNT) -> np.ndarray:
    """What one dollar a month is still worth today when somebody leaves in month 0, 1, ... 11."""
    d = (1 + rate) ** (-np.arange(1, months + 1) / 12)
    return d[::-1].cumsum()[::-1].copy()


def people(y: np.ndarray, size: int = settings.PORTFOLIO, churn: float = settings.CHURN, seed: int = settings.SEED) -> np.ndarray:
    """A portfolio like the real one: the sample has too many leavers, so stayers are drawn more often."""
    share = y.mean()
    w = np.where(y == 1, churn / share, (1 - churn) / (1 - share))
    return np.random.default_rng(seed).choice(len(y), size, p=w / w.sum()).astype(np.int32)


def years(hazard: np.ndarray, kind: np.ndarray, money: np.ndarray, weather: float = 0.0, count: int = 10_000, seed: int = settings.SEED) -> tuple[np.ndarray, np.ndarray]:
    """What each invented year costs, and how many leave. `hazard` has one row for each kind of customer and one column for each opinion."""
    hazard = np.ascontiguousarray(np.atleast_2d(hazard.T), np.float32)  # one opinion after the other in memory
    f, d, i64 = np.ctypeslib.ndpointer(np.float32, flags="C"), np.ctypeslib.ndpointer(np.float64, flags="C"), ctypes.c_int64
    run = library("portfolio").years
    run.argtypes = [f, i64, i64, np.ctypeslib.ndpointer(np.int32, flags="C"), i64, f, d, i64, ctypes.c_double, i64, ctypes.c_uint64, d, np.ctypeslib.ndpointer(np.int64, flags="C"), i64]
    loss, went, rest = np.empty(count), np.empty(count, np.int64), left_over()
    run(hazard, *hazard.shape, np.sort(kind).astype(np.int32), len(kind), np.ascontiguousarray(money, np.float32), rest, len(rest), weather, count, seed, loss, went, settings.WORKERS)
    return loss, went


def at_risk(loss: np.ndarray, level: float = LEVEL) -> dict[str, float]:
    var = float(np.quantile(loss, level))
    return {"average": float(loss.mean()), "spread": float(loss.std()), "VaR": var, "CVaR": float(loss[loss >= var].mean())}


def table(cases: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame([{"case": name, **at_risk(loss)} for name, loss in cases.items()])
