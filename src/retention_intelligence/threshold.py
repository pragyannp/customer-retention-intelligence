"""Where a no becomes a yes: whom is it worth to contact?

An offer multiplies the hazard by psi. A customer who stays with chance S would stay with chance S**psi if asked, so that a contact saves
S**psi - S of a customer. It is worth its price when

    (S**psi - S) * margin * annuity  >  cost

Nobody has to choose a threshold by hand. The rule draws a border through two answers at once, the hazard and the bill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings


def annuity(months: int = settings.HORIZON, rate: float = settings.DISCOUNT) -> float:
    """What one dollar a month is worth today."""
    d = (1 + rate) ** (-1 / 12)
    return float(sum(d**k for k in range(1, months + 1)))


def saved(p: np.ndarray, psi: float) -> np.ndarray:
    """How much of a customer one contact saves."""
    s = 1 - np.asarray(p, float)
    return s**psi - s


def worth(p: np.ndarray, bill: np.ndarray, psi: float = settings.HOPE, cost: float = settings.CONTACT, margin: float = settings.MARGIN) -> np.ndarray:
    """What one contact earns, in dollars."""
    return saved(p, psi) * margin * np.maximum(bill, 0) * annuity() - cost


def border(bill: np.ndarray, psi: float = settings.HOPE, cost: float = settings.CONTACT, margin: float = settings.MARGIN) -> np.ndarray:
    """The chance of leaving from which a contact pays, for each bill. Found by halving, because the equation has no closed answer."""
    low, high = np.zeros(len(bill)), np.full(len(bill), 0.5)
    for _ in range(50):
        middle = (low + high) / 2
        pays = worth(middle, bill, psi, cost, margin) > 0
        low, high = np.where(pays, low, middle), np.where(pays, middle, high)
    return np.where(worth(np.full(len(bill), 0.5), bill, psi, cost, margin) > 0, high, np.nan)


def weights(y: np.ndarray, churn: float = settings.CHURN) -> np.ndarray:
    """Turns the sample, where half have left, back into the world. The weights add up to 1."""
    share = y.mean()
    w = np.where(y == 1, churn / share, (1 - churn) / (1 - share))
    return w / w.sum()


def earns(y: np.ndarray, w: np.ndarray, bill: np.ndarray, yes: np.ndarray, psi: float, cost: float = settings.CONTACT, margin: float = settings.MARGIN) -> float:
    """What a rule earns for 100,000 subscribers in a month, counted with those who really left and not with what the model believes.

    Among real leavers an offer with hazard ratio psi keeps about 1 - psi, whoever they are, because the hazard of a month is small."""
    kept = (1 - psi) * y * margin * np.maximum(bill, 0) * annuity()
    return float(1e5 * np.sum(w * yes * (kept - cost)))


def f2(y: np.ndarray, w: np.ndarray, yes: np.ndarray) -> float:
    right = (w * y * yes).sum()
    return float(5 * right / (4 * (w * y).sum() + (w * yes).sum() + 1e-12))


def compare(p: np.ndarray, bill: np.ndarray, y: np.ndarray, chosen: dict[str, float], psi: float = settings.HOPE) -> pd.DataFrame:
    """The rule from the costs against the usual cuts. The cuts in `chosen` were found on other customers."""
    w = weights(y)
    order = np.argsort(-p, kind="stable")
    top = lambda share: np.isin(np.arange(len(p)), order[np.cumsum(w[order]) <= share])
    rules = {
        "Contact nobody": np.zeros(len(p), bool),
        "Contact everybody": np.ones(len(p), bool),
        "Cut at one half": p >= 0.5,
        "The riskiest tenth": top(0.10),
        "Cut with the best F2": p >= chosen["f2"],
        "One cut that earned most": p >= chosen["profit"],
        "The rule from the costs": worth(p, bill, psi) > 0,
    }
    return pd.DataFrame(
        [{"rule": n, "contacted": (w * yes).sum(), "leavers reached": (w * y * yes).sum() / (w * y).sum(), "F2": f2(y, w, yes), "earns": earns(y, w, bill, yes, psi)} for n, yes in rules.items()]
    )


def choose(p: np.ndarray, bill: np.ndarray, y: np.ndarray, psi: float = settings.HOPE) -> tuple[dict[str, float], pd.DataFrame]:
    """Every cut, on the part that sets it. Returns the two best ones and the whole curve."""
    w = weights(y)
    cuts = np.unique(np.quantile(p, np.linspace(0, 1, 400)))
    curve = pd.DataFrame([{"cut": c, "contacted": (w * (p >= c)).sum(), "F2": f2(y, w, p >= c), "earns": earns(y, w, bill, p >= c, psi)} for c in cuts])
    return {"f2": float(curve.loc[curve["F2"].idxmax(), "cut"]), "profit": float(curve.loc[curve["earns"].idxmax(), "cut"])}, curve
