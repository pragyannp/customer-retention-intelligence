"""The two experiments, prepared for the uplift models, and the grid of risk and effect with empirical Bayes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .uplift import CausalMachine, CrossModels, ForestLearner, LineLearner, QiniRegression, Risk, TwoModels

SHOP = ["recency", "money", "bought_mens", "bought_womens", "newcomer", "rural", "city", "by_web", "by_both"]
SAID = {
    "recency": "Months since the last purchase", "money": "Money spent last year (log)", "bought_mens": "Bought men's clothes", "bought_womens": "Bought women's clothes",
    "newcomer": "New customer", "rural": "Lives in the country", "city": "Lives in the city", "by_web": "Buys on the web", "by_both": "Buys on the web and by phone",
}  # fmt: skip
MACHINE, RISK = "Causal feature machine", "Risk alone"


def makers(bad: float) -> dict:
    """Every way of choosing whom to ask. `bad` is 1 when y = 1 means leaving, and -1 when it means coming back."""
    return {
        MACHINE: CausalMachine,
        "Straight line (R-learner)": LineLearner,
        "Two boosted models (T-learner)": TwoModels,
        "Crossed boosted models (X-learner)": CrossModels,
        "Causal forest (R-learner)": ForestLearner,
        "Qini-based uplift regression": QiniRegression,
        RISK: lambda: Risk(bad),
    }


def scale(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean(0)) / np.maximum(x.std(0), 1e-9)).astype(np.float32)


def shop(mail: str, outcome: str = "visit") -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    d = data.shop()
    d = d[d["mail"].isin([mail, "none"])].reset_index(drop=True)
    return scale(d[SHOP].to_numpy(float)), d[outcome].to_numpy(float), (d["mail"] == mail).to_numpy(float), d


def campaign(components: int = 30, most: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first 30 of 160 components, which the publisher had ordered by their spread, and the words with few levels. Nothing here looks at the outcome."""
    d = data.campaign()
    words = [c for c in d.columns if c.startswith("FACTOR") and 1 < d[c].nunique() <= most]
    x = np.column_stack([d[[f"PC{i}" for i in range(1, components + 1)]].to_numpy(float), pd.get_dummies(d[words], drop_first=True).to_numpy(float)])
    low, high = np.quantile(x[:, :components], [0.005, 0.995], axis=0)
    x[:, :components] = np.clip(x[:, :components], low, high)
    return scale(x), d["left_"].to_numpy(float), d["called"].to_numpy(float)


def grid(risk: np.ndarray, tau: np.ndarray, y: np.ndarray, t: np.ndarray, rows: int = 3, cols: int = 4) -> tuple[pd.DataFrame, dict[str, float]]:
    """Three levels of risk times four levels of promised effect, and in each of the twelve cells the effect that was really measured.

    A cell with few customers can look wonderful by luck. Empirical Bayes (Morris, 1983) pulls each cell towards the average, the more the less it knows:
        d_c ~ N(theta_c, s_c^2),  theta_c ~ N(mu, A)   ->   theta_c | d = mu + A / (A + s_c^2) (d_c - mu)"""
    level = lambda v, k: pd.qcut(pd.Series(v).rank(method="first"), k, labels=False).to_numpy()
    frame = pd.DataFrame({"risk": level(risk, rows), "effect": level(tau, cols), "y": y, "t": t})
    out = []
    for (r, c), g in frame.groupby(["risk", "effect"]):
        a, b = g.loc[g["t"] == 1, "y"], g.loc[g["t"] == 0, "y"]
        out.append({"risk": r + 1, "promised effect": c + 1, "people": len(g), "with": a.mean(), "without": b.mean(), "measured": a.mean() - b.mean(),
                    "error": np.sqrt(max(a.var(), 1e-6) / len(a) + max(b.var(), 1e-6) / len(b))})  # fmt: skip
    o = pd.DataFrame(out)
    d, s2 = o["measured"].to_numpy(), o["error"].to_numpy() ** 2
    spread = max(0.0, d.var(ddof=1) - s2.mean())
    for _ in range(200):  # the variance A that makes the twelve residuals as large as they should be (Paule and Mandel, 1982)
        w = 1 / (spread + s2)
        mu = (w * d).sum() / w.sum()
        spread = max(0.0, spread + ((w * (d - mu) ** 2).sum() - (len(d) - 1)) / (w**2 * (d - mu) ** 2).sum())
    keep = spread / (spread + s2)
    o["shrunk"], o["doubt"] = mu + keep * (d - mu), np.sqrt(keep * s2 + (1 - keep) ** 2 / w.sum())
    return o, {"average": float(mu), "spread": float(np.sqrt(spread)), "kept": float(keep.mean())}
