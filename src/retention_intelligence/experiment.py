"""How much does asking help? The first version of this project had to assume it (psi = 0.8). A published experiment can measure it.

Three campaigns of a Belgian telephone company, 2020. Whom to call was decided by lot. With leavers a1 of n1 called and a0 of n0 not called:

    p1 ~ Beta(1/2 + a1, 1/2 + n1 - a1),   p0 ~ Beta(1/2 + a0, 1/2 + n0 - a0),   psi = log(1 - p1) / log(1 - p0)

A chance over two months becomes a hazard by its logarithm, which is why psi is a ratio of two logarithms and not of two chances.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings


def count(y: np.ndarray, t: np.ndarray) -> tuple[int, int, int, int]:
    return int(y[t == 1].sum()), int((t == 1).sum()), int(y[t == 0].sum()), int((t == 0).sum())


def posterior(a1: int, n1: int, a0: int, n0: int, draws: int = 200_000, seed: int = settings.SEED) -> np.ndarray:
    """Draws of psi, with Jeffreys' prior, which lets the data speak."""
    rng = np.random.default_rng(seed)
    p1, p0 = rng.beta(0.5 + a1, 0.5 + n1 - a1, draws), rng.beta(0.5 + a0, 0.5 + n0 - a0, draws)
    return np.log1p(-p1) / np.log1p(-p0)


def tell(psi: np.ndarray) -> dict[str, float]:
    low, middle, high = np.quantile(psi, [0.025, 0.5, 0.975])
    return {"median": middle, "mean": psi.mean(), "low": low, "high": high, "helps at all": (psi < 1).mean(), "helps as much as hoped": (psi <= settings.HOPE).mean()}


def pilot(psi: np.ndarray, earns_per_point: float, spent: float, churn: float, sizes: list[int], seed: int = settings.SEED, times: int = 4000) -> pd.DataFrame:
    """What is a pilot worth before the programme starts? (Raiffa and Schlaifer, 1961)

    A programme earns  earns_per_point * (1 - psi) - spent.  Without a pilot one starts it if that is above zero on average. With a pilot one looks
    first and then decides, and the difference is what the look is worth. Everything is per month and 100,000 subscribers."""
    rng = np.random.default_rng(seed)
    truth = rng.choice(psi, times)
    now = max(0.0, float((earns_per_point * (1 - psi) - spent).mean()))
    grid = np.quantile(psi, np.linspace(0.0005, 0.9995, 800))  # equally likely values: the prior of the pilot
    rows = []
    for n in sizes:
        without = rng.binomial(n, churn, times)
        with_ = rng.binomial(n, np.clip(1 - (1 - churn) ** truth, 0, 1))
        p1 = np.clip(1 - (1 - churn) ** grid, 1e-9, 1 - 1e-9)
        like = with_[:, None] * np.log(p1) + (n - with_)[:, None] * np.log1p(-p1)  # the group without the offer says only how high churn is, which is known here
        like = np.exp(like - like.max(axis=1, keepdims=True))
        mean = (like @ grid) / like.sum(axis=1)
        go = earns_per_point * (1 - mean) - spent > 0
        rows.append(
            {"people in each group": n, "worth a month": float(np.mean(go * (earns_per_point * (1 - truth) - spent))) - now, "programme starts": go.mean(), "leavers without offer": without.mean()}
        )
    return pd.DataFrame(rows)
