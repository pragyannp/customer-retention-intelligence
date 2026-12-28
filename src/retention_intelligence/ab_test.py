"""The plan of the A/B test. It is a plan: nobody has run it."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def people(p0: float, p1: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Customers in each group so that a two-sided test of two shares finds the difference."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(z**2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p0 - p1) ** 2))


def power(n: int, p0: float, p1: float, alpha: float = 0.05) -> float:
    return float(norm.cdf(abs(p0 - p1) / np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n) - norm.ppf(1 - alpha / 2)))


def plan(churn: float, psi: float, months: int = 1) -> dict:
    """Among customers whom the rule would ask, half are asked by lot. `churn` is their usual chance of leaving in a month."""
    p0 = 1 - (1 - churn) ** months
    p1 = 1 - (1 - churn) ** (months * psi)
    n = people(p0, p1)
    return {"leave without offer": p0, "leave with offer": p1, "psi": psi, "people in each group": n, "months": months, "power with half as many": power(n // 2, p0, p1)}
