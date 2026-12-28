"""Cox's hazard for customers who are seen for one month, and the correction for a sample that holds far too many leavers.

hazard        h(t | x) = h0(t) exp f(x)
one month     Lambda = exp(eta), eta = alpha[tenure] + f(x),   P(leaves) = 1 - exp(-Lambda)      (Prentice and Gloeckler, 1978)
the sample    odds in the sample = r * odds in the world,      logit q = log r + log(exp(Lambda) - 1)  (Prentice and Pyke, 1979)
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def sampling(share: float, world: float) -> float:
    """log r: how much larger the odds of leaving are in the sample than in the world."""
    return float(np.log(share / (1 - share)) - np.log(world / (1 - world)))


def link(eta: np.ndarray, log_r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chance of leaving in the sample, chance in the world, and how fast the logit of the first moves with eta."""
    lam = np.exp(np.clip(eta, -30, 3.5))
    world = -np.expm1(-lam)
    return expit(log_r + np.log(np.expm1(lam))), world, lam / np.maximum(world, 1e-300)


def cox(eta: np.ndarray, y: np.ndarray, log_r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loss, slope and curvature (Fisher information) for every customer."""
    q, _, bend = link(eta, log_r)
    q = np.clip(q, 1e-12, 1 - 1e-12)
    loss = -(y * np.log(q) + (1 - y) * np.log1p(-q))
    return loss, (q - y) * bend, np.maximum(q * (1 - q) * bend**2, 1e-6)


def loss(eta: np.ndarray, y: np.ndarray, log_r: float) -> float:
    return float(cox(eta, y, log_r)[0].mean())


def rescale(world: np.ndarray, old: float, new: float) -> np.ndarray:
    """The same customers in a world where another share leaves every month: the odds move, and nothing has to be learnt again."""
    odds = world / (1 - world) * (new / (1 - new)) / (old / (1 - old))
    return odds / (1 + odds)
