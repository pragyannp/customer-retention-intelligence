"""The Qini curve: offer something to the best share of the customers, and count what it changed.

Nobody can be seen with and without the offer. But in an experiment every customer has a score whose average is the effect:

    s_i = (Y_i - m(X_i)) (T_i - e) / (e (1 - e)),        E[s | x] = tau(x)

Adding up the scores from the most promising customer to the least gives the curve (Radcliffe, 2007). A straight line would be drawing lots.
"""

from __future__ import annotations

import numpy as np


def scores(y: np.ndarray, t: np.ndarray, m: np.ndarray | None = None) -> np.ndarray:
    e = t.mean()
    return (y - (y.mean() if m is None else m)) * (t - e) / (e * (1 - e))


def order(tau: np.ndarray, seed: int = 0) -> np.ndarray:
    """The most promising first. Ties are broken by lot."""
    return np.lexsort((np.random.default_rng(seed).random(len(tau)), -np.asarray(tau)))


def curve(tau: np.ndarray, s: np.ndarray, points: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Share of customers with the offer, and what it changed for each customer of the whole list."""
    total = np.r_[0, np.cumsum(s[order(tau)])] / len(s)
    share = np.linspace(0, 1, points + 1)
    return share, np.interp(share, np.arange(len(total)) / len(s), total)


def area(tau: np.ndarray, s: np.ndarray) -> float:
    """The Qini coefficient: the area between the curve and the straight line, in points of a percent."""
    total = np.cumsum(s[order(tau)]) / len(s)
    return float(100 * (total - total[-1] * np.arange(1, len(s) + 1) / len(s)).mean())


def draws(tau: dict[str, np.ndarray], s: np.ndarray, times: int = 400, seed: int = 0) -> dict[str, np.ndarray]:
    """The same customers drawn again and again, with the same draw for every model, so that differences can be judged too."""
    rng, n = np.random.default_rng(seed), len(s)
    rank = {k: order(v) for k, v in tau.items()}
    out = {k: np.empty(times) for k in tau}
    for i in range(times):
        w = rng.multinomial(n, np.full(n, 1 / n))
        for k, o in rank.items():
            ww, total = np.cumsum(w[o]) / n, np.cumsum(w[o] * s[o]) / n
            out[k][i] = 100 * np.sum((total - total[-1] * ww) * w[o]) / n
    return out


def by_share(tau: np.ndarray, s: np.ndarray, parts: int = 3) -> list[tuple[float, float]]:
    """The effect in each part of the list, best part first, with its standard error."""
    return [(float(s[g].mean()), float(s[g].std(ddof=1) / np.sqrt(len(g)))) for g in np.array_split(order(tau), parts)]


def keeps(tau: np.ndarray, s: np.ndarray, part: float = 0.85) -> float:
    """The smallest share of offers that keeps this part of the whole effect."""
    share, total = curve(tau, s, 200)
    return float(share[np.argmax(total >= part * total[-1])])
