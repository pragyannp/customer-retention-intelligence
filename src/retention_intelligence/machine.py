"""The Recursive Feature Machine (Radhakrishnan, Beaglehole, Pandit and Belkin, Science 2024), here with a city-block distance and
inside two new places: Cox's hazard, and the effect of an offer.

    f(x) = sum_j beta_j exp(-d_w(x, c_j) / L),   d_w(x, c) = sum_k w_k |x_k - c_k|
    w_k <- sqrt( mean_i (df/dx_k)^2 ),           and again from the start

It remembers a few thousand customers (the centres c_j) and compares everybody with them. Then it asks how much its own answer moves with
each question, gives the questions that matter more weight in the distance, and learns again. No tree, no boosting, no bagging, no layers.
Beside the kernel there may be a straight part P (the clocks and the linear index of a Cox model).
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from . import hazard, settings

BLOCK = 4096
Loss = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def _functions():
    from .cpp import library

    lib, f = library("cityblock"), np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.distances.argtypes = [f, ctypes.c_int, f, ctypes.c_int, ctypes.c_int, f, ctypes.c_int]
    lib.slopes.argtypes = [f, ctypes.c_int, f, ctypes.c_int, ctypes.c_int, f, f, ctypes.c_int]
    lib.distances.restype = lib.slopes.restype = None
    return lib


def distances(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """City-block distances between all rows of x and all rows of c."""
    x, c = np.ascontiguousarray(x, np.float32), np.ascontiguousarray(c, np.float32)
    out = np.empty((len(x), len(c)), np.float32)
    _functions().distances(x, len(x), c, len(c), x.shape[1], out, settings.WORKERS)
    return out


def squares(target: np.ndarray, weight: np.ndarray | None = None) -> Loss:
    """Least squares, with weights. The R-learner needs nothing else."""
    w = np.ones(len(target)) if weight is None else weight
    return lambda eta, rows: (w[rows] * (eta - target[rows]) ** 2 / 2, w[rows] * (eta - target[rows]), w[rows])


class cox:
    """Cox's likelihood for one month, corrected for the sample."""

    start = -4.0  # about 2% a month, a sensible place to begin

    def __init__(self, y: np.ndarray, log_r: float):
        self.y, self.log_r = y, log_r

    def __call__(self, eta: np.ndarray, rows: np.ndarray):
        return hazard.cox(eta, self.y[rows], self.log_r)


@dataclass
class RecursiveFeatureMachine:
    centres: int = 4000
    width: float = 1.0  # L, in units of the median distance
    ridge: float = 1.0  # how much a wiggle costs
    line: float | np.ndarray = 10.0  # the same for the straight part, one number or one for each column
    rounds: int = 3  # how often the weights of the questions are learnt. 0 is an ordinary kernel machine
    steps: int = 4  # Newton steps in the last round. Least squares needs one
    seed: int = settings.SEED
    learns_from: int = 6000  # customers whose slopes teach the weights
    history: list = field(default_factory=list, repr=False)

    # ---- learning
    def fit(self, x: np.ndarray, loss: Loss, p: np.ndarray | None = None, watch: Callable | None = None) -> RecursiveFeatureMachine:
        x = np.ascontiguousarray(x, np.float32)
        p = np.ones((len(x), 1), np.float32) if p is None else np.ascontiguousarray(p, np.float32)
        rng = np.random.default_rng(self.seed)
        self.memory = np.unique(x[rng.permutation(len(x))[: self.centres]], axis=0)  # nobody is remembered twice
        self.weights = np.ones(x.shape[1], np.float32)
        some = np.sort(rng.permutation(len(x))[: self.learns_from])
        self.theta = np.zeros(len(self.memory) + p.shape[1])
        self.history = []
        rounds = self.rounds if len(self.memory) else 0
        for turn in range(rounds + 1):
            self._scale(rng)
            last = turn == rounds
            self._newton(x, p, loss, self.steps if last else 1, start=turn == 0)
            if watch:
                self.history.append({"round": turn, **(watch(self) or {})})
            if not last:
                self.weights = self._matter(x[some])
        del self._eta
        return self

    def _scale(self, rng) -> None:
        if not len(self.memory):  # no machine, only the straight part
            self.length, self._c = 1.0, np.empty((0, len(self.weights)), np.float32)
            return
        pick = self.memory[rng.permutation(len(self.memory))[:1200]] * self.weights
        half = len(pick) // 2
        self.length = float(self.width * np.median(distances(pick[:half], pick[half:])))
        self._c = np.ascontiguousarray(self.memory * self.weights / self.length, np.float32)

    def _kernel(self, x: np.ndarray) -> np.ndarray:
        d = distances(x * (self.weights / self.length).astype(np.float32), self._c)
        return np.exp(-d, out=d)

    def _newton(self, x, p, loss: Loss, steps: int, start: bool) -> None:
        m = len(self._c)
        gram = self._kernel(self.memory).astype(np.float64)
        eta = np.full(len(x), getattr(loss, "start", 0.0)) if start else self._eta  # the answers of the round before are a warm start
        for _ in range(steps):
            size = m + p.shape[1]
            left, right = np.zeros((size, size)), np.zeros(size)
            for a in range(0, len(x), BLOCK):
                rows = np.arange(a, min(a + BLOCK, len(x)))
                phi = np.concatenate([self._kernel(x[rows]), p[rows]], axis=1)
                _, g, h = loss(eta[rows], rows)
                right += phi.T @ (h * eta[rows] - g).astype(np.float32)
                phi *= np.sqrt(h)[:, None].astype(np.float32)
                left += phi.T @ phi
            left[:m, :m] += self.ridge * gram
            left[np.arange(size), np.arange(size)] += np.r_[np.full(m, 1e-3 + 3e-6 * len(x)), np.broadcast_to(self.line, p.shape[1])]
            self._factor = cho_factor(left, lower=True, overwrite_a=True, check_finite=False)
            self.theta = cho_solve(self._factor, right, check_finite=False)
            eta = self.predict(x, p)
        self._eta = eta

    # ---- answering
    def machine(self, x: np.ndarray) -> np.ndarray:
        """Only what the kernel adds."""
        x, beta = np.ascontiguousarray(x, np.float32), self.theta[: len(self._c)]
        return np.concatenate([self._kernel(x[a : a + BLOCK]) @ beta for a in range(0, len(x), BLOCK)])

    def predict(self, x: np.ndarray, p: np.ndarray | None = None) -> np.ndarray:
        p = np.ones((len(x), 1), np.float32) if p is None else p
        return self.machine(x) + p @ self.theta[len(self._c) :]

    def doubt(self, x: np.ndarray, p: np.ndarray | None = None) -> np.ndarray:
        """Bayes: the kernel penalty is a Gaussian process prior, and this is the standard deviation of the answer afterwards (Laplace)."""
        p = np.ones((len(x), 1), np.float32) if p is None else p
        x, out = np.ascontiguousarray(x, np.float32), []
        for a in range(0, len(x), BLOCK):
            phi = np.concatenate([self._kernel(x[a : a + BLOCK]), p[a : a + BLOCK]], axis=1).astype(np.float64)
            half = solve_triangular(self._factor[0], phi.T, lower=True, overwrite_b=True, check_finite=False)
            out.append(np.sqrt((half**2).sum(0)))
        return np.concatenate(out)

    def opinions(self, x: np.ndarray, p: np.ndarray | None = None, count: int = 200, seed: int = settings.SEED) -> np.ndarray:
        """Whole answers drawn from the posterior, one column each. Customers who are alike move together, which `doubt` alone can't show."""
        p = np.ones((len(x), 1), np.float32) if p is None else p
        z = np.random.default_rng(seed).standard_normal((len(self.theta), count))
        theta = self.theta[:, None] + solve_triangular(self._factor[0], z, lower=True, trans="T", check_finite=False)
        x, m = np.ascontiguousarray(x, np.float32), len(self._c)
        parts = [self._kernel(x[a : a + BLOCK]) @ theta[:m].astype(np.float32) for a in range(0, len(x), BLOCK)]
        return np.concatenate(parts) + p @ theta[m:].astype(np.float32)

    # ---- explaining
    def slopes(self, x: np.ndarray) -> np.ndarray:
        """How the answer of the kernel moves with each question, one row for each customer."""
        x, beta, scale = np.ascontiguousarray(x, np.float32), self.theta[: len(self._c)].astype(np.float32), (self.weights / self.length).astype(np.float32)
        out = np.empty_like(x)
        for a in range(0, len(x), 1024):
            z = np.ascontiguousarray(x[a : a + 1024] * scale, np.float32)
            pull = np.ascontiguousarray(self._kernel(x[a : a + 1024]) * beta, np.float32)
            piece = np.empty_like(z)
            _functions().slopes(z, len(z), self._c, len(self._c), x.shape[1], pull, piece, settings.WORKERS)
            out[a : a + 1024] = piece * scale
        return out

    def _matter(self, x: np.ndarray) -> np.ndarray:
        w = np.sqrt((self.slopes(x) ** 2).mean(0))
        return (w / w.max()).astype(np.float32)


def outer(slopes: np.ndarray, line: np.ndarray | None = None) -> np.ndarray:
    """The average gradient outer product: how strongly the answer moves with each question, and with which pairs of questions together."""
    s = slopes if line is None else slopes + line
    return s.T @ s / len(s)
