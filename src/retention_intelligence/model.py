"""The centre: Cox's hazard with two clocks and a straight index, and a Recursive Feature Machine for everything they miss.

    eta(x) = alpha[tenure] + gamma[age of the handset] + b'x + f(x)

With `centres=0` the machine is switched off, and an ordinary Cox model is left. Both are fitted by the same lines of code, so that a
comparison between them compares the idea and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from . import hazard, settings
from .features import COMPARED, prepare
from .machine import RecursiveFeatureMachine, cox


class CoxMachine(ClassifierMixin, BaseEstimator):
    """Gets the prepared table. The machine compares customers by its first columns, and the straight index sees all of them."""

    def __init__(self, centres=4000, width=1.0, ridge=0.75, line=10.0, rounds=2, compared=None, churn=settings.CHURN, seed=settings.SEED, watch=None):  # fmt: skip
        self.centres, self.width, self.ridge, self.line, self.rounds = centres, width, ridge, line, rounds
        self.compared, self.churn, self.seed, self.watch = compared, churn, seed, watch

    def fit(self, x, y):
        x, y = np.asarray(x, np.float32), np.asarray(y, float)
        self.classes_, self.log_r_ = np.array([0, 1]), hazard.sampling(y.mean(), self.churn)
        self.machine_ = RecursiveFeatureMachine(self.centres, self.width, self.ridge, self.line, self.rounds, steps=2, seed=self.seed)
        watch: Callable | None = None if self.watch is None else lambda m: self.watch(self, m)
        self.first_ = self.compared or COMPARED
        self.machine_.fit(x[:, : self.first_], cox(y, self.log_r_), x, watch)
        return self

    def eta(self, x) -> np.ndarray:
        """Log of the hazard in the month that comes."""
        x = np.asarray(x, np.float32)
        return self.machine_.predict(x[:, : self.first_], x)

    def doubt(self, x) -> np.ndarray:
        x = np.asarray(x, np.float32)
        return self.machine_.doubt(x[:, : self.first_], x)

    def opinions(self, x, count: int = 200) -> np.ndarray:
        """Hazards of a month, one column for each draw from the posterior."""
        x = np.asarray(x, np.float32)
        return np.exp(self.machine_.opinions(x[:, : self.first_], x, count, self.seed))

    def predict_proba(self, x) -> np.ndarray:
        """Chance of leaving in the world, where few leave, and not in the sample."""
        p = hazard.link(self.eta(x), self.log_r_)[1]
        return np.column_stack([1 - p, p])

    def predict(self, x) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


def pipeline(**settings_) -> Pipeline:
    """One object from the raw row to the hazard. It is saved whole, so that a new customer is treated exactly like the old ones."""
    return Pipeline([("prepare", prepare()), ("hazard", CoxMachine(**settings_))])
