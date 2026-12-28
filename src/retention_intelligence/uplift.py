"""Who would stay if asked. The effect of an offer on each customer (CATE), and everything it has to beat.

    tau(x) = E[ Y(1) - Y(0) | X = x ]
    R-learner (Nie and Wager, 2021):  min over tau of  sum_i ( (Y_i - m(X_i)) - (T_i - e) tau(X_i) )^2 + penalty

m is what a customer does on average, e the share that got the offer. In an experiment e is known, so nothing has to be assumed about it.
The theorem behind the R-learner was proven for penalised kernel machines, which is exactly what the feature machine is.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from . import settings
from .machine import RecursiveFeatureMachine, squares
from .qini import area, scores

SEED = settings.SEED
CENTRES = min(800, settings.CENTRES)  # an effect is faint, so more memory would only remember noise


def kinds(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Folds keep the share of offers and of outcomes."""
    return (2 * t + (y > 0)).astype(int)


def usual(x: np.ndarray, y: np.ndarray, t: np.ndarray, centres: int = CENTRES, ridge: float = 20.0, folds: int = 3) -> np.ndarray:
    """m(x): what a customer does on average, always from a machine that hasn't seen them."""
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(x, kinds(y, t)):
        p = np.column_stack([np.ones(len(x)), x]).astype(np.float32)
        out[b] = RecursiveFeatureMachine(centres, 1.0, ridge, 30.0, 1, 1, learns_from=3000).fit(x[a], squares(y[a]), p[a]).predict(x[b], p[b])
    return out


class CausalMachine:
    """The feature machine on the R-learner's loss. How stiff it is gets chosen by the same loss, on a third of the customers that was held back."""

    ridges = (30.0, 100.0, 400.0)  # the larger, the closer to a straight line

    def __init__(self, centres: int = CENTRES, width: float = 1.0, ridge: float | None = None, line: float = 30.0, rounds: int = 2):
        self.centres, self.width, self.ridge, self.line, self.rounds = centres, width, ridge, line, rounds

    @staticmethod
    def straight(x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(x)), x]).astype(np.float32)

    def _learn(self, x, r, q, ridge):
        penalty = np.r_[1.0, np.full(x.shape[1], self.line)]  # the average effect is hardly held back
        return RecursiveFeatureMachine(self.centres, self.width, ridge, penalty, self.rounds, 1, learns_from=3000).fit(x, squares(r / q, q**2), self.straight(x))

    def fit(self, x, y, t, m=None):
        r, q = y - (usual(x, y, t) if m is None else m), t - t.mean()
        self.chosen, self.losses = self.ridge or self.ridges[0], {}
        if self.ridge is None:
            a, b = next(StratifiedKFold(3, shuffle=True, random_state=SEED).split(x, kinds(y, t)))
            for ridge in self.ridges:
                tau = self._learn(x[a], r[a], q[a], ridge).predict(x[b], self.straight(x[b]))
                self.losses[ridge] = float(((r[b] - q[b] * tau) ** 2).mean())
            self.chosen = min(self.losses, key=self.losses.get)
        self.machine = self._learn(x, r, q, self.chosen)
        return self

    def predict(self, x):
        return self.machine.predict(x, self.straight(x))

    def slopes(self, x):
        """How the effect moves with each answer: the kernel's slope and the straight part's."""
        return self.machine.slopes(x) + self.machine.theta[-x.shape[1] :]


class LineLearner(CausalMachine):
    """The same loss with a straight line and nothing else."""

    def __init__(self, line: float = 30.0):
        super().__init__(centres=0, ridge=1.0, line=line, rounds=0)


class ForestLearner:
    """The same loss with a random forest: a causal forest in its simplest form."""

    def fit(self, x, y, t, m=None):
        m, q = usual(x, y, t) if m is None else m, t - t.mean()
        self.model = RandomForestRegressor(300, max_depth=6, min_samples_leaf=200, max_features=0.5, n_jobs=settings.WORKERS, random_state=SEED).fit(x, (y - m) / q, sample_weight=q**2)
        return self

    def predict(self, x):
        return self.model.predict(x)


class TwoModels:
    """T-learner: one boosted model for those with the offer, one for those without, and the difference."""

    def fit(self, x, y, t, m=None):
        leaf = max(30, len(x) // 400)
        self.models = [HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, min_samples_leaf=leaf, random_state=SEED).fit(x[t == v], y[t == v] > 0) for v in (0, 1)]
        return self

    def predict(self, x):
        without, with_ = (m.predict_proba(x)[:, 1] for m in self.models)
        return with_ - without


class CrossModels(TwoModels):
    """X-learner (Kuenzel and others, 2019): each group's model fills in what the other group would have done."""

    def fit(self, x, y, t, m=None):
        super().fit(x, y, t)
        without, with_ = (m.predict_proba(x)[:, 1] for m in self.models)
        self.share, told = t.mean(), {"max_depth": 3, "learning_rate": 0.05, "max_iter": 60, "min_samples_leaf": max(30, len(x) // 400), "random_state": SEED}
        self.gained = HistGradientBoostingRegressor(**told).fit(x[t == 1], (y - without)[t == 1])
        self.missed = HistGradientBoostingRegressor(**told).fit(x[t == 0], (with_ - y)[t == 0])
        return self

    def predict(self, x):
        return self.share * self.missed.predict(x) + (1 - self.share) * self.gained.predict(x)


class QiniRegression:
    """Uplift regression whose penalty is chosen by the Qini curve itself (after Belbahri, Murua, Gandouet and Partovi Nia, 2020)."""

    grid = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)

    @staticmethod
    def _wide(x, t):
        return np.column_stack([x, t, x * t[:, None]])

    def _model(self, c):
        return LogisticRegression(C=c, l1_ratio=1.0, solver="liblinear", max_iter=300)

    def fit(self, x, y, t, m=None):
        y, value = (y > 0).astype(int), np.zeros(len(self.grid))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=SEED).split(x, kinds(y, t)):
            for i, c in enumerate(self.grid):
                tau = self._gap(self._model(c).fit(self._wide(x[a], t[a]), y[a]), x[b])
                value[i] += area(tau, scores(y[b], t[b]))
        self.model = self._model(self.grid[int(value.argmax())]).fit(self._wide(x, t), y)
        return self

    def _gap(self, model, x):
        return model.predict_proba(self._wide(x, np.ones(len(x))))[:, 1] - model.predict_proba(self._wide(x, np.zeros(len(x))))[:, 1]

    def predict(self, x):
        return self._gap(self.model, x)


class Risk:
    """What most companies do: ask those first who are most likely to go. It learns from customers without the offer."""

    def __init__(self, bad: float = 1.0, centres: int = CENTRES):
        self.bad, self.centres = bad, centres  # 1 if y = 1 is the bad end (leaving), -1 if it is the good one (coming back)

    def fit(self, x, y, t, m=None):
        p = CausalMachine.straight(x)
        self.machine = RecursiveFeatureMachine(self.centres, 1.0, 20.0, 30.0, 1, 1, learns_from=4000).fit(x[t == 0], squares(y[t == 0]), p[t == 0])
        return self

    def predict(self, x):
        return self.bad * self.machine.predict(x, CausalMachine.straight(x))

    def slopes(self, x):
        return self.bad * (self.machine.slopes(x) + self.machine.theta[-x.shape[1] :])


def out_of_fold(makers: dict, x, y, t, folds: int = 5, seed: int = SEED) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Every customer is judged by models that have never met them. Returns the answers and m(x)."""
    answers, m = {name: np.zeros(len(y)) for name in makers}, np.zeros(len(y))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, kinds(y, t)):
        inner = usual(x[a], y[a], t[a])
        p = CausalMachine.straight(x)
        m[b] = RecursiveFeatureMachine(CENTRES, 1.0, 20.0, 30.0, 1, 1, learns_from=3000).fit(x[a], squares(y[a]), p[a]).predict(x[b], p[b])
        for name, make in makers.items():
            answers[name][b] = make().fit(x[a], y[a], t[a], inner).predict(x[b])
    return answers, m
