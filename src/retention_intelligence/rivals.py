"""Everybody the machine has to beat. All of them get the same prepared answers, clocks included, and the same share of the search."""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

from . import hazard, settings
from .features import CLOCKS, NUMBERS, prepare
from .model import CoxMachine

BENT = ["handset_age", "handset_share", "minutes_change", "bill", "minutes", "minutes_trend", "minutes_now", "minutes_against_life", "handset_price", "help_calls",
        "plan", "bill_life", "failed_share", "handsets_per_year", "price_per_minute"]  # fmt: skip


class Bends(BaseEstimator):
    """Adds a cubic spline for every question that is known to bend."""

    def __init__(self, knots=6):
        self.knots = knots

    def fit(self, x, y=None):
        self.which_ = [NUMBERS.index(n) for n in BENT]
        self.spline_ = SplineTransformer(self.knots, degree=3, knots="quantile", include_bias=False, extrapolation="constant").fit(x[:, self.which_])
        return self

    def transform(self, x):
        return np.hstack([x, self.spline_.transform(x[:, self.which_])]).astype(np.float32)


class BoostedCox(ClassifierMixin, BaseEstimator):
    """Trees that grow one after the other on the same Cox likelihood, as in the first version of this project."""

    def __init__(self, depth=4, eta=0.05, child=20.0, rows=0.8, columns=0.6, ridge=10.0, trees=700, churn=settings.CHURN, seed=settings.SEED):
        self.depth, self.eta, self.child, self.rows, self.columns = depth, eta, child, rows, columns
        self.ridge, self.trees, self.churn, self.seed = ridge, trees, churn, seed

    def fit(self, x, y, watch=None):
        y = np.asarray(y, float)
        self.classes_, self.log_r_ = np.array([0, 1]), hazard.sampling(y.mean(), self.churn)
        told = {"max_depth": self.depth, "eta": self.eta, "min_child_weight": self.child, "subsample": self.rows, "colsample_bytree": self.columns, "lambda": self.ridge,
                "base_score": 0.0, "tree_method": "hist", "nthread": settings.WORKERS, "seed": self.seed, "disable_default_eval_metric": 1}  # fmt: skip
        learn = xgb.DMatrix(x, label=y, base_margin=np.full(len(y), -4.0))
        extra = {}
        if watch is not None:
            seen = xgb.DMatrix(watch[0], label=watch[1], base_margin=np.full(len(watch[1]), -4.0))
            extra = {"evals": [(seen, "stop")], "custom_metric": lambda f, d: ("loss", hazard.loss(f, d.get_label(), self.log_r_)), "early_stopping_rounds": 60, "verbose_eval": False}
        self.trees_ = xgb.train(told, learn, min(self.trees, settings.TREES), obj=lambda f, d: hazard.cox(f, y, self.log_r_)[1:], **extra)
        return self

    def eta_(self, x):
        best = getattr(self.trees_, "best_iteration", None)
        return self.trees_.predict(xgb.DMatrix(x, base_margin=np.full(len(x), -4.0)), output_margin=True, iteration_range=(0, 0 if best is None else best + 1))

    def predict_proba(self, x):
        p = hazard.link(self.eta_(x), self.log_r_)[1]
        return np.column_stack([1 - p, p])


class Simple(ClassifierMixin, BaseEstimator):
    """The rule a shopkeeper would use: count how often customers with a contract and a handset of this age have left."""

    def __init__(self, churn=settings.CHURN):
        self.churn = churn

    @staticmethod
    def _cell(x):
        tenure, handset = np.asarray(x[CLOCKS[0]]), np.asarray(x[CLOCKS[1]])
        return np.digitize(tenure, [10, 11, 13, 18, 24]) * 10 + np.digitize(handset, [6, 10, 13, 18, 24])

    def fit(self, x, y):
        cell, y = self._cell(x), np.asarray(y, float)
        self.classes_, self.usual_ = np.array([0, 1]), y.mean()
        self.log_r_ = hazard.sampling(y.mean(), self.churn)
        self.share_ = {c: (y[cell == c].sum() + 20 * y.mean()) / ((cell == c).sum() + 20) for c in np.unique(cell)}
        return self

    def predict_proba(self, x):
        p = np.array([self.share_.get(c, self.usual_) for c in self._cell(x)])
        return np.column_stack([1 - p, p])


def all_of_them(best: dict[str, dict] | None = None, centres: int = settings.CENTRES) -> dict[str, tuple[BaseEstimator, str]]:
    """Every candidate, and whether it answers for the sample or for the world."""
    best, w = best or {}, settings.WORKERS
    mine = {**best.get("Cox with the feature machine", {}), "centres": centres}
    trees = {"n_estimators": 700, **best.get("Boosted trees (XGBoost)", {})}
    trees["n_estimators"] = min(trees["n_estimators"], settings.TREES)
    made = lambda model, *between: Pipeline([("prepare", prepare()), *between, ("model", model)])
    return {
        "A count by age of contract and handset": (Simple(), "sample"),
        "Logistic regression": (made(LogisticRegression(C=0.01, max_iter=2000)), "sample"),
        "Cox with two clocks": (made(CoxMachine(centres=0)), "world"),
        "Cox with two clocks and splines": (made(CoxMachine(centres=0), ("bends", Bends())), "world"),
        "Random forest": (made(RandomForestClassifier(min(400, settings.TREES), min_samples_leaf=5, max_features=0.15, n_jobs=w, random_state=settings.SEED)), "sample"),
        "Neural network": (made(MLPClassifier((64, 32), alpha=1.0, batch_size=512, learning_rate_init=1e-3, early_stopping=True, n_iter_no_change=5, max_iter=40, random_state=settings.SEED)), "sample"),
        "Boosted trees (XGBoost)": (made(xgb.XGBClassifier(**{"max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 10, "reg_lambda": 10, **trees}, n_jobs=w, random_state=settings.SEED)), "sample"),
        "Boosted Cox": (made(BoostedCox(**best.get("Boosted Cox", {}))), "world"),
        "Cox with an ordinary kernel": (made(CoxMachine(**{**mine, "rounds": 0})), "world"),
        "Cox with the feature machine": (made(CoxMachine(**mine)), "world"),
    }  # fmt: skip


def in_sample(p: np.ndarray, log_r: float, says: str) -> np.ndarray:
    """All chances on the scale of the sample, where they can be compared with what happened."""
    if says == "sample":
        return p
    odds = p / (1 - p) * np.exp(log_r)
    return odds / (1 + odds)
