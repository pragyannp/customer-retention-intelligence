"""What the machine gets to see, in groups that somebody in the business would name, and the preparation that is learnt from the learning part only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from . import settings

GROUPS = {
    "The contract": ["contract_age"],
    "The handset": ["handset_age", "handset_share", "months_before_handset", "handsets_per_year", "models_per_handset", "handset_price"],
    "The bill": [
        "bill", "plan", "bill_life", "bill_total", "bill_adjusted", "bill_change", "plan_share", "overage_share", "price_per_minute", "bill_trend",
        "bill_against_life", "overage_minutes", "roaming",
    ],
    "How much they talk": [
        "minutes", "minutes_total", "calls_total", "minutes_life", "calls_life", "minutes_3", "calls_3", "minutes_6", "calls_6", "attempted", "completed", "placed",
        "received", "completed_voice", "short_calls", "three_way", "waiting", "forwarded", "directory", "off_peak", "peak",
    ],
    "Where it is going": [
        "minutes_change", "minutes_trend", "minutes_against_life", "minutes_now", "peak_share", "data_share", "received_share", "wireless_share",
    ],
    "Network and help line": [
        "failed_share", "dropped_share", "blocked_share", "unanswered_share", "failed", "help_calls", "help_share", "help_minutes",
    ],
    "The household": ["lines", "lines_active", "lines_active_share", "years_at_address", "adults", "income", "cars"],
}  # fmt: skip
NUMBERS = [name for names in GROUPS.values() for name in names]
FLAGS = [
    "refurbished", "spending_limit", "dual_band", "credit_card", "new_user", "not_new_user", "truck", "camper", "no_usage", "no_change", "no_half_year",
    "no_household", "no_web_entry", "no_price", "no_address", "no_income", "no_cars", "no_adults",
]  # fmt: skip
WORDS = ["credit_class", "area", "neighbourhood", "web", "home", "dwelling", "household", "dwelling_size"]
CLOCKS = ["tenure", "handset_months"]
COMPARED = len(NUMBERS) + len(WORDS)  # the machine compares customers by their numbers and by the meaning of their words. These columns come first
NEVER = ["ethnic", "marital", "kid0_2", "kid3_5", "kid6_10", "kid11_15", "kid16_17"]  # who gets an offer shouldn't depend on them


class Caps(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Pulls the outermost values in, to the 0.1% and 99.9% points of the learning part, and takes the logarithm where a few giants stretch the scale."""

    def __init__(self, tail: float = 0.001, skew: float = 3.0):
        self.tail, self.skew = tail, skew

    def fit(self, x, y=None):
        x = pd.DataFrame(x).astype(float)
        self.feature_names_in_, self.n_features_in_ = np.asarray(x.columns, object), x.shape[1]
        self.low_, self.high_ = x.quantile(self.tail).to_numpy(), x.quantile(1 - self.tail).to_numpy()
        inside = x.clip(self.low_, self.high_, axis=1)
        self.logs_ = ((inside.min() >= 0) & (inside.skew() > self.skew)).to_numpy()
        return self

    def transform(self, x):
        x = np.clip(pd.DataFrame(x).to_numpy(float), self.low_, self.high_)
        x[:, self.logs_] = np.log1p(x[:, self.logs_])
        return x


class Clock(TransformerMixin, BaseEstimator):
    """One column for every month, so that the hazard may jump wherever it wants. Months with few customers join the month before.
    A tick is written as 3 and not as 1, which makes the penalty on a jump nine times smaller than on everything else."""

    def __init__(self, fewest: int = 150, tick: float = 3.0):
        self.fewest, self.tick = fewest, tick

    def fit(self, x, y=None):
        self.months_ = []
        for v in np.asarray(x, int).T:
            seen, count = np.unique(v, return_counts=True)
            self.months_.append(seen[count >= min(self.fewest, len(v) // 200)])
        return self

    def transform(self, x):
        out = []
        for v, months in zip(np.asarray(x, int).T, self.months_, strict=True):
            place = np.clip(np.searchsorted(months, v, side="right") - 1, 0, len(months) - 1)
            out.append(self.tick * np.eye(len(months), dtype=np.float32)[place])
        return np.hstack(out)

    def get_feature_names_out(self, names=None):
        return np.array([f"{c} {m}" for c, months in zip(CLOCKS, self.months_, strict=True) for m in months], object)


def _name(part: str, name: str) -> str:
    return f"{name} (share)" if part == "meaning" else name


def table(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns the pipeline asks for. Only arithmetic inside one row, so nothing is learnt here."""
    return frame.assign(handset_months=np.floor(frame["handset_age"].fillna(frame["tenure"])).astype(int))[[*NUMBERS, *FLAGS, *WORDS, *CLOCKS]]


def prepare(numbers: list[str] = NUMBERS, flags: list[str] = FLAGS, words: list[str] = WORDS, clocks: bool = True) -> ColumnTransformer:
    """Caps, gaps, scale, words and clocks. A word goes in twice: as the share of leavers who carry it, where nobody's own answer counts (cross-fitting),
    and as a column of its own. The columns by which the machine compares come first."""
    folds = StratifiedKFold(5, shuffle=True, random_state=settings.SEED)
    parts = [
        ("numbers", Pipeline([("caps", Caps()), ("gaps", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numbers),
        ("meaning", Pipeline([("share", TargetEncoder(target_type="binary", cv=folds)), ("scale", StandardScaler())]), words),
        ("flags", "passthrough", flags),
        ("words", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=300, sparse_output=False, dtype=np.float32), words),
    ]
    return ColumnTransformer([*parts, ("clocks", Clock(), CLOCKS)] if clocks else parts, verbose_feature_names_out=_name)
