"""The airline, whose members have a whole life on record: when they joined, how they flew, and when they left. The data is invented by its
publisher, so it serves to show the methods and to catch their traps. Nothing about real airlines follows from it.

    Kaplan-Meier     S(t) = prod over s <= t of (1 - d_s / n_s)
    Cox              h(t | x) = h_0(t) exp(b'x), by the partial likelihood (Breslow's way with ties)
    empirical Bayes  k_i of n_i months with a flight,  p_i ~ Beta(a, b),  a and b learnt from everybody:  (a + k_i) / (a + b + n_i)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import chi2

END = 24  # December 2018


def lives(members: pd.DataFrame) -> pd.DataFrame:
    """Months from joining until leaving, or until the last page of the file."""
    left = members["cancelled"].notna()
    return members.assign(left=left.astype(int), life=np.where(left, members["cancelled"], END) - members["joined"]).astype({"life": int})


def kaplan_meier(life: np.ndarray, left: np.ndarray) -> pd.DataFrame:
    months = np.arange(0, life.max() + 1)
    at_risk = np.array([(life >= m).sum() for m in months])
    gone = np.bincount(life[left == 1], minlength=len(months))
    h = gone / np.maximum(at_risk, 1)
    s = np.cumprod(1 - h)
    error = s * np.sqrt(np.cumsum(gone / np.maximum(at_risk * (at_risk - gone), 1)))  # Greenwood
    return pd.DataFrame({"month": months, "at risk": at_risk, "left": gone, "hazard": h, "stays": s, "error": error})


def cox(x: pd.DataFrame, life: np.ndarray, left: np.ndarray, steps: int = 20) -> tuple[pd.DataFrame, float]:
    """Newton on the partial likelihood. Returns the hazard ratios with their ranges, and the likelihood ratio test of the whole model."""
    order = np.argsort(-life, kind="stable")
    z = ((x - x.mean()) / x.std()).to_numpy(float)[order]
    t, d, b = life[order], left[order], np.zeros(x.shape[1])
    last = np.searchsorted(-t, -t, side="right") - 1  # everybody who lived at least as long
    pairs = np.einsum("ij,ik->ijk", z, z)

    def look(b):
        r = np.exp(z @ b)
        s0, s1, s2 = np.cumsum(r)[last], np.cumsum(r[:, None] * z, axis=0)[last], np.cumsum(r[:, None, None] * pairs, axis=0)[last]
        m = s1 / s0[:, None]
        g = (d[:, None] * (z - m)).sum(0)
        h = np.einsum("i,ijk->jk", d, s2 / s0[:, None, None]) - np.einsum("i,ij,ik->jk", d, m, m)
        return float((d * (z @ b - np.log(s0))).sum()), g, h

    start, g, h = look(b)
    for _ in range(steps):
        step = np.linalg.solve(h, g)
        b = b + step
        now, g, h = look(b)
        if np.abs(step).max() < 1e-8:
            break
    error = np.sqrt(np.diag(np.linalg.inv(h)))
    ratios = pd.DataFrame({"question": x.columns, "hazard ratio": np.exp(b), "low": np.exp(b - 1.96 * error), "high": np.exp(b + 1.96 * error)})
    return ratios, float(chi2.sf(2 * (now - start), x.shape[1]))


def prior(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """a and b of the Beta distribution that explains best how different the members are (type II maximum likelihood)."""

    def loss(v):
        a, b = np.exp(v)
        return -np.sum(betaln(a + k, b + n - k) - betaln(a, b))

    a, b = np.exp(minimize(loss, [0.5, 0.5], method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4}).x)
    return float(a), float(b)


def habits(months: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """How often did members fly in 2017, and what did they do in 2018? Only members who were there from the first to the last month."""
    whole = members.loc[(members["joined"] < 1) & members["cancelled"].isna(), "id"]
    m = months[months["id"].isin(whole)]
    fly = (m["flights"] > 0).astype(int)
    first, then = (fly[g].groupby(m.loc[g, "id"]).agg(["sum", "count"]) for g in (m["month"] <= 12, m["month"] > 12))
    return first.join(then, lsuffix=" 2017", rsuffix=" 2018").rename(columns=lambda c: c.replace("sum", "flew").replace("count", "months")).reset_index()


def shrink(h: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """The habit of each member as it was counted, and as empirical Bayes sees it. 2018 is the judge."""
    k, n, then = h["flew 2017"].to_numpy(), h["months 2017"].to_numpy(), (h["flew 2018"] / h["months 2018"]).to_numpy()
    asleep = k == 0  # members who never fly are a kind of their own, so they aren't mixed with the others
    a, b = prior(k[~asleep], n[~asleep])
    counted, bayes = k / n, np.where(asleep, k / n, (a + k) / (a + b + n))
    error = lambda p: float(((p - then) ** 2)[~asleep].mean())
    told = {"a": a, "b": b, "members": int((~asleep).sum()), "asleep": int(asleep.sum()), "error counted": error(counted), "error bayes": error(bayes),
            "error everybody the same": error(np.full(len(k), counted[~asleep].mean())), "error of pure luck": float((then * (1 - then) / h["months 2018"])[~asleep].mean()),
            "correlation of both years": float(np.corrcoef(counted[~asleep], then[~asleep])[0, 1])}  # fmt: skip
    return h.assign(counted=counted, bayes=bayes, then=then), told


def photo(months: pd.DataFrame, members: pd.DataFrame, day: int, ahead: int = 6) -> pd.DataFrame:
    """The members on the last day of one month: recency, frequency, monetary, their age as members, and whether they left within the next months."""
    here = members[(members["joined"] < day) & ~(members["cancelled"] <= day)].set_index("id")
    past = months[(months["month"] <= day) & months["id"].isin(here.index)]
    flown = past[past["flights"] > 0]
    out = pd.DataFrame(index=here.index)
    out["recency"] = (day - flown.groupby("id")["month"].max()).reindex(out.index).fillna(day)
    year = past[past["month"] > day - 12].groupby("id")
    out["frequency"], out["monetary"] = year["flights"].sum().reindex(out.index).fillna(0), year["earned"].sum().reindex(out.index).fillna(0)
    out["age"], out["value"] = day - here["joined"], here["value"]
    out["left"] = ((here["cancelled"] > day) & (here["cancelled"] <= day + ahead)).astype(int)
    return out.reset_index()


def rfm(frame: pd.DataFrame, borders: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The classic score: a fifth of the members for each point, three questions, 3 to 15 points. The borders come from an earlier photo."""
    borders = borders or {c: np.unique(np.quantile(frame[c], [0.2, 0.4, 0.6, 0.8])) for c in ("recency", "frequency", "monetary")}
    points = {c: np.searchsorted(b, frame[c], side="right") for c, b in borders.items()}
    return (4 - points["recency"]) + points["frequency"] + points["monetary"] + 3, borders


def clock(months_ahead: int, table: pd.DataFrame, age: np.ndarray) -> np.ndarray:
    """The chance of leaving soon by nothing but the age of the membership, from the hazards of those who joined earlier."""
    h = np.r_[table["hazard"].to_numpy(), np.full(200, table["hazard"].tail(24).mean())]
    return 1 - np.array([np.prod(1 - h[a + 1 : a + 1 + months_ahead]) for a in np.asarray(age, int)])


def deciles(score: np.ndarray, left: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """The members in ten equal groups, the most likely leavers first. Ties are broken by lot."""
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), -score))
    return pd.DataFrame([{"tenth": i + 1, "members": len(g), "left": left[g].mean()} for i, g in enumerate(np.array_split(order, 10))])


def promotion(months: pd.DataFrame, members: pd.DataFrame, seed: int = 0, times: int = 500) -> pd.DataFrame:
    """Those who joined from February to April 2018 all got the promotion, and nobody else did. So it was no experiment, and only a double difference helps:
    did these three months change more from 2017 to 2018 than May to September did? For leaving, the file ends too early for the others,
    so there only the same three months a year before are left to compare with."""
    new = members[(members["joined"] >= 1) & (members["joined_month"].between(2, 9))].copy()
    flights = months.merge(new[["id", "joined"]], on="id")
    early = flights[(flights["month"] - flights["joined"]).between(1, 3)].groupby("id")["flights"].mean()
    new["flights"] = new["id"].map(early)
    new["left soon"] = ((new["cancelled"] - new["joined"]) <= 8).astype(float).where(new["joined"] + 8 <= END)
    new["season"], new["year"] = (new["joined_month"] <= 4).astype(int), new["joined_year"] - 2017
    rng, rows = np.random.default_rng(seed), []
    for what in ("flights", "left soon"):
        d = new[new[what].notna()]
        cells = {(s, y): d.loc[(d["season"] == s) & (d["year"] == y), what].to_numpy() for s in (0, 1) for y in (0, 1)}
        others = len(cells[0, 1]) > 0
        two = lambda c: (c[1, 1].mean() - c[1, 0].mean()) - ((c[0, 1].mean() - c[0, 0].mean()) if others else 0)
        drawn = [two({k: rng.choice(v, len(v)) for k, v in cells.items() if len(v)}) for _ in range(times)]
        rows.append({"what": what, "with": cells[1, 1].mean(), "a year before": cells[1, 0].mean(), "others": cells[0, 1].mean() if others else np.nan, "others a year before": cells[0, 0].mean(),
                     "difference": two(cells), "low": np.quantile(drawn, 0.025), "high": np.quantile(drawn, 0.975), "members": len(d)})  # fmt: skip
    return pd.DataFrame(rows)
