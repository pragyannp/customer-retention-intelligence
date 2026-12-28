"""From the original files to a decision, one step at a time. Every step leaves its result in artifacts/ and reports/.

read      a first look at both tables, the cleaning log, and what the numbers say about leaving
airline   the invented airline: Kaplan-Meier, Cox, RFM scores, empirical Bayes, and a promotion that was no experiment
tune      hyperparameters: random search on three folds, the settings by hand in the same race
groups    what every group of features is worth when it is left out
size      the learning curve: who needs how many customers?
race      model selection: every candidate on the same five folds
learn     the final model, and all rivals on the same customers
exam      once, on customers whom nobody has met: ranking, calibration, and where the model is wrong
clock     the hazard itself: the two clocks, its distribution over the customers, and how sure the model is of each
explain   what the machine looks at, what every group of questions is worth, and one customer step by step
persuade  two e-mails of a clothing shop: CATE, Qini curves, and whether risk and effect point the same way
campaign  three retention campaigns of a telephone company: does asking help at all?
decide    whom to contact: the rule from the costs, against the usual cuts
worth     value at risk of a portfolio of 100,000 customers, with and without the programme
plan      the A/B test that is still to be run, and what a pilot is worth
evals     may the model be used?
"""

from __future__ import annotations

import json
import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.base import clone

from . import airline, calibration, cleaning, data, evals, exam, experiment, hazard, monitor, persuade, qini, rivals, settings, threshold, tuning, uplift, value
from . import features as f
from .ab_test import plan as plan_of
from .machine import outer
from .model import pipeline as recipe

log = logging.getLogger(__name__)
CENTRE, OLD = tuning.MACHINE, tuning.COX


def note(name: str, thing: object) -> None:
    """Writes a result into reports/metrics.json, from which every text and picture takes its numbers."""
    path = settings.REPORTS / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    kept[name] = thing
    plain = lambda v: v.item() if hasattr(v, "item") else (v.tolist() if hasattr(v, "tolist") else str(v))
    path.write_text(json.dumps(kept, indent=1, ensure_ascii=False, default=plain) + "\n", encoding="utf-8", newline="\n")


def noted(name: str):
    return json.loads((settings.REPORTS / "metrics.json").read_text(encoding="utf-8"))[name]


def table(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    settings.REPORTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(settings.REPORTS / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    return frame


def keep(thing: object, name: str) -> None:
    settings.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (settings.ARTIFACTS / f"{name}.pkl").write_bytes(pickle.dumps(thing))


def load(name: str = "model"):
    """Something that an earlier step has kept. These files are written by this program only and never come from elsewhere."""
    return pickle.loads((settings.ARTIFACTS / f"{name}.pkl").read_bytes())


class Parts:
    """The customers, and the three parts they fall into: learn, set (the level and the cut) and exam."""

    def __init__(self) -> None:
        self.all = data.telephone()
        self.y, self.x = self.all["left_"].to_numpy(int), f.table(self.all)
        self.rows = data.split(self.y)
        self.log_r = hazard.sampling(self.y[self.rows["learn"]].mean(), settings.CHURN)

    def of(self, part: str) -> tuple[pd.DataFrame, np.ndarray]:
        r = self.rows[part]
        return self.x.iloc[r], self.y[r]

    def bill(self, part: str) -> np.ndarray:
        """The monthly charge. Where the bill is unknown, the usual one."""
        r = self.rows[part]
        return self.all["bill"].iloc[r].fillna(self.all["bill"].iloc[self.rows["learn"]].median()).to_numpy(float)


# ---- look -------------------------------------------------------------------------------------------------------------


def read() -> None:
    table(data.ask("03_checks", "00_open"), "checks")
    table(cleaning.log(), "cleaning_log")
    p = Parts()
    table(cleaning.verify(p.all), "cleaning_verified")
    x, y = p.of("learn")
    w = threshold.weights(y)
    rows = []
    for clock, edges in (("tenure", range(6, 61)), ("handset_months", range(0, 49))):
        v = x[clock].to_numpy()
        for m in edges:
            g = v == m
            if g.sum() >= 100:
                rows.append({"clock": clock, "month": m, "customers": int(g.sum()), "left in the sample": y[g].mean(), "left in the world": (w * y)[g].sum() / w[g].sum()})
    table(pd.DataFrame(rows), "clocks_raw")
    one = [{"question": n, "auc alone": max(a := exam.auc(np.nan_to_num(x[n].to_numpy(float), nan=np.nanmedian(x[n])), y), 1 - a), "more means": "leaves" if a > 0.5 else "stays",
            "missing": x[n].isna().mean(), "group": g} for g, names in f.GROUPS.items() for n in names]  # fmt: skip
    table(pd.DataFrame(one).sort_values("auc alone", ascending=False), "one_at_a_time")
    moved = [{"question": n, "psi": monitor.psi(x[n].to_numpy(float), p.of("exam")[0][n].to_numpy(float))} for n in f.NUMBERS]
    table(pd.DataFrame(moved).sort_values("psi", ascending=False), "learn_against_exam")
    note("data", {"customers": len(p.all), "left in the sample": p.y.mean(), "left in the world": settings.CHURN, "log r": p.log_r, "numbers": len(f.NUMBERS), "yes or no": len(f.FLAGS),
                  "words": len(f.WORDS), **{k: len(v) for k, v in p.rows.items()}})  # fmt: skip


def airline_() -> None:
    members, months = data.members(), data.months()
    lives = airline.lives(members)
    curve = table(airline.kaplan_meier(lives["life"].to_numpy(), lives["left"].to_numpy()), "airline_survival")
    x = pd.DataFrame({"Value of the customer (log)": np.log(lives["value"]), "Star card": lives["card"] == "Star", "Aurora card": lives["card"] == "Aurora", "Woman": lives["gender"] == "Female",
                      "College": lives["education"] == "College", "Joined with the promotion": lives["promotion"] == 1}).astype(float)  # fmt: skip
    ratios, p_value = airline.cox(x, lives["life"].to_numpy(), lives["left"].to_numpy())
    table(ratios, "airline_cox")
    habits, told = airline.shrink(airline.habits(months, members))
    table(habits.groupby("flew 2017")[["counted", "bayes", "then"]].mean().assign(members=habits.groupby("flew 2017").size()).reset_index(), "airline_habits")
    before, now = airline.photo(months, members, 12), airline.photo(months, members, 18)
    _, borders = airline.rfm(before)
    score, _ = airline.rfm(now, borders)
    known = airline.lives(members[members["joined"] <= 12].assign(cancelled=lambda d: d["cancelled"].where(d["cancelled"] <= 12)))
    known["life"] = np.where(known["left"] == 1, known["cancelled"], 12) - known["joined"]
    chance = airline.clock(6, airline.kaplan_meier(known["life"].astype(int).to_numpy(), known["left"].to_numpy()), now["age"].to_numpy())
    left = now["left"].to_numpy()
    a, b = airline.deciles(-score.astype(float), left), airline.deciles(chance, left)
    table(a.rename(columns={"left": "by RFM score"}).assign(**{"by the clock": b["left"]}), "airline_deciles")
    table(airline.promotion(months, members), "airline_promotion")
    note("airline", {"members": len(members), "left": int(lives["left"].sum()), "left in month 8": int(curve.loc[8, "left"]), "hazard in month 8": curve.loc[8, "hazard"],
                     "usual hazard": float(curve.loc[curve["month"].between(1, 36) & (curve["month"] != 8), "hazard"].mean()), "cox p": p_value, "bayes": told,
                     "auc rfm": exam.auc(-score.astype(float), left), "auc clock": exam.auc(chance, left), "photo members": len(now), "photo left": left.mean()})  # fmt: skip


# ---- learn ------------------------------------------------------------------------------------------------------------


def tune() -> None:
    p = Parts()
    x, y = p.of("learn")
    t = table(tuning.search(x, y, settings.TRIES), "tuning")
    hand = t[t["how"] == "by hand"].set_index("model")["loss"]
    note("tuning", {who: {"tries": len(g), "best": g["loss"].min(), "by hand": hand[who], "settings": tuning.best()[who]} for who, g in t.groupby("model")})


def groups() -> None:
    """What is every group of features worth? The machine learns without it, on two thirds of the learning part, and is judged on the last third."""
    p = Parts()
    x, y = p.of("learn")
    a, b = next(tuning.StratifiedKFold(3, shuffle=True, random_state=settings.SEED + 2).split(x, y))
    told = {**tuning.best()[CENTRE], "centres": min(settings.CENTRES, 1500)}

    def judge(numbers: list[str], words: list[str], clocks: bool = True) -> tuple[float, float, int]:
        ready = f.prepare(numbers, words=words, clocks=clocks)
        z, seen = ready.fit_transform(x.iloc[a], y[a]).astype(np.float32), ready.transform(x.iloc[b]).astype(np.float32)
        m = rivals.CoxMachine(**told, compared=len(numbers) + len(words)).fit(z, y[a])
        eta = m.eta(seen)
        return exam.auc(eta, y[b]), hazard.loss(eta, y[b], m.log_r_), z.shape[1]

    cases = {"Nothing": (f.NUMBERS, f.WORDS)} | {g: ([n for n in f.NUMBERS if n not in names], f.WORDS) for g, names in f.GROUPS.items()} | {"The words": (f.NUMBERS, [])}
    rows = [{"left out": g, "columns": k, "auc": u, "log loss": v} for g, told_ in cases.items() for u, v, k in [judge(*told_)]]
    u, v, k = judge(f.NUMBERS, f.WORDS, clocks=False)
    rows.append({"left out": "The two clocks", "columns": k, "auc": u, "log loss": v})
    t = pd.DataFrame(rows)
    table(t.assign(**{"auc lost": t["auc"].iloc[0] - t["auc"], "loss added": t["log loss"] - t["log loss"].iloc[0]}), "feature_groups")


def size() -> None:
    """Who needs how many customers? Settings that are right for 60,000 are far too loose for 1,000, so every model may try five of them on each
    sample. One half of the part that sets the cut is the judge of the tries, and the other half gives the result."""
    p = Parts()
    x, y = p.of("learn")
    seen, came = p.of("set")
    half, rows, best = len(seen) // 2, [], tuning.best()
    few = min(settings.CENTRES, 2000)
    stiff = [{}, {"ridge": 0.75, "line": 10.0}, {"ridge": 2.0, "line": 60.0}, {"ridge": 5.0, "line": 300.0}, {"ridge": 12.0, "line": 1000.0}]
    for n in [v for v in (1000, 3000, 10_000, 30_000, len(y)) if v <= len(y)]:
        for turn in range({1000: 5, 3000: 4, 10_000: 3}.get(n, 1)):
            some = np.random.default_rng(turn).permutation(len(y))[:n]
            ready = f.prepare()
            z = ready.fit_transform(x.iloc[some], y[some]).astype(np.float32)
            watch, last = (ready.transform(v).astype(np.float32) for v in (seen.iloc[:half], seen.iloc[half:]))
            tries = {
                CENTRE: [rivals.CoxMachine(**{**best[CENTRE], "centres": few, **told}) for told in stiff],
                "Cox with two clocks": [rivals.CoxMachine(centres=0, line=v) for v in (10.0, 60.0, 300.0, 1000.0, 3000.0)],
                OLD: [rivals.BoostedCox(**{**best[OLD], **told}) for told in ({}, {"depth": 4}, {"depth": 3}, {"depth": 2}, {"depth": 1})],
            }
            for name, models in tries.items():
                got = []
                for m in models:
                    m = m.fit(z, y[some], watch=(watch, came[:half].astype(float))) if name == OLD else m.fit(z, y[some])
                    says = m.eta_ if name == OLD else m.eta
                    got.append((hazard.loss(says(watch), came[:half], m.log_r_), says(last), m.log_r_))
                k = int(np.argmin([g[0] for g in got]))
                rows.append({"customers": n, "turn": turn, "model": name, "auc": exam.auc(got[k][1], came[half:]), "log loss": hazard.loss(got[k][1], came[half:], got[k][2]), "try": k})
            table(pd.DataFrame(rows), "learning_curve")


def race() -> None:
    """Every candidate on the same folds of the learning part. The machine remembers fewer customers here than in the end."""
    p = Parts()
    x, y = p.of("learn")
    file, rows = settings.REPORTS / "race.csv", []
    if file.exists():
        rows = pd.read_csv(file).to_dict("records")
    done = {(r["model"], int(r["fold"])) for r in rows}
    folds = list(tuning.StratifiedKFold(settings.FOLDS, shuffle=True, random_state=settings.SEED + 1).split(x, y))
    for name, (model, says) in rivals.all_of_them(tuning.best(), centres=min(settings.CENTRES, 2000)).items():
        for i, (a, b) in enumerate(folds):
            if (name, i) in done:
                continue
            q = rivals.in_sample(clone(model).fit(x.iloc[a], y[a]).predict_proba(x.iloc[b])[:, 1], hazard.sampling(y[a].mean(), settings.CHURN), says)
            rows.append({"model": name, "fold": i, "auc": exam.auc(q, y[b]), "log loss": exam.nll(q, y[b])})
            table(pd.DataFrame(rows), "race")
        log.info("%s  %.4f", name, np.mean([r["auc"] for r in rows if r["model"] == name]))


def learn() -> None:
    """The final model on the whole learning part. The rivals learn from the same customers, for the exam."""
    p = Parts()
    x, y = p.of("learn")
    came = p.of("set")[1]
    chances = load("chances") if (settings.ARTIFACTS / "chances.pkl").exists() else {}
    for name, (model, says) in rivals.all_of_them(tuning.best(), centres=settings.CENTRES).items():
        if name in chances:
            continue
        model.fit(x, y)
        chances[name] = {part: rivals.in_sample(model.predict_proba(p.of(part)[0])[:, 1], p.log_r, says) for part in ("set", "exam")}
        log.info("%s  AUC on the part that sets the cut: %.4f", name, exam.auc(chances[name]["set"], came))
        if name == CENTRE:
            keep(model, "model")
        keep(chances, "chances")
    trail = []  # what each round of learning the weights brings
    watch = lambda model, machine: trail.append(
        {"round": len(trail), "log loss": hazard.loss(machine.predict(z[:, : model.first_], z), came, p.log_r), "auc": exam.auc(machine.predict(z[:, : model.first_], z), came)}
    )
    told = {**tuning.best()[CENTRE], "centres": min(settings.CENTRES, 2000), "rounds": 4}
    small = recipe(**told)
    ready = small[:-1].fit_transform(x, y)
    z = small[:-1].transform(p.of("set")[0]).astype(np.float32)
    clone(small[-1]).set_params(watch=watch).fit(ready, y)
    table(pd.DataFrame(trail), "rounds")


# ---- judge ------------------------------------------------------------------------------------------------------------


def exam_() -> None:
    p, chances = Parts(), load("chances")
    y, came = p.of("exam")[1], p.of("set")[1]
    lines, against = exam.judge({k: v["exam"] for k, v in chances.items()}, y, CENTRE)
    table(lines, "exam")
    table(against, "exam_against")
    q, before = chances[CENTRE]["exam"], chances[CENTRE]["set"]
    table(calibration.compare(before, came, q, y), "calibration")
    platt = calibration.Platt().fit(before, came)
    keep({"slope": platt.slope, "level": platt.level}, "level")
    note("platt", {"slope": platt.slope, "level": platt.level})
    table(pd.concat([calibration.curve(q, y).assign(way="Nothing"), calibration.curve(platt(q), y).assign(way="Platt's line")]), "calibration_curve")
    x, out = p.of("exam")[0], []
    for question, group in {
        "Age of the contract": pd.cut(x["tenure"], [0, 9, 13, 24, 36, 99], labels=["6 to 9 months", "10 to 13", "14 to 24", "25 to 36", "over 36"]),
        "Age of the handset": pd.cut(x["handset_months"], [-1, 5, 9, 13, 24, 99], labels=["under 6 months", "6 to 9", "10 to 13", "14 to 24", "over 24"]),
        "Bill": pd.qcut(p.bill("exam"), 4, labels=["lowest quarter", "second", "third", "highest quarter"]),
    }.items():
        for g in pd.Series(group).cat.categories:
            m = np.asarray(group == g)
            out.append({"question": question, "group": g, "customers": int(m.sum()), "auc": exam.auc(q[m], y[m]), "promised": platt(q)[m].mean(), "real": y[m].mean()})
    table(pd.DataFrame(out), "exam_groups")
    o = np.argsort(-q, kind="stable")
    w = threshold.weights(y)
    tenth = np.minimum((np.cumsum(w[o]) * 10).astype(int), 9)
    table(pd.DataFrame([{"tenth": i + 1, "left in the world": (w * y)[o][tenth == i].sum() / w[o][tenth == i].sum()} for i in range(10)]), "exam_deciles")


def calibrated(q: np.ndarray, log_r: float) -> np.ndarray:
    """From the chance in the sample to a true chance in the world: first Platt's line, then the correction for the sample."""
    level = load("level")
    z = level["slope"] * calibration.logit(q) + level["level"] - log_r
    return 1 / (1 + np.exp(-z))


def _at(x: pd.DataFrame, clock_: str, month: int) -> pd.DataFrame:
    """The same people in another month. A handset is never older than the contract, and the ratios of both ages follow."""
    contract = np.full(len(x), month) if clock_ == "tenure" else np.maximum(x["tenure"], month)
    handset = np.minimum(x["handset_age"].fillna(month), month) if clock_ == "tenure" else np.full(len(x), month)
    return x.assign(
        tenure=contract, contract_age=np.log(contract), handset_age=handset, handset_months=np.floor(np.maximum(handset, 0)).astype(int), handset_share=handset / contract,
        months_before_handset=contract - handset, handsets_per_year=x["handsets_per_year"] * x["tenure"] / contract,
    )  # fmt: skip


def clock() -> None:
    p, m = Parts(), load()
    x, y = p.of("exam")
    ready = m[:-1].transform(x)
    model = m[-1]
    eta, doubt = model.eta(ready), model.doubt(ready)
    w = threshold.weights(y)
    keep({"eta": eta, "doubt": doubt}, "exam_hazard")
    grid = np.linspace(-6.5, -1.5, 81)
    share, _ = np.histogram(eta, grid, weights=w, density=True)
    table(pd.DataFrame({"log hazard": (grid[1:] + grid[:-1]) / 2, "density": share}), "hazard_distribution")
    # both clocks for a hundred ordinary customers. What hangs together moves together, and everything else stays as it is
    usual = x.iloc[np.sort(np.argsort(np.abs(eta - np.average(eta, weights=w)))[:100])]
    rows = []
    for name, column in (("contract", "tenure"), ("handset", "handset_months")):
        part = m[0].named_transformers_["clocks"].months_[f.CLOCKS.index(column)]
        moved = pd.concat([_at(usual, column, int(i)) for i in part])
        h = np.log(model.opinions(m[:-1].transform(moved), 400)).reshape(len(part), len(usual), -1).mean(1)
        low, middle, high = np.exp(np.quantile(h, [0.05, 0.5, 0.95], axis=1))
        rows += [{"clock": name, "month": i, "hazard": b, "low": a, "high": c} for i, a, b, c in zip(part, low, middle, high)]
    table(pd.DataFrame(rows), "hazard_clocks")
    note("hazard", {"middle customer": float(np.exp(np.median(eta))), "average chance": float((w * -np.expm1(-np.exp(eta))).sum()), "typical doubt": float(np.median(doubt)),
                    "quantiles": dict(zip(["1%", "10%", "50%", "90%", "99%"], np.quantile(rng_draw(eta, w), [0.01, 0.1, 0.5, 0.9, 0.99]).tolist()))})  # fmt: skip


def rng_draw(v: np.ndarray, w: np.ndarray, size: int = 200_000) -> np.ndarray:
    """Hazards of customers drawn from the world and not from the sample."""
    return np.exp(np.random.default_rng(settings.SEED).choice(v, size, p=w))


def explain() -> None:
    p, m = Parts(), load()
    x, y = p.of("exam")
    rng = np.random.default_rng(settings.SEED)
    some = np.sort(rng.permutation(len(x))[: min(len(x), 8000)])
    x, y = x.iloc[some], y[some]
    ready, model = m[:-1].transform(x).astype(np.float32), m[-1]
    names, base = list(m[0].get_feature_names_out()), exam.auc(model.eta(ready), y)
    machine, k = model.machine_, f.COMPARED
    line = machine.theta[-ready.shape[1] :]
    slopes = machine.slopes(ready[:, :k]) + line[:k]
    keep(outer(slopes), "directions")
    asked = {**{g: [names.index(n) for n in v] for g, v in f.GROUPS.items()}, "The contract": [names.index("contract_age"), *(i for i, n in enumerate(names) if n.startswith("tenure "))],
             "The handset": [*(names.index(n) for n in f.GROUPS["The handset"]), *(i for i, n in enumerate(names) if n.startswith("handset_months "))]}  # fmt: skip
    asked["Words, marks and yes-or-no"] = [i for i in range(len(names)) if not any(i in v for v in asked.values())]
    rows = []
    for g, cols in asked.items():
        lost = []
        for _ in range(3):
            z = ready.copy()
            z[:, cols] = z[rng.permutation(len(z))][:, cols]
            lost.append(base - exam.auc(model.eta(z), y))
        rows.append({"group": g, "questions": len(cols), "auc lost": np.mean(lost), "spread": np.std(lost, ddof=1)})
    table(pd.DataFrame(rows).sort_values("auc lost", ascending=False), "groups")
    table(pd.DataFrame({"question": names[:k], "weight": machine.weights, "pull": np.sqrt((slopes**2).mean(0)), "direction": slopes.mean(0)}).sort_values("pull", ascending=False), "importance")
    # partial dependence, for five questions that somebody can act on or see
    bends = []
    few = ready[:1500]
    for n in ("handset_share", "minutes_now", "minutes_change", "bill", "help_calls", "price_per_minute"):
        j = names.index(n)
        for v in np.quantile(ready[:, j], np.linspace(0.02, 0.98, 25)):
            z = few.copy()
            z[:, j] = v
            bends.append({"question": n, "scaled": v, "log hazard": model.eta(z).mean()})
    raw = m[0].named_transformers_["numbers"]
    b = pd.DataFrame(bends)
    caps, scale = raw["caps"], raw["scale"]
    at = {n: i for i, n in enumerate(f.NUMBERS)}
    back = lambda n, v: (lambda u: np.expm1(u) if caps.logs_[at[n]] else u)(v * scale.scale_[at[n]] + scale.mean_[at[n]])
    b["value"] = [back(n, v) for n, v in zip(b["question"], b["scaled"])]
    table(b, "partial_dependence")
    # one customer, step by step: the average customer, then what each group of answers does
    eta = model.eta(ready)
    who = int(np.argsort(eta)[int(0.97 * len(eta))])
    middle, z, steps = ready.mean(0), None, []
    z = np.repeat(middle[None], 1, axis=0).astype(np.float32)
    last = float(model.eta(z)[0])
    steps.append({"step": "The average customer", "log hazard": last, "change": 0.0})
    for g in pd.DataFrame(rows).sort_values("auc lost", ascending=False)["group"]:
        z[:, asked[g]] = ready[who, asked[g]]
        now = float(model.eta(z)[0])
        steps.append({"step": g, "log hazard": now, "change": now - last})
        last = now
    table(pd.DataFrame(steps), "one_customer")


# ---- persuade ---------------------------------------------------------------------------------------------------------


def _uplift(name: str, x, y, t, bad: float, value_: np.ndarray | None = None) -> dict:
    """Every way of choosing, on customers it hasn't met. The value is what a changed outcome is worth, 1 if only its number counts."""
    file = settings.ARTIFACTS / f"answers_{name}.pkl"
    answers, m = load(f"answers_{name}") if file.exists() else uplift.out_of_fold(persuade.makers(bad), x, y, t, settings.FOLDS)
    keep((answers, m), f"answers_{name}")
    s = -bad * qini.scores(y, t, m)  # positive is good news, in both experiments
    told = {k: (v if k == persuade.RISK else -bad * v) for k, v in answers.items()}
    drawn = qini.draws(told, s, settings.TIMES)
    lines, curves = [], []
    for k, v in told.items():
        parts = qini.by_share(v, s)
        low, high = np.quantile(drawn[k], [0.025, 0.975])
        lines.append({"model": k, "qini": qini.area(v, s), "low": low, "high": high, "better than lots": (drawn[k] > 0).mean(), "first third": parts[0][0], "last third": parts[-1][0],
                      "offers that keep 85%": qini.keeps(v, s)})  # fmt: skip
        share, total = qini.curve(v, s)
        curves.append(pd.DataFrame({"model": k, "share": share, "gained": total}))
    table(pd.DataFrame(lines), f"qini_{name}")
    table(pd.concat(curves), f"qini_curve_{name}")
    cells, bayes = persuade.grid(told[persuade.RISK], told[persuade.MACHINE], y, t)
    table(cells, f"grid_{name}")
    d = drawn[persuade.MACHINE] - drawn[persuade.RISK]
    note(name, {"customers": len(y), "asked": t.mean(), "effect": s.mean(), "error": s.std() / np.sqrt(len(s)), "without": y[t == 0].mean(), "with": y[t == 1].mean(), "grid": bayes,
                "machine against risk": [d.mean(), *np.quantile(d, [0.025, 0.975])]})  # fmt: skip
    return told


def persuade_() -> None:
    for mail in ("womens", "mens"):
        x, y, t, d = persuade.shop(mail)
        _uplift(f"shop_{mail}", x, y, t, -1.0)
        # do risk and effect point the same way? The machine's own directions, on everybody
        m = uplift.usual(x, y, t)
        effect, risk = uplift.CausalMachine().fit(x, y, t, m).slopes(x), uplift.Risk(-1.0).fit(x, y, t).slopes(x)
        a, b = outer(effect), outer(risk)
        first = lambda c: np.linalg.eigh(c)[1][:, -1]
        table(pd.DataFrame({"question": [persuade.SAID[n] for n in persuade.SHOP], "of the effect": np.sqrt(np.diag(a)), "of the risk": np.sqrt(np.diag(b)),
                            "effect rises": effect.mean(0), "risk rises": risk.mean(0)}), f"directions_{mail}")  # fmt: skip
        kept = noted(f"shop_{mail}")
        angle = float(np.degrees(np.arccos(min(1.0, abs(first(a) @ first(b))))))
        note(f"shop_{mail}", {**kept, "angle": angle, "alike": float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))})
        if mail == "womens":
            rows = []
            for name, g in d.groupby(np.select([(d["bought_mens"] == 1) & (d["bought_womens"] == 1), d["bought_womens"] == 1], ["both", "women's only"], "men's only")):
                got = g["mail"] == mail
                for what in ("visit", "bought", "spend"):
                    u, v = g.loc[got, what], g.loc[~got, what]
                    rows.append(
                        {
                            "bought last year": name,
                            "outcome": what,
                            "customers": len(g),
                            "with": u.mean(),
                            "without": v.mean(),
                            "effect": u.mean() - v.mean(),
                            "error": np.sqrt(u.var() / len(u) + v.var() / len(v)),
                        }
                    )
            table(pd.DataFrame(rows), "shop_segments")


def campaign() -> None:
    x, y, t = persuade.campaign()
    _uplift("campaign", x, y, t, 1.0)
    counts = experiment.count(y, t)
    psi = experiment.posterior(*counts)
    keep(psi, "psi")
    h, edges = np.histogram(psi, np.linspace(0.5, 1.5, 101), density=True)
    table(pd.DataFrame({"psi": (edges[1:] + edges[:-1]) / 2, "density": h}), "psi_posterior")
    note("psi", {**experiment.tell(psi), "called": counts[1], "called and left": counts[0], "not called": counts[3], "not called and left": counts[2]})


# ---- decide -----------------------------------------------------------------------------------------------------------


def decide() -> None:
    p, chances, psi = Parts(), load("chances"), noted("psi")
    (came, y), bill_set, bill = (p.of("set")[1], p.of("exam")[1]), p.bill("set"), p.bill("exam")
    chance = {part: calibrated(chances[CENTRE][part], p.log_r) for part in ("set", "exam")}
    keep(chance, "chance")
    out = []
    for name, ratio in (("as hoped", settings.HOPE), ("as measured", psi["mean"])):
        cuts, curve = threshold.choose(chance["set"], bill_set, came, ratio)
        out.append(threshold.compare(chance["exam"], bill, y, cuts, ratio).assign(offer=name, psi=ratio))
        table(curve.assign(psi=ratio), f"threshold_curve_{name.replace(' ', '_')}")
        note(f"cuts {name}", cuts)
    table(pd.concat(out), "thresholds")
    bills = np.arange(10, 251, 5.0)
    table(pd.concat([pd.DataFrame({"bill": bills, "psi": r, "chance": threshold.border(bills, r)}) for r in (0.7, settings.HOPE, 0.9, psi["mean"])]), "border")
    w, rows = threshold.weights(y), []
    for name in (CENTRE, OLD, "Cox with two clocks", "Logistic regression"):  # what a better ranking is worth in dollars
        level = calibration.Platt().fit(chances[name]["set"], came)
        z = calibration.logit(level(chances[name]["exam"])) - p.log_r
        q = 1 / (1 + np.exp(-z))
        for r in (0.6, 0.7, settings.HOPE, 0.9, psi["mean"]):
            yes = threshold.worth(q, bill, r) > 0
            rows.append({"model": name, "psi": r, "contacted": (w * yes).sum(), "earns": threshold.earns(y, w, bill, yes, r)})
    table(pd.DataFrame(rows), "worth_of_the_model")
    rows = [{"psi": r, "cost": c, "earns": threshold.earns(y, w, bill, yes := threshold.worth(chance["exam"], bill, r, c) > 0, r, c), "contacted": (w * yes).sum()}
            for r in (0.6, 0.7, 0.8, 0.9, 0.95) for c in (1.0, 2.0, 5.0, 10.0)]  # fmt: skip
    table(pd.DataFrame(rows), "what_if")


def worth() -> None:
    """With the programme, everybody above the border is asked again in each month."""
    p, m, psi = Parts(), load(), noted("psi")
    x, y = p.of("exam")
    bill = np.maximum(p.bill("exam"), 0)
    kind, money = value.people(y), settings.MARGIN * bill
    level = load("level")  # the same line that made the chances true, written for the logarithm of the hazard
    drawn = level["slope"] * np.log(m[-1].opinions(m[:-1].transform(x), 200)) + (level["slope"] - 1) * p.log_r + level["level"]
    opinions = np.minimum(np.exp(drawn), 0.5).astype(np.float32)
    middle = opinions.mean(axis=1, keepdims=True)
    told = {
        "Luck alone": value.years(middle, kind, money, 0.0, settings.YEARS),
        "and doubt about the model": value.years(opinions, kind, money, 0.0, settings.YEARS),
        "and the weather": value.years(opinions, kind, money, settings.WEATHER, settings.YEARS),
    }
    base = told["and the weather"][0]
    paid = np.diff(np.r_[0, value.left_over()[0] - value.left_over()])  # what a dollar in each month is worth today
    paid = np.r_[paid[1:], value.left_over()[-1]]
    for name, ratio in (("with offers as good as hoped", settings.HOPE), ("with offers as good as measured", psi["mean"])):
        yes = threshold.worth(load("chance")["exam"], bill, ratio) > 0
        loss, went = value.years(np.where(yes[:, None], ratio * opinions, opinions), kind, money, settings.WEATHER, settings.YEARS)
        still = np.exp(-ratio * opinions[yes].mean(1, keepdims=True) * np.arange(settings.HORIZON))  # nobody calls those who have already gone
        cost = settings.CONTACT * float(np.bincount(kind, minlength=len(yes))[yes] @ (still @ paid))
        told[f"all three, {name}"] = (loss + cost, went)
        # who was kept until New Year goes on paying, for as long as people with such a hazard do
        h, year = opinions[yes].mean(1, keepdims=True), settings.HORIZON
        later = (np.exp(-ratio * h[:, 0] * year) - np.exp(-h[:, 0] * year)) * (np.exp(-h * np.arange(1, year + 1)) @ paid) * paid[-1]
        after = float(np.bincount(kind, minlength=len(yes))[yes] @ (later * money[yes]))
        note(f"programme {name}", {"asked in a month": yes[kind].mean(), "cost in a year": cost, "saved on average": float((base - loss - cost).mean()), "comes in after the year": after})
    table(value.table({k: v[0] for k, v in told.items()}).assign(left=[v[1].mean() for v in told.values()]), "value_at_risk")
    edges = np.linspace(min(v[0].min() for v in told.values()) * 0.98, np.quantile(base, 0.998), 91)
    table(pd.concat([pd.DataFrame({"case": k, "loss": (edges[1:] + edges[:-1]) / 2, "density": np.histogram(v[0], edges, density=True)[0]}) for k, v in told.items()]), "loss_distribution")
    note("portfolio", {"customers": len(kind), "years": settings.YEARS, "margin of a year": float(money[kind].sum() * value.left_over()[0]), "weather": settings.WEATHER})


def plan() -> None:
    p, psi = Parts(), load("psi")
    y, w, bill = p.of("exam")[1], threshold.weights(p.of("exam")[1]), p.bill("exam")
    chance = load("chance")["exam"]
    yes = threshold.worth(chance, bill, settings.HOPE) > 0
    if yes.sum() < 100:  # an offer so weak that the rule asks hardly anybody can still be tested, on those with the highest risk
        yes = chance >= np.quantile(chance, 0.9)
    point = threshold.earns(y, w, bill, yes, 0.0, 0.0)  # what a perfect offer would keep among those asked
    spent = 1e5 * (w * yes).sum() * settings.CONTACT
    risky = float((w * y * yes).sum() / (w * yes).sum())
    sizes = [250, 500, 1000, 2000, 4000, 8000, 16000]
    table(experiment.pilot(psi, point, spent, risky, sizes), "pilot")
    note("plan", {**plan_of(risky, settings.HOPE), "for an effect as measured": plan_of(risky, float(psi.mean()))["people in each group"], "earned by a perfect offer": point, "spent": spent,
                  "psi where it breaks even": 1 - spent / point, "chance that it earns": float((psi < 1 - spent / point).mean())})  # fmt: skip


def evals_() -> bool:
    result = table(evals.before(settings.REPORTS), "evals")
    for r in result.to_dict("records"):
        log.info("%s  %s", "passed" if r["passed"] else "FAILED", r["eval"])
    return bool(result["passed"].all())


STEPS = {"read": read, "airline": airline_, "tune": tune, "groups": groups, "size": size, "race": race, "learn": learn, "exam": exam_, "clock": clock, "explain": explain, "persuade": persuade_, "campaign": campaign,
         "decide": decide, "worth": worth, "plan": plan, "evals": evals_}  # fmt: skip


def run(step: str) -> None:
    log.info("%s", step)
    if STEPS[step]() is False:
        raise SystemExit("At least one eval failed. reports/evals.csv says which, and what happens next.")
