"""python scripts/export_for_website.py <website folder> : writes assets/js/leaving-data.js, a small copy of the model that runs in a browser.

The copy knows six answers instead of ninety-two. It is again a machine that remembers customers and compares, but it remembers 120 AVERAGES of
at least twenty people each, so that nobody's own row leaves the project. It learns from what the big machine says, and not from who left.
How close it comes is written to reports/website_copy.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from retention_intelligence import exam, pipeline, settings, threshold, value
from retention_intelligence.machine import RecursiveFeatureMachine, distances, squares

REMEMBERED, FEWEST = 120, 20
ASKED = ["contract", "handset", "bill", "minutes", "now", "help"]
read = lambda name: pd.read_csv(settings.REPORTS / f"{name}.csv")
short = lambda v, digits=3: json.loads(json.dumps(np.round(np.asarray(v, float), digits).tolist()))


def visible(x: pd.DataFrame) -> np.ndarray:
    """The six answers of the page, on scales where equal steps mean about the same."""
    return pd.DataFrame(
        {
            "contract": np.log(x["tenure"].clip(6, 60)),
            "handset": np.log1p(x["handset_months"].clip(0, 40)),
            "bill": np.log(x["bill"].fillna(x["bill"].median()).clip(10, 250)),
            "minutes": np.log1p(x["minutes_3"].fillna(0).clip(0, 3000)),
            "now": x["minutes_now"].fillna(1).clip(0, 2.5),
            "help": np.log1p(x["help_calls"].fillna(0).clip(0, 20)),
        }
    ).to_numpy(float)


def ticks(months: np.ndarray, seen: list[int]) -> np.ndarray:
    return np.eye(len(seen))[np.clip(np.searchsorted(seen, months, side="right") - 1, 0, len(seen) - 1)]


def small_copy(p, model) -> tuple[dict, pd.DataFrame]:
    level = pipeline.load("level")

    def says(part: str) -> np.ndarray:  # the big machine's log hazard, after calibration
        eta = model[-1].eta(model[:-1].transform(p.of(part)[0]))
        return level["slope"] * eta + (level["slope"] - 1) * p.log_r + level["level"]

    x, target = p.of("learn")[0], says("learn")
    z = visible(x)
    middle, spread = z.mean(0), z.std(0)
    z = (z - middle) / spread
    clocks = model[0].named_transformers_["clocks"].months_
    seen = [[int(m) for m in clocks[0]], [int(m) for m in clocks[1]]]
    straight = lambda x, z: np.hstack([ticks(x["tenure"].to_numpy(int), seen[0]), ticks(x["handset_months"].to_numpy(int), seen[1]), z])
    m = RecursiveFeatureMachine(1500, 1.0, 0.3, 1.0, 2, steps=1).fit(z.astype(np.float32), squares(target), straight(x, z).astype(np.float32))
    scale = m.weights / m.length
    groups = KMeans(REMEMBERED, n_init=2, random_state=settings.SEED).fit(z * scale)
    size = np.bincount(groups.labels_, minlength=REMEMBERED)
    centres = np.round(groups.cluster_centers_[size >= FEWEST], 3)
    kernel = lambda z: np.exp(-distances(z * scale, centres)).astype(float)
    phi = np.hstack([kernel(z), straight(x, z), np.ones((len(z), 1))])
    penalty = np.r_[np.full(len(centres), 0.5), np.full(sum(map(len, seen)), 2.0), np.full(len(ASKED), 1.0), 0.0]
    theta = np.linalg.solve(phi.T @ phi + np.diag(penalty), phi.T @ target)
    a, b = len(centres), len(seen[0])
    c = len(seen[1])
    copy = {
        "asked": ASKED, "middle": short(middle, 4), "spread": short(spread, 4), "scale": short(scale, 4), "centres": short(centres), "beta": short(theta[:a], 4),
        "contract": [seen[0], short(theta[a : a + b], 4)], "handset": [seen[1], short(theta[a + b : a + b + c], 4)], "line": short(theta[a + b + c : -1], 4), "level": round(float(theta[-1]), 4),
    }  # fmt: skip
    rows = []
    for part in ("learn", "exam"):
        x, y = p.of(part)
        z, big = (visible(x) - middle) / spread, says(part)
        mine = np.hstack([kernel(z), straight(x, z), np.ones((len(z), 1))]) @ theta
        rows.append({"part": part, "customers": len(y), "share of the big machine's differences": 1 - np.var(big - mine) / np.var(big), "auc of the big machine": exam.auc(big, y), "auc of the copy": exam.auc(mine, y),
                     "spread between people with the same six answers": np.std(big - mine)})  # fmt: skip
    copy["others"] = round(float(np.std(big - mine)), 3)  # how much people with the same six answers still differ
    w = threshold.weights(y)
    copy["everybody"] = short(np.quantile(np.random.default_rng(1).choice(big, 200_000, p=w), np.linspace(0.005, 0.995, 100)))
    copy["remembered"] = [len(centres), int(size[size >= FEWEST].min())]
    return copy, pd.DataFrame(rows)


def a_year(p, model) -> dict:
    """Average and variance of what one customer costs in a year, for years of different weather. The browser adds up as many customers as it likes."""
    x, y = p.of("exam")
    level, w = pipeline.load("level"), threshold.weights(y)
    drawn = level["slope"] * np.log(model[-1].opinions(model[:-1].transform(x), 100)) + (level["slope"] - 1) * p.log_r + level["level"]
    h, money, rest = np.minimum(np.exp(drawn), 0.5), settings.MARGIN * np.maximum(p.bill("exam"), 0), value.left_over()
    doubt = float(np.std(np.log(w @ h)))
    h, rows = h.mean(1), []
    for z in np.exp(np.linspace(np.log(0.15), np.log(5), 36)):
        stay = np.exp(-h * z)
        gone = np.stack([stay**t * (1 - stay) for t in range(len(rest))], 1)
        first, second = w @ (money * (gone @ rest)), w @ (money**2 * (gone @ rest**2))
        rows.append([round(float(z), 4), round(float(first), 4), round(float(second - first**2), 2), round(float(w @ gone.sum(1)), 5)])
    return {"years": rows, "margin": round(float(w @ money) * rest[0], 3), "doubt": round(doubt, 4), "churn": settings.CHURN, "weather": settings.WEATHER}


def campaigns() -> list[dict]:
    told, out = json.loads((settings.REPORTS / "metrics.json").read_text(encoding="utf-8")), []
    for key, name in (("shop_womens", "women"), ("shop_mens", "men"), ("campaign", "calls")):
        c = read(f"qini_curve_{key}")
        lines = {}
        for model, line in (("Causal feature machine", "listens"), ("Risk alone", "risk")):
            g = c[c["model"] == model]
            lines[line] = short(1000 * np.interp(np.linspace(0, 1, 101), g["share"], g["gained"]), 2)
        out.append(
            {"name": name, "customers": told[key]["customers"], "without": round(told[key]["without"], 4), "effect": round(told[key]["effect"], 4), "error": round(told[key]["error"], 4), **lines}
        )
    return out


def main(website: Path) -> None:
    p, model = pipeline.Parts(), pipeline.load()
    copy, close = small_copy(p, model)
    close.to_csv(settings.REPORTS / "website_copy.csv", index=False, lineterminator="\n")
    psi = json.loads((settings.REPORTS / "metrics.json").read_text(encoding="utf-8"))["psi"]
    data = {
        "copy": copy, "year": a_year(p, model), "campaigns": campaigns(),
        "settings": {"margin": settings.MARGIN, "annuity": round(threshold.annuity(), 4), "contact": settings.CONTACT, "hope": settings.HOPE, "measured": round(psi["mean"], 3)},
    }  # fmt: skip
    text = "/* leaving-data.js: written by scripts/export_for_website.py of the project customer-retention-intelligence. Totals and averages only, no customer's own row. */\n"
    out = website / "assets" / "js" / "leaving-data.js"
    out.write_text(text + "window.PNP_LEAVINGDATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(close.round(4).to_string(), f"\n{out.stat().st_size / 1024:.0f} KB, averages remembered and fewest people in one: {copy['remembered']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
