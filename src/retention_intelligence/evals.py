"""The evals: what the model must show before anybody is contacted because of it.

They read the tables in reports/ and need neither the data nor a trained model, so that they run in a second and after every change of the code.
A failed eval says what happens next:

    release    the new model stays in the drawer, and the old one stays in use
    level      learn the level again (Platt's line) before any money is spent
    offer      nobody is contacted, and the pilot comes first

I set the limits after I had seen the first results. For this model they are therefore a description, and only for the next one are they an exam.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .features import CLOCKS, FLAGS, NEVER, NUMBERS, WORDS
from .persuade import MACHINE

CENTRE, PLAIN = "Cox with the feature machine", "Cox with two clocks"


def before(reports: Path) -> pd.DataFrame:
    read = lambda name: pd.read_csv(reports / f"{name}.csv")
    told = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    exam, against = read("exam").set_index("model"), read("exam_against").set_index("rival")
    level, groups, moved = read("calibration").set_index("way"), read("exam_groups"), read("learn_against_exam")
    rules, qini = read("thresholds").set_index(["offer", "rule"]), read("qini_shop_womens").set_index("model")
    earns = rules.loc["as hoped", "earns"]
    risk = read("value_at_risk").set_index("case")
    asked = {*NUMBERS, *FLAGS, *WORDS, *CLOCKS}
    rows = [
        ("Forbidden questions among the inputs (family, children, origin)", float(sum(n in asked for n in NEVER)), "<=", 0.0, "release"),
        ("AUC on unseen customers", exam.loc[CENTRE, "auc"], ">=", 0.68, "release"),
        ("AUC won against the plain Cox model, lower end of the range", against.loc[PLAIN, "low"], ">=", 0.01, "release"),
        ("Leavers in the riskiest tenth, times the average", exam.loc[CENTRE, "lift of the first tenth"], ">=", 1.8, "release"),
        ("Worst AUC in any group of customers", groups["auc"].min(), ">=", 0.60, "release"),
        ("Gap between promised and real shares", level.loc["Platt's line", "gap"], "<=", 0.015, "level"),
        ("Largest gap in any group of customers", (groups["promised"] - groups["real"]).abs().max(), "<=", 0.04, "level"),
        ("Learning part and exam look alike (largest PSI)", moved["psi"].max(), "<=", 0.1, "level"),
        ("The rule from the costs earns more than asking nobody", earns["The rule from the costs"], ">=", 0.0, "offer"),
        ("The rule from the costs against the best single cut", earns["The rule from the costs"] - earns["One cut that earned most"], ">=", 0.0, "offer"),
        ("Effect ranking beats risk ranking (women's e-mail, lower end)", told["shop_womens"]["machine against risk"][1], ">=", 0.0, "offer"),
        ("Qini of the causal machine is above drawing lots", qini.loc[MACHINE, "low"], ">=", 0.0, "offer"),
        ("CVaR isn't below VaR", float((risk["CVaR"] - risk["VaR"]).min()), ">=", 0.0, "release"),
    ]  # fmt: skip
    out = pd.DataFrame(rows, columns=["eval", "value", "sign", "limit", "if it fails"])
    out["passed"] = [(v <= l) if s == "<=" else (v >= l) for v, s, l in zip(out["value"], out["sign"], out["limit"])]
    return out
