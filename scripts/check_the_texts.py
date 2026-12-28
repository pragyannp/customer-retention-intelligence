"""python scripts/check_the_texts.py [projects.json of the website] : works out the numbers of the README, the model card, the memo and the web page
from reports/, and looks whether they really stand there. After a new run it says which sentences have to change."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent
read = lambda name, key=None: pd.read_csv(HOME / "reports" / f"{name}.csv", index_col=key)
CENTRE, CAUSAL, LINE, RISK = "Cox with the feature machine", "Causal feature machine", "Straight line (R-learner)", "Risk alone"


def facts() -> list[tuple[str, str]]:
    """Which texts (r README, c card, m memo, w web page), and what has to stand in them."""
    told = json.loads((HOME / "reports" / "metrics.json").read_text(encoding="utf-8"))
    exam, against, rules = read("exam", "model"), read("exam_against", "rival"), read("thresholds").query("offer == 'as hoped'").set_index("rule")
    sober = read("thresholds").query("offer == 'as measured'").set_index("rule")
    women, men, risk, plan, psi = read("qini_shop_womens", "model"), read("qini_shop_mens", "model"), read("value_at_risk", "case"), told["plan"], told["psi"]
    tenth, hazard = read("exam_deciles")["left in the world"], told["hazard"]["quantiles"]
    clock = read("hazard_clocks").query("clock == 'contract'").set_index("month")["hazard"]
    dollars, million = lambda v: f"${abs(v):,.0f}", lambda v: f"${v / 1e6:.1f} million"
    span = lambda t, m: f"({t.loc[m, 'low']:.2f} to {t.loc[m, 'high']:.2f})"
    out = []
    for m in exam.index:
        e = exam.loc[m]
        out.append(("r", f"({e['auc low']:.3f} to {e['auc high']:.3f})"))
        out.append(("r", f"{e['lift of the first tenth']:.2f}"))
    for m in ("Cox with two clocks", "Random forest", CENTRE, "Boosted Cox"):
        out.append(("cw" if m != "Boosted Cox" else "crw", f"{exam.loc[m, 'auc']:.3f}"))
        out.append(("c", f"{exam.loc[m, 'log loss']:.4f}"))
    for m in women.index:
        out += [("r", f"{women.loc[m, 'qini']:.2f}".replace("-0.00", "0.00")), ("r", span(women, m)), ("r", span(men, m)), ("r", f"{men.loc[m, 'qini']:.2f}")]
    a, b, k = against.loc["Cox with two clocks"], against.loc["Boosted Cox"], against.loc["Cox with an ordinary kernel"]
    out += [
        ("r", f"{a['auc won']:.3f} in AUC ({a['low']:.3f} to {a['high']:.3f})"), ("r", f"by {-b['auc won']:.3f} ({-b['high']:.3f} to {-b['low']:.3f})"), ("c", f"better by {-b['auc won']:.3f}"),
        ("r", f"+{k['auc won']:.3f} ({k['low']:.3f} to {k['high']:.3f})"),
        ("rw", f"{tenth.iloc[0]:.1%}"), ("rw", f"{tenth.iloc[-1]:.1%}"), ("rw", f"{clock[9]:.1%}"), ("rw", f"{clock[11]:.1%}"),
        ("rw", f"{hazard['50%']:.1%}"), ("rw", f"{hazard['90%']:.1%}"), ("r", f"above {hazard['99%']:.0%}"),
        ("r", f"{told['shop_womens']['with']:.1%}"), ("r", f"{told['shop_womens']['without']:.1%}"), ("r", f"{told['shop_mens']['with']:.1%}"),
        ("rw", f"{women.loc[CAUSAL, 'offers that keep 85%']:.0%}"), ("rw", f"{told['shop_womens']['customers']:,}"), ("w", f"{told['shop_womens']['angle']:.0f} degrees"),
        ("w", f"{women.loc[CAUSAL, 'qini']:.2f} {span(women, CAUSAL)}"), ("w", f"{women.loc[LINE, 'qini']:.2f} for the straight line"), ("w", f"{abs(women.loc[RISK, 'qini']):.2f} for the risk"),
        ("rw", f"{psi['median']:.2f}"), ("rcw", f"{psi['low']:.2f}"), ("rcw", f"{psi['high']:.2f}"), ("w", f"chance of {1 - psi['helps at all']:.0%} that the calls did harm"),
        ("w", f"{psi['called and left']} of the {psi['called']:,}"), ("w", f"{psi['not called and left']} of the {psi['not called']:,}"), ("m", f"about {1 - psi['median']:.0%}"),
        ("rw", f"{told['shop_womens']['grid']['kept']:.0%} of the differences"), ("rw", f"only {told['campaign']['grid']['kept']:.0%} do"),
        ("rmw", dollars(rules.loc["The rule from the costs", "earns"])), ("rcmw", f"{rules.loc['The rule from the costs', 'contacted']:.1%} of the customers"), ("r", f"earns {dollars(sober.loc['The rule from the costs', 'earns'])}"),
        ("rmw", dollars(rules.loc["The riskiest tenth", "earns"])), ("r", dollars(rules.loc["Cut with the best F2", "earns"])), ("r", f"calls {rules.loc['Cut with the best F2', 'contacted']:.0%}"),
        ("rmw", million(risk.loc["and the weather", "VaR"])), ("rmw", million(risk.loc["and the weather", "average"])), ("w", million(risk.loc["Luck alone", "VaR"])),
        *(("r", f"| ${risk.loc[c, 'average'] / 1e6:.2f}m | ${risk.loc[c, 'VaR'] / 1e6:.2f}m | ${risk.loc[c, 'CVaR'] / 1e6:.2f}m |") for c in risk.index[:3]), ("r", f"about {round(risk.loc['and the weather', 'left'], -2):,.0f} of them"),
        ("r", f"{plan['leave with offer']:.1%} leave instead of {plan['leave without offer']:.1%}"), ("rw", f"{plan['people in each group']:,}"), ("rw", f"{plan['for an effect as measured']:,}"),
        ("r", f"below {plan['psi where it breaks even']:.2f}"), ("rw", f"{plan['chance that it earns']:.0%}"), ("r", dollars(read("pilot", "people in each group").loc[4000, "worth a month"])),
        ("w", dollars(read("what_if").query("psi == 0.7 and cost == 5")["earns"].iloc[0])), ("w", f"{len(read('evals'))} evals"),
        ("r", f"from {told['airline']['bayes']['error counted']:.3f} to {told['airline']['bayes']['error bayes']:.3f}"), ("c", f"{read('calibration', 'way').loc['Platt' + chr(39) + 's line', 'gap'] * 100:.1f} points"),
        ("r", f"differ by {read('calibration', 'way').loc['Platt' + chr(39) + 's line', 'gap'] * 100:.1f} points"), ("r", f"It was {read('calibration', 'way').loc['Nothing', 'gap'] * 100:.1f} before"),
        *(("r", f"from {'a log loss of ' if m == CENTRE else ''}{told['tuning'][m]['by hand']:.5f} to {told['tuning'][m]['best']:.5f}") for m in (CENTRE, "Boosted Cox")),
        ("c", f"±{1.645 * told['hazard']['typical doubt']:.1f}"), ("cw", f"{0.02 * np.exp(-1.645 * told['hazard']['typical doubt']):.1%}"), ("cw", f"{0.02 * np.exp(1.645 * told['hazard']['typical doubt']):.1%}"),
    ]  # fmt: skip
    visits = read("shop_segments").query("outcome == 'visit'").set_index("bought last year")["effect"]
    assert round(100 * visits["women's only"]) == round(100 * visits["both"]) == 7 and visits["men's only"] < 0.02, "the sentence about 7 extra visits"
    return out


def main() -> None:
    texts = {k: (HOME / f).read_text(encoding="utf-8") for k, f in (("r", "README.md"), ("c", "MODEL_CARD.md"), ("m", "reports/memo.md"))}
    if len(sys.argv) > 1:
        texts["w"] = json.dumps(next(p for p in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if p["slug"] == "airline-churn"), ensure_ascii=False)
    looked, wrong = 0, []
    for where, what in facts():
        for k in where:
            if k in texts:
                looked += 1
                if what not in texts[k]:
                    wrong.append(f"{ {'r': 'README', 'c': 'model card', 'm': 'memo', 'w': 'web page'}[k] }: {what}")
    print(f"{looked} numbers looked up, {len(wrong)} not found", *wrong, sep="\n   ")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
