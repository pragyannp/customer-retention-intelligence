"""python scripts/slides_for_website.py <folder engine/figures> : draws the moving pictures of the project's page from reports/, so that no number is typed by hand."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parent.parent / "reports"
OUT = Path(sys.argv[1])
B, R, G, K, PALE, SOFT = "#6474e5", "#e06a50", "#2b9b88", "#24244a", "#c9cbe0", "#56567a"
END, MID, BOLD = 'text-anchor="end"', 'text-anchor="middle"', 'class="strong"'
SHORT = [  # the evals, in the order of evals.py
    "asks nothing forbidden", "ranks well enough", "beats the plain Cox model", "finds the leavers first", "ranks well in every group", "keeps its promises", "keeps them in every group",
    "sees the same kind of people", "earns more than doing nothing", "beats the best single cut", "effect beats risk", "Qini above drawing lots", "the tail is at least the VaR",
]  # fmt: skip
told = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / f"{name}.csv")


def percent(v: float, digits: int = 0) -> str:
    return f"{100 * v:.{digits}f}%"


def signed(v: float) -> str:
    return "0.0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "−")


def t(x, y, s, more="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" {more}>{s}</text>'


def fill(color: str) -> str:
    return f'fill="{color}"'


def bar(x, y, w, h, color, i, cls="rise-up", more="") -> str:
    return f'<rect class="{cls}" style="--i:{i:g}" x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.5):.1f}" height="{max(h, 0.5):.1f}" fill="{color}" {more}/>'


def dot(x, y, r, color, i, cls="light", more="") -> str:
    return f'<circle class="{cls}" style="--i:{i:g}" cx="{x:.1f}" cy="{y:.1f}" r="{r:g}" fill="{color}" {more}/>'


def line(x0, y0, x1, y1, color=K, w=1.6, i=None, more="") -> str:
    move = f' class="light" style="--i:{i:g}"' if i is not None else ""
    return f'<path{move} d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}" stroke="{color}" stroke-width="{w}" fill="none" {more}/>'


def drawn(points, color, w, start=0.0, seconds=2.4, pieces=26) -> str:
    """A curve that appears from left to right, piece by piece."""
    cut = np.linspace(0, len(points) - 1, pieces + 1).astype(int)
    parts = [points[a : b + 1] for a, b in itertools.pairwise(cut) if b > a]
    d = lambda p: "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in p)
    return "".join(
        f'<path class="light" style="--i:{start + 2 * seconds * k / len(parts):.2f}" d="{d(p)}" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
        for k, p in enumerate(parts)
    )


def area(points, color, i, opacity=0.2) -> str:
    return f'<path class="light" style="--i:{i:g}" d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + f'Z" fill="{color}" fill-opacity="{opacity}"/>'


def late(i, body) -> str:
    return f'<g class="light" style="--i:{i:g}">{body}</g>'


def save(name: str, title: str, label: str, body: str, height: int = 400) -> None:
    (OUT / f"slide-{name}.html").write_text(f'<h3>{title}</h3>\n<svg viewBox="0 0 560 {height}" role="img" aria-label="{label}">{body}</svg>\n', encoding="utf-8", newline="\n")


def lookalikes() -> None:
    """The city-block neighbourhood of one customer before and after the machine has looked at its own slopes. The dots are only a drawing, the weights are real."""
    w = read("importance").set_index("question")["weight"]
    across, up = w["minutes_now"], w["cars"]
    rng, s = np.random.default_rng(11), ""
    people = rng.uniform(-1, 1, (90, 2))
    for k, (x0, title, a, b) in enumerate([(20, "At first", 1.0, 1.0), (300, "After a look at its own slopes", across, max(up, 0.12))]):
        size, cx, cy = 240, x0 + 120, 150
        reach = 0.62 if k == 0 else 0.42
        px = min(reach / a, 1.0)
        X, Y = (lambda v, cx=cx: cx + 105 * v), (lambda v, cy=cy: cy - 105 * v)
        s += t(cx, 22, title, f"{MID} {BOLD}") + f'<rect x="{x0}" y="{cy - 112}" width="{size}" height="224" fill="#24244a0a"/>'
        corner = [(px, 0), (0, reach / b), (-px, 0), (0, -reach / b)]
        clip = f'<clipPath id="look{k}"><rect x="{x0}" y="{cy - 112}" width="{size}" height="224"/></clipPath>'
        shape = "L".join(f"{X(u):.1f} {Y(v):.1f}" for u, v in corner)
        s += clip + late(0.4 + 2.6 * k, f'<path clip-path="url(#look{k})" d="M{shape}Z" fill="{B}" fill-opacity=".2" stroke="{B}" stroke-width="2"/>')
        near = np.abs(people[:, 0]) * a + np.abs(people[:, 1]) * b <= reach
        s += "".join(dot(X(u), Y(v), 5, B if n else PALE, 0.2 + 2.6 * k + (1.2 if n else 0)) for (u, v), n in zip(people, near, strict=True))
        s += dot(cx, cy, 9, R, 0, more='stroke="#fff" stroke-width="3"')
        s += t(cx, cy + 130, "minutes now", MID) + f'<text transform="translate({x0 - 6} {cy}) rotate(-90)" {MID}>cars</text>'
    names = {"minutes_now": "Minutes now, against before", "price_per_minute": "Price of a minute", "handset_age": "Age of the handset", "cars": "Cars in the household"}
    for j, (q, name) in enumerate(names.items()):
        y = 304 + 24 * j
        s += t(212, y + 13, name, END) + bar(222, y, 280 * w[q], 16, B, 14 + 1.5 * j, "stretch") + late(9 + 0.8 * j, t(230 + 280 * w[q], y + 13, f"{w[q]:.2f}", BOLD))
    save(
        "lookalikes",
        "Who counts as alike",
        f"The neighbourhood of one customer is a square on its corner at first. After the machine has looked at its own slopes, it is narrow along the minutes, with weight {across:.2f}, and long along the cars, with weight {up:.2f}.",
        s,
    )


def goodbyes() -> None:
    c, s = read("hazard_clocks"), ""
    top = 100 * c["high"].max() * 1.04
    for k, (name, title, color) in enumerate([("contract", "Months since the contract began", B), ("handset", "Months since the handset was new", R)]):
        g, y0 = c[c["clock"] == name], 172 + 198 * k
        last = g["month"].max() + 1
        ends = [*g["month"].iloc[1:], last]
        X, Y = (lambda m, last=last: 46 + 500 * m / last), (lambda v, y0=y0: y0 - 138 * 100 * v / top)
        s += t(46, y0 - 150, title, BOLD) + "".join(
            line(46, Y(v / 100), 546, Y(v / 100), "#24244a22" if v else K, 1 if v else 1.6) + t(38, Y(v / 100) + 5, f"{v}%", END) for v in range(0, int(top) + 1, 1)
        )
        s += "".join(t(X(m), y0 + 19, m, MID) for m in range(0, int(last), 6))
        up = [(X(e), Y(v)) for m, n, v in zip(g["month"], ends, g["high"], strict=True) for e in (m, n)]
        low = [(X(e), Y(v)) for m, n, v in zip(g["month"], ends, g["low"], strict=True) for e in (m, n)]
        s += area(up + low[::-1], color, 5.4 + 1.2 * k) + drawn([(X(e), Y(v)) for m, n, v in zip(g["month"], ends, g["hazard"], strict=True) for e in (m, n)], color, 3.6, 0.2 + 1.2 * k)
    g = c[c["clock"] == "contract"].set_index("month")["hazard"]
    save(
        "goodbyes",
        "The hazard of leaving, month by month",
        f"Two clocks. In the ninth month of the contract {percent(g[9], 1)} leave, in the eleventh {percent(g[11], 1)}. The hazard also climbs while the handset gets old. Pale bands hold nine of ten opinions of the posterior.",
        s,
    )


def quietones() -> None:
    d, q = read("hazard_distribution"), told["hazard"]["quantiles"]
    v, h = d["log hazard"].to_numpy(), d["density"].to_numpy()
    keep = (v > np.log(0.0018)) & (v < np.log(0.2))
    v, h = v[keep], h[keep] / h.max()
    X, Y = (lambda x: 24 + 512 * (x - v[0]) / (v[-1] - v[0])), (lambda y: 330 - 250 * y)
    w = 512 / (len(v) - 1)
    s = "".join(bar(X(a) - w / 2, Y(b), w - 1, 330 - Y(b), R if a > np.log(q["90%"]) else B, 0.22 * k, more='fill-opacity=".85"') for k, (a, b) in enumerate(zip(v, h, strict=True)))
    s += (
        line(16, 330, 544, 330)
        + "".join(t(X(np.log(p)), 352, percent(p, 1 if p < 0.01 else 0), MID) for p in (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16))
        + t(280, 382, "chance of leaving in the coming month", MID)
    )
    for p, titles, i, y in ((q["50%"], [f"half are below {percent(q['50%'], 1)}"], 6, 48), (q["90%"], ["one in ten", f"is above {percent(q['90%'], 1)}"], 7, 92)):
        x = X(np.log(p))
        words = "".join(t(x + (8 if p > 0.03 else -8), y + 12 + 20 * j, title, BOLD + ("" if p > 0.03 else " " + END)) for j, title in enumerate(titles))
        s += line(x, y + 8, x, 330, K, 1.8, i, 'stroke-dasharray="5 6"') + late(i, words)
    save(
        "quietones",
        "The hazard of all customers",
        f"The distribution of the monthly hazard over all customers. Half are below {percent(q['50%'], 1)}, one in ten is above {percent(q['90%'], 1)}, and one in a hundred above {percent(q['99%'], 0)}.",
        s,
    )


def apart() -> None:
    d, angle = read("directions_womens").set_index("question"), told["shop_womens"]["angle"]
    a = np.radians(angle)
    ox, oy, r = 60, 158, 128
    s = f'<path class="light" style="--i:2.4" d="M{ox + 46} {oy}A46 46 0 0 0 {ox + 46 * np.cos(a):.1f} {oy - 46 * np.sin(a):.1f}" stroke="{K}" stroke-width="1.8" fill="none"/>' + late(
        2.6, t(ox + 58, oy - 26, f"{angle:.0f}°", 'class="big"')
    )
    for x, y, color, i, name, more, dx, dy in ((r, 0, R, 0.2, "who stays away", "", 12, 5), (r * np.cos(a), -r * np.sin(a), B, 1.2, "who comes because of the e-mail", "", 12, 2)):
        turn = np.arctan2(y, x)
        head = [(ox + x, oy + y), *((ox + x - 15 * np.cos(turn + e), oy + y - 15 * np.sin(turn + e)) for e in (0.42, -0.42))]
        s += late(
            i,
            line(ox, oy, ox + x * 0.95, oy + y * 0.95, color, 5)
            + f'<path d="M{"L".join(f"{u:.1f} {v:.1f}" for u, v in head)}Z" fill="{color}"/>'
            + t(ox + x + dx, oy + y + dy, name, f"{BOLD} {more}"),
        )
    s += t(330, 208, "stays away", f"{MID} {BOLD} {fill('#a8432e')}") + t(474, 208, "listens", f"{MID} {BOLD} {fill('#414ebb')}")
    names = ["Bought women's clothes", "Bought men's clothes", "Money spent last year (log)", "Months since the last purchase", "New customer"]
    for j, name in enumerate(names):
        y, u, v = 222 + 34 * j, d.loc[name, "of the risk"] / d["of the risk"].max(), d.loc[name, "of the effect"] / d["of the effect"].max()
        s += t(254, y + 17, name.replace("'", "’").replace(" (log)", ""), END) + bar(266, y, 130 * u, 23, R, 9 + 0.8 * j, "stretch") + bar(410, y, 130 * v, 23, B, 14 + 0.8 * j, "stretch")
    save(
        "apart",
        "Two questions, two directions",
        f"The direction in which the risk grows and the direction in which the effect of the e-mail grows stand at an angle of {angle:.0f} degrees. The risk depends on many answers, the effect almost only on whether somebody bought women’s clothes.",
        s,
    )


def listeners() -> None:
    c, q = read("qini_curve_shop_womens"), read("qini_shop_womens").set_index("model")
    m, r = "Causal feature machine", "Risk alone"
    grid = np.linspace(0, 1, 61)
    a, b = (1000 * np.interp(grid, *c.loc[c["model"] == k, ["share", "gained"]].to_numpy().T) for k in (m, r))
    top, keep = max(a.max(), b.max()) * 1.06, q.loc[m, "offers that keep 85%"]
    X, Y = (lambda v: 50 + 492 * v), (lambda v: 340 - 316 * v / top)
    s = "".join(line(50, Y(v), 542, Y(v), "#24244a22" if v else K, 1 if v else 1.6) + t(42, Y(v) + 5, v, END) for v in range(0, int(top) + 1, 10)) + "".join(
        t(X(v), 361, percent(v), MID) for v in (0.25, 0.5, 0.75, 1)
    )
    s += (
        line(X(0), Y(0), X(1), Y(a[-1]), K, 1.8, None, 'stroke-dasharray="6 7"') + drawn(list(zip(X(grid), Y(b), strict=True)), R, 3.4, 0.2) + drawn(list(zip(X(grid), Y(a), strict=True)), B, 4.6, 1.2)
    )
    y = np.interp(keep, grid, a)
    s += late(
        6.6,
        line(X(keep), Y(0), X(keep), Y(y), G, 2.6)
        + f'<circle cx="{X(keep):.1f}" cy="{Y(y):.1f}" r="8" fill="{G}" stroke="#fff" stroke-width="3"/>'
        + t(X(keep) + 12, 286, f"{percent(keep)} of the e-mails", BOLD)
        + t(X(keep) + 12, 306, "keep 85% of the visits"),
    )
    s += (
        t(62, 30, "those who listen, first", f"{BOLD} {fill('#414ebb')}")
        + t(62, 50, "the riskiest, first", f"{BOLD} {fill('#a8432e')}")
        + t(62, 70, "draw lots", BOLD)
        + t(296, 387, "share of the customers who get the e-mail", MID)
    )
    save(
        "listeners",
        "Extra visits for every 1,000 customers",
        f"Qini curves. If those who listen are asked first, {percent(keep)} of the e-mails keep 85 percent of the extra visits. Asking the riskiest first is no better than drawing lots.",
        s,
    )


def luckycell() -> None:
    s, kept = "", {}
    for k, (name, title, sign) in enumerate([("shop_womens", "The e-mail: extra visits of 100", 1), ("campaign", "The calls: customers kept of 100", -1)]):
        g, x0, y0 = read(f"grid_{name}"), 74 + 0 * k, 34 + 190 * k
        kept[name] = told[name]["grid"]["kept"]
        s += t(x0, y0 - 12, title, BOLD) + t(546, y0 - 12, f"keeps {percent(kept[name])}", END)
        for _, c in g.iterrows():
            i, j = int(c["risk"]) - 1, int(c["promised effect"]) - 1
            v, raw = 100 * sign * c["shrunk"], 100 * sign * c["measured"]
            x, y, deep = x0 + 119 * j, y0 + 46 * i, min(abs(v) / 9, 1)
            s += f'<rect x="{x}" y="{y}" width="115" height="42" fill="{B if v > 0 else R}" fill-opacity="{0.07 + 0.8 * deep:.2f}"/>'
            ink = fill("#fff") if deep > 0.55 else ""
            s += late(0.4 * j + 0.8 * i, t(x + 107, y + 27, signed(raw), f'{END} font-size="12" {ink or fill(SOFT)}')) + late(4 + 0.3 * j + 0.5 * i, t(x + 12, y + 28, signed(v), f'class="big" {ink}'))
        s += "".join(t(x0 - 8, y0 + 27 + 46 * i, n, END) for i, n in enumerate(("low", "middle", "high")))
    s += t(74, 392, "promised effect, from small to large") + t(546, 392, "small print: as measured", END)
    save(
        "luckycell",
        "Three levels of risk, four of promised effect",
        f"Two retention grids. For the e-mail empirical Bayes keeps {percent(kept['shop_womens'])} of the differences between the cells. For the calls it keeps {percent(kept['campaign'])}, and hardly any effect remains in any cell.",
        s,
    )


def phonecall() -> None:
    d, psi, border = read("psi_posterior"), told["psi"], told["plan"]["psi where it breaks even"]
    d = d[(d["psi"] > 0.6) & (d["psi"] < 1.36)]
    h = d["density"] / d["density"].max()
    X, Y = (lambda v: 24 + 512 * (v - 0.6) / 0.76), (lambda v: 316 - 232 * v)
    w = 512 / len(d)
    s = "".join(bar(X(p) - w / 2, Y(v), w - 1, 316 - Y(v), G if p < border else R if p > 1 else PALE, 0.25 * k) for k, (p, v) in enumerate(zip(d["psi"], h, strict=True)))
    s += line(16, 316, 544, 316) + "".join(t(X(p), 337, f"{p:.1f}", MID) for p in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3))
    earns = told["plan"]["chance that it earns"]
    s += late(
        6,
        line(X(border), 40, X(border), 316, K, 1.8, None, 'stroke-dasharray="5 6"')
        + t(X(border) - 10, 36, f"{percent(earns)}", f'class="big" {END}')
        + t(X(border) - 10, 56, "a call earns its $5", END),
    )
    s += late(7, line(X(1), 66, X(1), 316, K, 1.8, None, 'stroke-dasharray="5 6"') + t(X(1) + 10, 62, percent(1 - psi["helps at all"]), 'class="big"') + t(X(1) + 10, 82, "it does harm"))
    s += t(280, 364, "hazard of those who were called, against the others", MID) + t(280, 386, "1 means that the call changed nothing", MID)
    save(
        "phonecall",
        "What a retention call really does",
        f"The posterior of the hazard ratio of {psi['called']:,} retention calls. Its middle is {psi['median']:.2f}. The chance that a call earns its five dollars is {percent(earns)}, and with {percent(1 - psi['helps at all'])} it does harm.",
        s,
    )


def badyear() -> None:
    d, v = read("loss_distribution"), read("value_at_risk").set_index("case")
    lo, hi = 1.4e6, 6.0e6
    X, s = (lambda x: 24 + 512 * (x - lo) / (hi - lo)), line(16, 326, 544, 326)
    names = [("and the weather", R, "with weather", 0.55), ("and doubt about the model", B, "with doubt about the model", 1.0), ("Luck alone", G, "luck alone", 1.0)]
    for k, (case, color, _, high) in enumerate(names):
        g = d[(d["case"] == case) & d["loss"].between(lo, hi)]
        p = list(zip(X(g["loss"].to_numpy()), 326 - 200 * high * (g["density"] / g["density"].max()).to_numpy(), strict=True))
        i = [5, 2.6, 0.4][k]
        s += area([(p[0][0], 326), *p, (p[-1][0], 326)], color, i, 0.3) + drawn(p, color, 3.2, i, 1.0, 14)
    risk = v["VaR"]
    for case, color, y, i in (("Luck alone", G, 92, 1.6), ("and the weather", R, 150, 7)):
        x = X(risk[case])
        s += late(
            i,
            line(x, y - 14, x, 326, color, 2.6)
            + t(x + 9, y, f"${risk[case] / 1e6:.1f} million", BOLD)
            + t(x + 9, y + 19, "if only luck counted" if case == "Luck alone" else "one year in twenty is worse"),
        )
    s += "".join(t(X(m * 1e6), 347, f"${m}m", MID) for m in (2, 3, 4, 5)) + t(280, 376, "margin that leaves in a year, with 100,000 customers", MID)
    s += "".join(f'<rect x="{x}" y="18" width="13" height="13" fill="{c}"/>' + t(x + 19, 30, n) for (_, c, n, _), x in zip(names[::-1], (24, 140, 370), strict=True))
    save(
        "badyear",
        "10,000 possible years",
        f"Three distributions of the margin lost in a year. The value at risk is {risk['Luck alone'] / 1e6:.1f} million dollars if only luck counts and {risk['and the weather'] / 1e6:.1f} million with a weather that hits all customers at once.",
        s,
    )


def trusted() -> None:
    e, p = read("evals"), told["plan"]
    s, half = "", (len(e) + 1) // 2
    for k, (_, r) in enumerate(e.iterrows()):
        x, y = (24 if k < half else 288), 34 + 29 * (k % half)
        s += late(
            0.35 * k,
            (
                f'<path d="M{x} {y - 5}l5 6 10 -12" stroke="{G}" stroke-width="3.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
                if r["passed"]
                else f'<path d="M{x + 2} {y - 10}l11 11M{x + 13} {y - 10}l-11 11" stroke="{R}" stroke-width="3.4" stroke-linecap="round"/>'
            )
            + t(x + 24, y, SHORT[k]),
        )
    y = 34 + 29 * half + 14
    s += line(24, y - 14, 536, y - 14, "#24244a44", 1.2) + t(24, y + 12, "The A/B test, which nobody has run yet", BOLD)
    for k, (name, share, color) in enumerate([("no call", p["leave without offer"], PALE), ("a good call", p["leave with offer"], B)]):
        yy = y + 30 + 38 * k
        s += (
            t(110, yy + 19, name, END)
            + bar(122, yy, 300 * share / p["leave without offer"], 28, color, 16 + 3 * k, "stretch")
            + late(11 + 2 * k, t(132 + 300 * share / p["leave without offer"], yy + 20, f"{percent(share, 1)} leave", BOLD))
        )
    s += late(14, t(24, y + 126, f"{p['people in each group']:,} people in each group, drawn by lot, if a call is as good as hoped"))
    save(
        "trusted",
        f"{e['passed'].sum()} of {len(e)} evals passed",
        f"{e['passed'].sum()} of {len(e)} evals passed. The planned A/B test needs {p['people in each group']:,} people in each group. {percent(p['leave without offer'], 1)} would leave without a call and {percent(p['leave with offer'], 1)} with one as good as hoped.",
        s,
    )


if __name__ == "__main__":
    for draw in (lookalikes, goodbyes, quietones, apart, listeners, luckycell, phonecall, badyear, trusted):
        try:
            draw()
        except FileNotFoundError as gap:
            print(f"{draw.__name__} waits for {Path(gap.filename).name}")
