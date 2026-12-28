"""python scripts/stages_for_website.py <engine/minis.js> : puts the project's numbers into the line `const LEAVING = ...` of the website's small drawings."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def main() -> None:
    tenths, groups = pd.read_csv(REPORTS / "exam_deciles.csv"), pd.read_csv(REPORTS / "shop_segments.csv")
    exam, cut = pd.read_csv(REPORTS / "exam.csv").set_index("model"), pd.read_csv(REPORTS / "threshold_curve_as_hoped.csv").sort_values("contacted")
    visit = groups[groups["outcome"] == "visit"].set_index("bought last year")
    models = {"Cox with two clocks": "Cox alone", "Neural network": "neural network", "Random forest": "random forest", "Cox with the feature machine": "my machine", "Boosted Cox": "boosting"}
    share = np.r_[np.linspace(0, 0.03, 16), np.linspace(0.035, 0.1, 14)]
    earns = np.interp(share, np.r_[0, cut["contacted"]], np.r_[0, cut["earns"]])
    told = {
        "tenths": [round(float(v), 4) for v in tenths["left in the world"]],
        "bought": [
            [name, *(round(100 * float(visit.loc[k, "effect"] + z * visit.loc[k, "error"]), 2) for z in (0, -1.96, 1.96))]
            for k, name in (("women's only", "women’s clothes"), ("both", "both"), ("men's only", "men’s clothes"))
        ],
        "ladder": [[name, *(round(float(exam.loc[m, c]), 4) for c in ("auc", "auc low", "auc high"))] for m, name in models.items()],
        "cut": [[round(100 * float(s), 2), round(float(e))] for s, e in zip(share, earns, strict=True)],
    }
    path = Path(sys.argv[1])
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(r"^const LEAVING = .*;$", lambda _: f"const LEAVING = {json.dumps(told, ensure_ascii=False)};", text, flags=re.M)
    assert n == 1, "the line `const LEAVING = ...` isn't there"
    path.write_text(new, encoding="utf-8", newline="")
    print(json.dumps(told, ensure_ascii=False))


if __name__ == "__main__":
    main()
