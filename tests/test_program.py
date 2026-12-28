"""The whole program on the invented world, and whether it finds what was planted there."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retention_intelligence import data, evals, features, hazard, pipeline, settings


def report(name: str) -> pd.DataFrame:
    return pd.read_csv(settings.REPORTS / f"{name}.csv")


def test_cleaning(files):
    d = data.telephone()
    assert len(d) == len(files) and (d["handset_age"] >= 0).all()
    assert not {"ethnic", "marital"} & set(d.columns)
    parts = data.split(d["left_"].to_numpy())
    assert len(np.unique(np.concatenate(list(parts.values())))) == len(d)
    assert np.ptp([d["left_"].to_numpy()[r].mean() for r in parts.values()]) < 0.001


def test_nothing_leaks_from_the_exam(files):
    """The prepared exam must not depend on who else sits in it."""
    x = features.table(data.telephone())
    ready = features.prepare().fit(x.iloc[:3000], data.telephone()["left_"].to_numpy()[:3000])
    alone, together = ready.transform(x.iloc[3000:3001]), ready.transform(x.iloc[3000:4000])[:1]
    assert np.allclose(alone, together)
    before = x.iloc[:3000].copy()
    ready.transform(x.iloc[3000:])
    pd.testing.assert_frame_equal(before, x.iloc[:3000])


def test_model_finds_the_planted_hazard(world):
    p = pipeline.Parts()
    eta = pipeline.load("exam_hazard")["eta"]
    truth = world.set_index("id").loc[p.all["id"].iloc[p.rows["exam"]], "eta"].to_numpy()
    assert np.corrcoef(eta, truth)[0, 1] > 0.6
    clocks = report("hazard_clocks").query("clock == 'contract'").set_index("month")["hazard"]
    # about 75 customers of the learning part stand in each month, so single months are noisy, and the two planted ones are compared together
    around = clocks.drop([11, 12]).loc[7:20]
    assert clocks.loc[[11, 12]].mean() > 1.5 * around.mean() and clocks.idxmax() in (11, 12)


def test_uplift_finds_who_listens(world):
    q = report("qini_shop_womens").set_index("model")
    assert q.loc["Causal feature machine", "low"] > 0
    pulls = report("directions_womens").set_index("question")["of the effect"]
    assert pulls.idxmax() == "Bought women's clothes"


def test_tables_agree_with_each_other(world):
    g = report("grid_shop_womens")
    assert len(g) == 12 and g["people"].sum() == pipeline.noted("shop_womens")["customers"]
    v = report("value_at_risk")
    assert (v["CVaR"] >= v["VaR"]).all() and v["spread"].iloc[2] > v["spread"].iloc[1] >= 0.9 * v["spread"].iloc[0]
    r = report("thresholds")
    assert (r.loc[r["rule"] == "Contact nobody", "earns"] == 0).all()
    s = report("one_customer")
    assert abs(s["log hazard"].iloc[0] + s["change"].sum() - s["log hazard"].iloc[-1]) < 1e-4
    assert set(evals.before(settings.REPORTS).columns) >= {"eval", "value", "limit", "passed"}


def test_saved_model_gives_the_same_answers(world):
    p, m = pipeline.Parts(), pipeline.load()
    x = p.of("exam")[0]
    assert np.allclose(m[-1].eta(m[:-1].transform(x)), pipeline.load("exam_hazard")["eta"], atol=1e-4)
    q = m.predict_proba(x)[:, 1]
    assert np.allclose(q, hazard.link(pipeline.load("exam_hazard")["eta"], m[-1].log_r_)[1], atol=1e-6)


def test_web_service(world):
    testclient = pytest.importorskip("fastapi.testclient")
    from retention_intelligence.api import app

    ask = {"tenure": 11, "handset_age": 10.9, "bill": 120}
    with testclient.TestClient(app) as web:
        assert web.get("/health").json()["status"] == "ok"
        a = web.post("/ask", json=ask).json()
        assert a["nine times in ten between"][0] <= a["leaves next month"] <= a["nine times in ten between"][1]
        assert a["ask"] == (a["a contact earns, in dollars"] > 0)
        assert not web.post("/ask", json={**ask, "psi": 1.0}).json()["ask"]  # an offer that does nothing is never worth it
        assert web.post("/ask", json={**ask, "other": {"ethnic": "N"}}).status_code == 422
        assert web.post("/ask", json={**ask, "other": {"shoe_size": 40}}).status_code == 422
