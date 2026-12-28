"""Every formula against a second way of getting the same answer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retention_intelligence import ab_test, airline, calibration, exam, experiment, hazard, monitor, persuade, qini, settings, threshold, value
from retention_intelligence.machine import RecursiveFeatureMachine, cox, distances, outer, squares


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(5)


def test_slope_and_curvature_of_the_hazard(rng):
    eta, y, r = rng.normal(-4, 1, 200), rng.integers(0, 2, 200).astype(float), hazard.sampling(0.5, 0.02)
    e = 1e-5
    _, g, h = hazard.cox(eta, y, r)
    assert np.allclose(g, (hazard.cox(eta + e, y, r)[0] - hazard.cox(eta - e, y, r)[0]) / (2 * e), atol=1e-6)
    q = hazard.link(eta, r)[0]
    expected = q * hazard.cox(eta, np.ones(200), r)[1] ** 2 + (1 - q) * hazard.cox(eta, np.zeros(200), r)[1] ** 2
    assert np.allclose(h, expected, rtol=1e-6)  # Fisher information is the average square of the slope


def test_correction_for_the_sample_gives_back_the_world(rng):
    p = rng.beta(1, 40, 400_000)
    left = rng.random(len(p)) < p
    kept = left | (rng.random(len(p)) < left.mean() / (1 - left.mean()))  # as many leavers as stayers
    r = hazard.sampling(left[kept].mean(), left.mean())
    q = hazard.link(np.log(-np.log1p(-p[kept])), r)[0]
    assert abs(q.mean() - left[kept].mean()) < 0.005


def test_distances_and_slopes_of_the_machine(rng):
    x = rng.normal(size=(300, 5)).astype(np.float32)
    assert np.allclose(distances(x[:20], x[20:60]), np.abs(x[:20, None] - x[None, 20:60]).sum(-1), atol=1e-4)
    y = np.sin(2 * x[:, 0]) + x[:, 1]
    m = RecursiveFeatureMachine(centres=80, ridge=0.1, rounds=1).fit(x, squares(y))
    z, e = rng.normal(size=(30, 5)).astype(np.float32), 1e-2
    got = m.slopes(z)
    for j in range(5):
        a, b = z.copy(), z.copy()
        a[:, j] += e
        b[:, j] -= e
        assert np.median(np.abs(got[:, j] - (m.machine(a) - m.machine(b)) / (2 * e))) < 0.02


def test_machine_finds_the_questions_that_matter(rng):
    x = rng.normal(size=(3000, 12)).astype(np.float32)
    eta = -4 + 1.2 * np.abs(x[:, 2]) * np.sign(x[:, 7])
    r = hazard.sampling(0.5, 0.02)
    y = (rng.random(3000) < hazard.link(eta, r)[0]).astype(float)
    m = RecursiveFeatureMachine(centres=400, ridge=0.5, rounds=2).fit(x, cox(y, r))
    assert set(np.argsort(-m.weights)[:2]) == {2, 7}
    without = RecursiveFeatureMachine(centres=400, ridge=0.5, rounds=0).fit(x, cox(y, r))
    new = rng.normal(size=(3000, 12)).astype(np.float32)
    true = -4 + 1.2 * np.abs(new[:, 2]) * np.sign(new[:, 7])
    assert np.corrcoef(m.predict(new), true)[0, 1] > np.corrcoef(without.predict(new), true)[0, 1] + 0.02


def test_ranges_of_the_posterior_hold_the_truth(rng):
    held = []
    for i in range(6):
        x = np.random.default_rng(i).normal(size=(1500, 3)).astype(np.float32)
        truth = 0.8 * np.sin(x[:, 0]) + 0.5 * x[:, 1]
        y = truth + np.random.default_rng(100 + i).normal(size=1500)
        m = RecursiveFeatureMachine(centres=200, ridge=1.0, rounds=0).fit(x, squares(y))
        held.append((np.abs(m.predict(x) - truth) < 1.645 * m.doubt(x)).mean())
        if i == 0:
            many = m.opinions(x[:200], count=3000)
            assert np.allclose(many.std(1), m.doubt(x[:200]), rtol=0.12)
            assert np.allclose(many.mean(1), m.predict(x[:200]), atol=0.05)
    assert np.mean(held) > 0.8


def test_qini_of_a_perfect_and_of_a_blind_ranking(rng):
    n = 40_000
    tau, t = rng.random(n) * 0.2, (rng.random(n) < 0.3).astype(float)
    y = (rng.random(n) < 0.1 + tau * t).astype(float)
    s = qini.scores(y, t)
    assert abs(s.mean() - (y[t == 1].mean() - y[t == 0].mean())) < 1e-9
    expected = 100 * 0.2 / 12  # by hand: the integral of (q - q^2/2) - q/2 is 1/12
    assert abs(qini.area(tau, s) - expected) < 0.35
    assert abs(qini.area(rng.random(n), s)) < 0.35
    d = qini.draws({"perfect": tau}, s, 40)["perfect"]
    assert abs(d.mean() - qini.area(tau, s)) < 0.15


def test_qini_draws_agree_with_the_area(rng):
    s, tau = rng.normal(0.05, 1, 5000), rng.random(5000)
    share, total = qini.curve(tau, s)
    line = total - total[-1] * share
    assert abs(100 * np.trapezoid(line, share) - qini.area(tau, s)) < 0.05


def test_cox_partial_likelihood_finds_the_ratio(rng):
    x = pd.DataFrame({"a": rng.normal(size=4000), "b": rng.normal(size=4000)})
    time = rng.exponential(1 / (0.02 * np.exp(0.7 * x["a"])))
    life = np.minimum(np.ceil(time), 60).astype(int)
    ratios, p = airline.cox(x, life, (time <= 60).astype(int))
    assert abs(np.log(ratios.loc[0, "hazard ratio"]) - 0.7) < 0.07 and p < 1e-10
    assert ratios.loc[1, "low"] < 1 < ratios.loc[1, "high"]


def test_kaplan_meier_by_hand():
    t = airline.kaplan_meier(np.array([1, 2, 2, 3, 4]), np.array([1, 1, 0, 0, 1]))
    assert np.allclose(t["stays"], [1, 0.8, 0.6, 0.6, 0.0])


def test_empirical_bayes_finds_the_prior_and_helps(rng):
    p = rng.beta(6, 3, 5000)
    k, n = rng.binomial(12, p), np.full(5000, 12)
    a, b = airline.prior(k, n)
    assert abs(a / (a + b) - 2 / 3) < 0.01 and abs(a + b - 9) < 1.2
    assert (((a + k) / (a + b + n) - p) ** 2).mean() < 0.7 * ((k / n - p) ** 2).mean()


def test_grid_pulls_noise_together_and_leaves_true_differences(rng):
    n = 24_000
    risk, tau, t = rng.random(n), rng.random(n), (rng.random(n) < 0.5).astype(float)
    flat = (rng.random(n) < 0.1 + 0.05 * t).astype(float)
    steep = (rng.random(n) < 0.1 + 0.2 * tau * t).astype(float)
    even, a = persuade.grid(risk, tau, flat, t)
    uneven, b = persuade.grid(risk, tau, steep, t)
    assert a["kept"] < 0.5 < b["kept"]
    assert even["shrunk"].std() < even["measured"].std()
    assert np.corrcoef(uneven["promised effect"], uneven["shrunk"])[0, 1] > 0.8


def test_border_is_where_a_contact_earns_nothing():
    bills = np.array([30.0, 60.0, 150.0])
    p = threshold.border(bills)
    assert np.allclose(threshold.worth(p, bills), 0, atol=1e-6)
    assert np.all(np.diff(p) < 0)  # the higher the bill, the earlier a contact pays
    assert np.isnan(threshold.border(np.array([0.0])))[0]


def test_auc_with_ties_and_weights(rng):
    from sklearn.metrics import roc_auc_score

    p, y, w = np.round(rng.random(3000), 2), rng.integers(0, 2, 3000), rng.random(3000)
    assert abs(exam.auc(p, y, w) - roc_auc_score(y, p, sample_weight=w)) < 1e-9


def test_year_of_a_portfolio_against_the_formula():
    n, h = 20_000, 0.02
    loss, went = value.years(np.array([[h]]), np.zeros(n, np.int32), np.array([10.0]), 0.0, 400)
    assert abs(went.mean() / n - (1 - np.exp(-12 * h))) < 0.001
    month = np.exp(-h * np.arange(12)) - np.exp(-h * np.arange(1, 13))
    assert abs(loss.mean() / (n * 10 * (month * value.left_over()).sum()) - 1) < 0.01
    assert abs(value.left_over()[0] - threshold.annuity()) < 1e-9
    again, _ = value.years(np.array([[h]]), np.zeros(n, np.int32), np.array([10.0]), 0.0, 400)
    assert np.array_equal(loss, again)  # the same seed gives the same years, on any number of threads
    wild, _ = value.years(np.array([[h]]), np.zeros(n, np.int32), np.array([10.0]), 0.3, 400)
    told = value.at_risk(wild)
    assert wild.std() > 5 * loss.std() and told["CVaR"] >= told["VaR"] >= told["average"]


def test_psi_of_an_experiment():
    psi = experiment.posterior(100, 10_000, 125, 10_000)
    assert abs(np.median(psi) - 0.8) < 0.02
    told = experiment.pilot(psi, 1000, 150, 0.05, [100, 100_000])
    assert told["worth a month"].iloc[1] >= told["worth a month"].iloc[0] - 5


def test_size_of_the_ab_test():
    n = ab_test.people(0.05, 0.04)
    assert abs(ab_test.power(n, 0.05, 0.04) - 0.8) < 0.005
    assert n == 6743  # the value in every table of sample sizes


def test_alarms(rng):
    a = rng.normal(size=20_000)
    assert monitor.psi(a, rng.normal(size=20_000)) < 0.01 < 0.25 < monitor.psi(a, rng.normal(1, 1, 20_000))
    assert not monitor.leavers(2000, 2050)["alarm"] and monitor.leavers(2000, 2200)["alarm"]
    assert monitor.how_soon(100_000, 0.02, 1.0) < 0.02 < 0.9 < monitor.how_soon(100_000, 0.02, 1.15)


def test_calibration_repairs_a_bold_model(rng):
    z = rng.normal(0, 1, 40_000)
    y = (rng.random(40_000) < 1 / (1 + np.exp(-z))).astype(int)
    bold = 1 / (1 + np.exp(-2 * z))
    line = calibration.Platt().fit(bold[:20_000], y[:20_000])
    assert abs(line.slope - 0.5) < 0.04
    assert calibration.ece(line(bold[20_000:]), y[20_000:]) < 0.25 * calibration.ece(bold[20_000:], y[20_000:])


def test_outer_product_is_symmetric(rng):
    m = outer(rng.normal(size=(100, 4)))
    assert np.allclose(m, m.T) and np.linalg.eigvalsh(m).min() >= -1e-9
    assert settings.CHURN == 0.02
