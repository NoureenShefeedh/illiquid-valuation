import numpy as np
import pytest

from illiquid_valuation.abstain import AbstentionPolicy, risk_coverage
from illiquid_valuation.data import ShockConfig, UniverseConfig, make_universe
from illiquid_valuation.experiments import policy_summary
from illiquid_valuation.intervals import ConformalValuer
from illiquid_valuation.model import CompsSpreadModel
from illiquid_valuation.online import online_intervals
from illiquid_valuation.split import time_split


def test_policy_validation():
    with pytest.raises(ValueError):
        AbstentionPolicy(0.0)
    with pytest.raises(ValueError):
        AbstentionPolicy(-1.0)


def test_accept_mask_rules():
    p = AbstentionPolicy(max_price_width=3.0)
    lo = np.array([99.0, 90.0, 99.0, np.nan, -np.inf, 99.0])
    hi = np.array([100.0, 95.0, 102.0, 100.0, 100.0, np.inf])
    # narrow ok | too wide | exactly at limit ok | nan | infinite | infinite
    assert p.accept_mask(lo, hi).tolist() == [True, False, True, False, False, False]


@pytest.fixture(scope="module")
def world():
    d = make_universe(UniverseConfig(n_bonds=300, n_days=500, seed=6))
    tr, ca, te = time_split(d)
    m = CompsSpreadModel().fit(tr)
    v = ConformalValuer(m, 0.10, "normalized_mondrian").fit_scale(tr).calibrate(ca)
    return tr, ca, te, m, v


def test_quote_contract(world):
    _, _, te, _, v = world
    pol = AbstentionPolicy(3.0)
    q = pol.quote(te, v)
    assert set(q["verdict"]) <= {"PRICE", "ABSTAIN"}
    assert np.allclose(q["width"], q["price_hi"] - q["price_lo"])
    assert (q.loc[q["verdict"] == "PRICE", "width"] <= 3.0).all()
    assert (q.loc[q["verdict"] == "ABSTAIN", "width"] > 3.0).all()
    assert q["verdict"].eq("PRICE").any() and q["verdict"].eq("ABSTAIN").any()


def test_tighter_policy_abstains_more(world):
    _, _, te, _, v = world
    loose = AbstentionPolicy(6.0).quote(te, v)["verdict"].eq("PRICE").mean()
    tight = AbstentionPolicy(2.0).quote(te, v)["verdict"].eq("PRICE").mean()
    assert tight < loose


def curve(world, score=None):
    tr, ca, te, m, v = world
    lo, hi = online_intervals(v, ca, te)
    return risk_coverage(te["yield_obs"], m.predict_yield(te), lo, hi,
                         y_true=te["true_yield"], score=score)


def test_full_fraction_equals_overall_error(world):
    tr, ca, te, m, v = world
    c = curve(world)
    overall = np.sqrt(np.mean((te["yield_obs"] - m.predict_yield(te)) ** 2)) * 1e4
    assert c.loc[c["fraction_priced"] == 1.0, "rmse_obs_bps"].iloc[0] == pytest.approx(overall)


def test_abstaining_on_wide_intervals_reduces_error(world):
    c = curve(world).set_index("fraction_priced")
    assert c.loc[0.5, "rmse_obs_bps"] < 0.85 * c.loc[1.0, "rmse_obs_bps"]
    assert c.loc[0.5, "rmse_true_bps"] < 0.85 * c.loc[1.0, "rmse_true_bps"]
    assert c["width_bps"].is_monotonic_increasing


def test_random_ranking_control_gives_no_improvement(world):
    """If we abstain at random the error must NOT improve: the gain above comes
    from width carrying real information, not from the selection mechanics."""
    te = world[2]
    rng = np.random.default_rng(0)
    ratios = []
    for _ in range(40):  # one random half-sample of fat-tailed errors is noisy
        c = curve(world, score=rng.random(len(te))).set_index("fraction_priced")
        ratios.append(c.loc[0.5, "rmse_obs_bps"] / c.loc[1.0, "rmse_obs_bps"])
    informed = curve(world).set_index("fraction_priced")
    informed_ratio = informed.loc[0.5, "rmse_obs_bps"] / informed.loc[1.0, "rmse_obs_bps"]
    assert abs(np.mean(ratios) - 1.0) < 0.04
    assert informed_ratio < np.mean(ratios) - 0.25


def test_risk_coverage_input_validation():
    a = np.zeros(5)
    with pytest.raises(ValueError):
        risk_coverage(a, a, a - 1, a + 1, fractions=[0.0, 0.5])
    with pytest.raises(ValueError):
        risk_coverage(a, a, a - 1, a + 1, fractions=[1.5])
    with pytest.raises(ValueError):
        risk_coverage(a[:0], a[:0], a[:0], a[:0])


def test_policy_abstains_far_more_under_shock_and_priced_set_is_better():
    calm = policy_summary(range(3))
    shock = policy_summary(range(3), shock=ShockConfig(day=400))
    assert shock["fraction_priced"] < 0.7 * calm["fraction_priced"]
    for s in (calm, shock):
        assert s["rmse_true_priced_bps"] < 0.7 * s["rmse_true_abstained_bps"]
