import numpy as np
import pytest

from illiquid_valuation.data import ShockConfig, UniverseConfig, make_universe
from illiquid_valuation.evaluate import run_trial, summarize, run_experiment
from illiquid_valuation.intervals import ConformalValuer
from illiquid_valuation.model import CompsSpreadModel
from illiquid_valuation.online import online_intervals
from illiquid_valuation.split import time_split


def setup(seed=3, shock=None):
    d = make_universe(UniverseConfig(n_bonds=300, n_days=500, seed=seed, shock=shock))
    tr, ca, te = time_split(d)
    m = CompsSpreadModel().fit(tr)
    v = ConformalValuer(m, alpha=0.10, method="normalized_mondrian").fit_scale(tr)
    return v, ca, te


def coverage(te, lo, hi):
    y = te["yield_obs"].to_numpy()
    return float(np.mean((y >= lo) & (y <= hi)))


def test_intervals_are_causal_future_labels_cannot_change_past_intervals():
    v, ca, te = setup()
    lo1, hi1 = online_intervals(v, ca, te)
    cut_day = te["day"].quantile(0.6)
    te2 = te.copy()
    future = te2["day"] >= cut_day
    te2.loc[future, "yield_obs"] += 0.05  # corrupt every future label by 500 bps
    lo2, hi2 = online_intervals(v, ca, te2)
    past = (te["day"] < cut_day).to_numpy()  # day-t intervals use only days < t
    assert past.any() and (~past).any()
    assert np.array_equal(lo1[past], lo2[past]) and np.array_equal(hi1[past], hi2[past])
    assert not np.array_equal(hi1[~past], hi2[~past])  # and later ones DO react


def test_aci_improves_coverage_under_drift():
    gaps = []
    for s in range(6):
        v, ca, te = setup(seed=s)
        static = ConformalValuer(v.model, alpha=0.10, method="normalized_mondrian").fit_scale(
            time_split(make_universe(UniverseConfig(n_bonds=300, n_days=500, seed=s)))[0]
        ).calibrate(ca)
        c_static = coverage(te, *static.predict_yield_interval(te))
        c_aci = coverage(te, *online_intervals(v, ca, te, gamma=0.05, window=400))
        gaps.append((abs(c_aci - 0.9), abs(c_static - 0.9)))
    gaps = np.array(gaps)
    assert gaps[:, 0].mean() < gaps[:, 1].mean()  # closer to nominal on average
    assert gaps[:, 0].mean() < 0.03


def test_aci_widens_when_model_is_suddenly_wrong():
    v, ca, te = setup()
    lo0, hi0, a0 = online_intervals(v, ca, te, return_alpha_path=True)
    te_bad = te.copy()
    te_bad["yield_obs"] += 0.02  # persistent +200 bps surprise
    lo1, hi1, a1 = online_intervals(v, ca, te_bad, return_alpha_path=True)
    assert a1[-1] < a0[-1]  # working alpha driven down
    assert np.all(np.isfinite(lo1)) and np.all(np.isfinite(hi1)) and np.all(lo1 < hi1)
    assert np.mean(hi1 - lo1) > 1.5 * np.mean(hi0 - lo0)


def test_gamma_zero_never_changes_alpha():
    v, ca, te = setup()
    _, _, path = online_intervals(v, ca, te, gamma=0.0, return_alpha_path=True)
    assert np.allclose(path, v.alpha)


def test_aci_keeps_coverage_through_a_shock_where_static_collapses():
    sh = ShockConfig(day=400)
    res = run_experiment(range(4), alpha=0.10, shock=sh)
    s = summarize(res)
    assert s.loc["split", "coverage"] < 0.80  # static intervals fail under shock
    assert s.loc["online_aci", "coverage"] > 0.85  # adaptive recovers
    assert s.loc["online_aci", "width_bps"] > s.loc["split", "width_bps"]  # by paying in width


@pytest.mark.parametrize("kw", [dict(gamma=-0.1), dict(window=5)])
def test_rejects_bad_hyperparameters(kw):
    v, ca, te = setup()
    with pytest.raises(ValueError):
        online_intervals(v, ca, te, **kw)


def test_rejects_unordered_test_set():
    v, ca, te = setup()
    with pytest.raises(ValueError):
        online_intervals(v, ca, te.iloc[::-1])


def test_evaluation_is_deterministic():
    a = run_trial(5)
    b = run_trial(5)
    assert a == b
