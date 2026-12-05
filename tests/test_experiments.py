import numpy as np
import pytest

from illiquid_valuation.data import UniverseConfig, make_universe
from illiquid_valuation.experiments import abstention_curve, cold_start, misspecification
from illiquid_valuation.model import CompsSpreadModel
from illiquid_valuation.split import time_split

SEEDS = range(4)


@pytest.fixture(scope="module")
def mis():
    return misspecification(SEEDS)


def test_coverage_survives_a_badly_wrong_point_model(mis):
    """The headline robustness claim: validity does not depend on the model."""
    assert mis["exch_coverage"].between(0.87, 0.93).all()
    assert mis["drift_aci_coverage"].between(0.86, 0.93).all()


def test_worse_models_pay_in_width_and_error_not_in_coverage(mis):
    assert mis["exch_width_bps"].is_monotonic_increasing
    assert mis["rmse_true_bps"].is_monotonic_increasing
    assert mis["exch_width_bps"].iloc[-1] > 4 * mis["exch_width_bps"].iloc[0]


@pytest.fixture(scope="module")
def cold():
    return cold_start(SEEDS)


def test_coverage_holds_at_every_amount_of_history(cold):
    assert cold["aci_coverage"].between(0.86, 0.93).all()


def test_zero_history_reduces_to_peer_prediction_exactly(cold):
    row = cold.loc[0]
    assert row["rmse_shrunk_bps"] == pytest.approx(row["rmse_peer_only_bps"])
    assert row["rmse_raw_mean_bps"] == pytest.approx(row["rmse_peer_only_bps"])


def test_trusting_one_trade_is_harmful_and_shrinkage_prevents_it(cold):
    one = cold.loc[1]
    assert one["rmse_raw_mean_bps"] > 1.3 * one["rmse_peer_only_bps"]
    assert one["rmse_shrunk_bps"] < one["rmse_raw_mean_bps"]
    assert cold.loc[2, "rmse_shrunk_bps"] < cold.loc[2, "rmse_raw_mean_bps"]


def test_more_history_helps_and_uncertainty_shrinks_accordingly(cold):
    assert cold.loc["all", "rmse_shrunk_bps"] < cold.loc[0, "rmse_shrunk_bps"]
    assert cold.loc["all", "aci_width_bps"] < cold.loc[0, "aci_width_bps"]
    assert cold.loc["all", "rmse_shrunk_bps"] < cold.loc["all", "rmse_peer_only_bps"]


def test_abstention_curve_improves_with_selectivity():
    c = abstention_curve(range(3))
    assert c.loc[0.5, "rmse_true_bps"] < c.loc[1.0, "rmse_true_bps"]
    assert c["width_bps"].is_monotonic_increasing


# ---- extra model-spec tests (the model gained spec / bond_effects options) ----

@pytest.fixture(scope="module")
def parts():
    return time_split(make_universe(UniverseConfig(n_bonds=200, n_days=400, seed=1)))


def test_bad_spec_rejected():
    with pytest.raises(ValueError):
        CompsSpreadModel(spec="nonsense")


def test_constant_spec_predicts_one_spread_for_everything(parts):
    m = CompsSpreadModel("constant", bond_effects=False).fit(parts[0])
    s = m.predict_spread(parts[2])
    assert np.allclose(s, s[0])


def test_disabling_bond_effects_zeroes_them(parts):
    m = CompsSpreadModel("full", bond_effects=False).fit(parts[0])
    assert np.all(m.bond_effect(parts[2]) == 0.0)
    assert np.allclose(m.predict_spread(parts[2]), m.peer_spread(parts[2]))
