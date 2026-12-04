import numpy as np
import pandas as pd
import pytest

from illiquid_valuation.data import UniverseConfig, make_universe
from illiquid_valuation.model import CompsSpreadModel
from illiquid_valuation.split import time_split


@pytest.fixture(scope="module")
def parts():
    df = make_universe(UniverseConfig(n_bonds=300, n_days=500, seed=4))
    return time_split(df)


@pytest.fixture(scope="module")
def model(parts):
    return CompsSpreadModel().fit(parts[0])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def test_predict_before_fit_raises(parts):
    with pytest.raises(RuntimeError):
        CompsSpreadModel().predict_yield(parts[2])


def test_too_little_data_rejected(parts):
    with pytest.raises(ValueError):
        CompsSpreadModel().fit(parts[0].head(10))


def test_fit_is_deterministic(parts):
    a = CompsSpreadModel().fit(parts[0]).predict_yield(parts[2])
    b = CompsSpreadModel().fit(parts[0]).predict_yield(parts[2])
    assert np.array_equal(a, b)


def test_variance_components_positive_and_sane(model):
    assert model.sigma_e2_ > 0 and model.sigma_b2_ > 0
    assert 0 < model.k_ < 1e6


def test_beats_global_mean_and_rating_only_baselines(parts, model):
    train, _, test = parts
    y_true = test["true_yield"].to_numpy()
    global_mean = (train["yield_obs"] - train["benchmark_yield"]).mean()
    base_global = test["benchmark_yield"].to_numpy() + global_mean
    rating_mean = (train.assign(s=train["yield_obs"] - train["benchmark_yield"])
                   .groupby("rating_idx")["s"].mean())
    base_rating = test["benchmark_yield"].to_numpy() + test["rating_idx"].map(rating_mean).to_numpy()
    m = rmse(model.predict_yield(test), y_true)
    assert m < rmse(base_rating, y_true) < rmse(base_global, y_true)


def test_shrinkage_pulls_few_trade_bonds_toward_peers(parts, model):
    """Bond effect magnitude must be smaller than the raw mean residual for
    bonds with few trades, and approach it for bonds with many."""
    train = parts[0]
    resid = (train["yield_obs"] - train["benchmark_yield"]) - model.peer_spread(train)
    g = pd.DataFrame({"b": train["bond_id"], "r": resid}).groupby("b")["r"].agg(["mean", "size"])
    eff = pd.Series(model.bond_effect_)
    ratio = (eff.loc[g.index] / g["mean"]).abs()
    few = ratio[g["size"] <= 3].mean()
    many = ratio[g["size"] >= g["size"].quantile(0.9)].mean()
    assert few < many < 1.0 + 1e-9


def test_unseen_bond_gets_exactly_peer_prediction(parts, model):
    test = parts[2].copy()
    test["bond_id"] = 10_000_000 + np.arange(len(test))  # never in training
    assert np.allclose(model.predict_spread(test), model.peer_spread(test))


def test_better_rating_means_lower_predicted_spread(model):
    base = dict(sector_idx=0, tenor=5.0, liquidity=0.5, bond_id=-1)
    rows = pd.DataFrame([{**base, "rating_idx": r} for r in range(6)])
    assert np.all(np.diff(model.peer_spread(rows)) > 0)


def test_predicted_yield_is_benchmark_plus_spread(parts, model):
    t = parts[2]
    assert np.allclose(model.predict_yield(t), t["benchmark_yield"] + model.predict_spread(t))
