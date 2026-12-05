"""Experiments that stress the claims: misspecification, cold start, abstention.

Each returns a tidy DataFrame; __main__ prints them and tests assert on them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .abstain import risk_coverage
from .data import ShockConfig, UniverseConfig, make_universe
from .evaluate import ACI_GAMMA, ACI_WINDOW
from .intervals import ConformalValuer
from .model import CompsSpreadModel
from .online import online_intervals
from .split import time_split

# (label, spec, bond_effects): from the full model down to "knows nothing".
MODEL_LADDER = (
    ("full (peers + bond effect)", "full", True),
    ("peers only", "full", False),
    ("rating only", "rating_only", False),
    ("constant (global mean)", "constant", False),
)


def _rmse_bps(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)) * 1e4)


def misspecification(seeds, alpha: float = 0.10, n_bonds: int = 300, n_days: int = 500) -> pd.DataFrame:
    """Does coverage survive a deliberately wrong point model?

    exch_*  : RANDOM split (exchangeable) + static Mondrian -> the theorem's regime
    drift_* : TIME split + online ACI -> the realistic regime
    """
    rows = []
    for seed in seeds:
        d = make_universe(UniverseConfig(n_bonds=n_bonds, n_days=n_days, seed=seed))
        idx = np.random.default_rng(seed).permutation(len(d))
        n = len(d)
        r_tr, r_ca, r_te = d.iloc[idx[: n // 2]], d.iloc[idx[n // 2 : 3 * n // 4]], d.iloc[idx[3 * n // 4 :]]
        t_tr, t_ca, t_te = time_split(d)
        for label, spec, be in MODEL_LADDER:
            m = CompsSpreadModel(spec, be).fit(r_tr)
            v = ConformalValuer(m, alpha, "mondrian").fit_scale(r_tr).calibrate(r_ca)
            lo, hi = v.predict_yield_interval(r_te)
            y = r_te["yield_obs"].to_numpy()
            exch_cov = float(np.mean((y >= lo) & (y <= hi)))
            exch_w = float(np.mean(hi - lo) * 1e4)

            m = CompsSpreadModel(spec, be).fit(t_tr)
            v = ConformalValuer(m, alpha, "normalized_mondrian").fit_scale(t_tr)
            lo2, hi2 = online_intervals(v, t_ca, t_te, gamma=ACI_GAMMA, window=ACI_WINDOW)
            y2 = t_te["yield_obs"].to_numpy()
            rows.append(
                {
                    "model": label,
                    "seed": seed,
                    "rmse_true_bps": _rmse_bps(m.predict_yield(t_te), t_te["true_yield"]),
                    "exch_coverage": exch_cov,
                    "exch_width_bps": exch_w,
                    "drift_aci_coverage": float(np.mean((y2 >= lo2) & (y2 <= hi2))),
                    "drift_aci_width_bps": float(np.mean(hi2 - lo2) * 1e4),
                }
            )
    out = pd.DataFrame(rows).drop(columns="seed")
    order = [m[0] for m in MODEL_LADDER]
    return out.groupby("model").mean().loc[order]


THIN_KS = (0, 1, 2, 5, 10, None)  # None = full training history


def _effects_from_first_k(model, train: pd.DataFrame, k):
    """Shrunk and raw bond effects using only each bond's EARLIEST k train trades."""
    resid = (train["yield_obs"] - train["benchmark_yield"]) - model.peer_spread(train)
    g = pd.DataFrame({"b": train["bond_id"].to_numpy(), "d": train["day"].to_numpy(), "r": resid.to_numpy()})
    g = g.sort_values(["b", "d"], kind="stable")
    if k is not None:
        g = g.groupby("b").head(k)
    agg = g.groupby("b")["r"].agg(["mean", "size"]) if len(g) else pd.DataFrame(columns=["mean", "size"])
    raw = agg["mean"].to_dict()
    shrunk = (agg["size"] / (agg["size"] + model.k_) * agg["mean"]).to_dict()
    return shrunk, raw


def cold_start(seeds, alpha: float = 0.10, n_bonds: int = 300, n_days: int = 500, ks=THIN_KS) -> pd.DataFrame:
    """Controlled thin-data study: every bond keeps only its earliest k train trades.

    The same test rows are scored for every k, so rows are directly comparable.
    peer-only ignores own history; raw trusts k trades fully; shrunk is the model.
    Peer coefficients and k_ (shrinkage strength) come from the full train set.
    """
    import copy

    recs = []
    for seed in seeds:
        d = make_universe(UniverseConfig(n_bonds=n_bonds, n_days=n_days, seed=seed))
        tr, ca, te = time_split(d)
        base = CompsSpreadModel().fit(tr)
        yt, yo = te["true_yield"].to_numpy(), te["yield_obs"].to_numpy()
        peer = te["benchmark_yield"].to_numpy() + base.peer_spread(te)
        for k in ks:
            shrunk_map, raw_map = _effects_from_first_k(base, tr, k)
            m = copy.copy(base)
            m.bond_effect_ = shrunk_map
            raw = peer + te["bond_id"].map(raw_map).fillna(0.0).to_numpy()
            v = ConformalValuer(m, alpha, "normalized_mondrian").fit_scale(tr)
            lo, hi = online_intervals(v, ca, te, gamma=ACI_GAMMA, window=ACI_WINDOW)
            recs.append(
                {
                    "k": "all" if k is None else k,
                    "se_peer": float(np.mean((peer - yt) ** 2)),
                    "se_raw": float(np.mean((raw - yt) ** 2)),
                    "se_shrunk": float(np.mean((m.predict_yield(te) - yt) ** 2)),
                    "coverage": float(np.mean((yo >= lo) & (yo <= hi))),
                    "width_bps": float(np.mean(hi - lo) * 1e4),
                }
            )
    df = pd.DataFrame(recs)
    order = ["all" if k is None else k for k in ks]
    g = df.groupby("k").mean().loc[order]
    out = pd.DataFrame(
        {
            "rmse_peer_only_bps": np.sqrt(g["se_peer"]) * 1e4,
            "rmse_raw_mean_bps": np.sqrt(g["se_raw"]) * 1e4,
            "rmse_shrunk_bps": np.sqrt(g["se_shrunk"]) * 1e4,
            "aci_coverage": g["coverage"],
            "aci_width_bps": g["width_bps"],
        }
    )
    out.index.name = "train_trades_per_bond"
    return out


def policy_summary(seeds, policy=None, alpha: float = 0.10, shock: ShockConfig | None = None,
                   n_bonds: int = 300, n_days: int = 500) -> pd.Series:
    """Apply a concrete AbstentionPolicy to the online valuer; pool over seeds."""
    from .abstain import AbstentionPolicy

    policy = policy or AbstentionPolicy()
    acc, rej, cov_acc = [], [], []
    n_all = 0
    for seed in seeds:
        d = make_universe(UniverseConfig(n_bonds=n_bonds, n_days=n_days, seed=seed, shock=shock))
        tr, ca, te = time_split(d)
        m = CompsSpreadModel().fit(tr)
        v = ConformalValuer(m, alpha, "normalized_mondrian").fit_scale(tr)
        lo, hi = online_intervals(v, ca, te, gamma=ACI_GAMMA, window=ACI_WINDOW)
        from .bond import price_from_yield

        plo = price_from_yield(np.clip(hi, -0.05, 1.5), te["coupon"], te["tenor"])
        phi = price_from_yield(np.clip(lo, -0.05, 1.5), te["coupon"], te["tenor"])
        ok = policy.accept_mask(plo, phi)
        err = (m.predict_yield(te) - te["true_yield"].to_numpy()) ** 2
        yo = te["yield_obs"].to_numpy()
        acc.append(err[ok])
        rej.append(err[~ok])
        cov_acc.append(((yo >= lo) & (yo <= hi))[ok])
        n_all += len(te)
    a, r, c = np.concatenate(acc), np.concatenate(rej), np.concatenate(cov_acc)
    return pd.Series(
        {
            "fraction_priced": len(a) / n_all,
            "rmse_true_priced_bps": float(np.sqrt(a.mean()) * 1e4) if len(a) else float("nan"),
            "rmse_true_abstained_bps": float(np.sqrt(r.mean()) * 1e4) if len(r) else float("nan"),
            "coverage_of_priced": float(c.mean()) if len(c) else float("nan"),
        }
    )


def abstention_curve(seeds, alpha: float = 0.10, shock: ShockConfig | None = None,
                     n_bonds: int = 300, n_days: int = 500) -> pd.DataFrame:
    """Risk-coverage curve of the online normalized-Mondrian valuer, averaged over seeds."""
    curves = []
    for seed in seeds:
        d = make_universe(UniverseConfig(n_bonds=n_bonds, n_days=n_days, seed=seed, shock=shock))
        tr, ca, te = time_split(d)
        m = CompsSpreadModel().fit(tr)
        v = ConformalValuer(m, alpha, "normalized_mondrian").fit_scale(tr)
        lo, hi = online_intervals(v, ca, te, gamma=ACI_GAMMA, window=ACI_WINDOW)
        c = risk_coverage(te["yield_obs"], m.predict_yield(te), lo, hi, y_true=te["true_yield"])
        curves.append(c)
    return pd.concat(curves).groupby("fraction_priced").mean()
