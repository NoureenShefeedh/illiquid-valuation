import pytest

from illiquid_valuation import bench
from illiquid_valuation.cli import demo_table, quote_text
from illiquid_valuation.__main__ import main
from illiquid_valuation.plots import calibration_curve, coverage_by_rating, shock_recovery


def test_liquid_aaa_is_priced_and_illiquid_junk_abstains():
    easy = quote_text("AAA", "FIN", 3, 0.07, 0.9, 2)
    hard = quote_text("B", "REALTY", 9, 0.12, 0.05, 120)
    assert "Verdict   : PRICE" in easy
    assert "Verdict   : ABSTAIN" in hard


def test_quote_interval_brackets_point_price():
    txt = quote_text("BBB", "NBFC", 5, 0.08, 0.2, 20)
    line = next(l for l in txt.splitlines() if l.startswith("Price"))
    point = float(line.split(":")[1].split()[0])
    lo, hi = (float(x) for x in line.split("[")[1].split("]")[0].split(","))
    assert lo < point < hi


def test_worse_credit_means_wider_interval_and_lower_price():
    def width(r):
        return float(next(l for l in quote_text(r, "CORP", 5, 0.08, 0.3, 10).splitlines()
                          if l.startswith("Price")).split("width")[1].split()[0])
    assert width("AAA") < width("BBB") < width("B")


@pytest.mark.parametrize(
    "kw",
    [dict(rating="XYZ"), dict(sector="NOPE"), dict(tenor=0.2), dict(tenor=50), dict(liquidity=1.5),
     dict(coupon=-0.1), dict(days_since_trade=-3)],
)
def test_quote_rejects_bad_input(kw):
    base = dict(rating="BBB", sector="CORP", tenor=5, coupon=0.08, liquidity=0.3, days_since_trade=10)
    base.update(kw)
    with pytest.raises(ValueError):
        quote_text(**base)


def test_cli_exits_with_error_on_bad_rating():
    with pytest.raises(SystemExit):
        main(["quote", "--rating", "XYZ", "--sector", "FIN", "--tenor", "5", "--coupon", "0.08", "--liquidity", "0.2"])


def test_demo_table_contract():
    t = demo_table(n=12)
    assert len(t) == 12
    assert set(t["verdict"]) <= {"PRICE", "ABSTAIN"}
    assert (t["lo"] <= t["price"]).all() and (t["price"] <= t["hi"]).all()
    assert t["inside"].mean() > 0.6  # loose sanity bound for 12 held-out points


def test_benchmarks_return_sane_numbers():
    thr, lat = bench.run(sizes=(1_000,), latency_calls=60)
    assert (thr["seconds"] > 0).all()
    assert lat["p50_ms"].iloc[0] <= lat["p99_ms"].iloc[0] <= lat["max_ms"].iloc[0]
    env = bench.environment()
    assert {"python", "numpy", "cpu_count"} <= set(env)


def test_figures_are_written(tmp_path):
    t = calibration_curve(tmp_path / "a.png", seeds=range(2))
    assert t.shape[1] == 3
    tab = coverage_by_rating(tmp_path / "b.png", seeds=range(2))
    assert tab.shape == (6, 3)
    shock_recovery(tmp_path / "c.png", seeds=range(2))
    for n in "abc":
        assert (tmp_path / f"{n}.png").stat().st_size > 5_000
