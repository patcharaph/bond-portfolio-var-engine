import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from bond_var.attribution import contributions, position_risk, position_stress
from bond_var import update
from bond_var.backtest import christoffersen, kupiec, mcneil_frey, rolling_backtest
from bond_var.cli import main
from bond_var.curve import (
    FRED_SPREADS,
    FRED_TENORS,
    RATINGS,
    TENORS,
    bootstrap,
    interp_weights,
    load_par_yields,
    load_spreads,
)
from bond_var.default import asset_correlation, default_risk, load_default_rates, simulate_losses
from bond_var.portfolio import CashFlows, bond_cashflows, load_portfolio, portfolio_cashflows
from bond_var.stress import SHOCK_COLUMNS, load_scenarios, stress_test
from bond_var.var import METHODS, estimate

DATA = Path(__file__).parents[1] / "data"
FLAT = np.full(len(TENORS), 0.04)


@pytest.fixture(scope="module")
def par():
    # Pinned, so that refreshing the data cannot change or break the tests.
    return load_par_yields(DATA / "treasury_par_yields.csv").loc[:"2026-12-29"]


@pytest.fixture(scope="module")
def zeros(par):
    return bootstrap(par)


@pytest.fixture(scope="module")
def flows(zeros):
    return portfolio_cashflows(load_portfolio(DATA / "sample_portfolio.csv"), zeros.index[-1])


def test_bootstrap_reprices_par_bonds_on_every_date(par, zeros):
    for tenor in TENORS[TENORS >= 1]:
        times = np.arange(0.5, tenor + 0.1, 0.5)
        discount = np.exp(-(zeros.to_numpy() @ interp_weights(times).T) * times)
        price = par[tenor] / 2 * discount.sum(axis=1) + discount[:, -1]
        np.testing.assert_allclose(price, 1, atol=1e-10)


def test_flat_par_curve_gives_flat_zeros():
    par = pd.DataFrame([[0.04] * 9], columns=TENORS[1:])
    np.testing.assert_allclose(bootstrap(par), 2 * np.log(1.02), atol=1e-12)


def test_loader_drops_holidays_and_history_before_a_long_gap(tmp_path):
    dates = ["2002-01-02", "2006-02-09", "2006-02-10", "2006-02-13"]
    raw = pd.DataFrame(5.0, index=pd.Index(dates, name="observation_date"), columns=FRED_TENORS)
    raw.loc["2006-02-10", "DGS30"] = np.nan
    raw.to_csv(tmp_path / "y.csv")
    loaded = load_par_yields(tmp_path / "y.csv")
    assert list(loaded.index) == [pd.Timestamp("2006-02-09"), pd.Timestamp("2006-02-13")]
    assert (loaded == 0.05).all().all()


def test_coupon_schedule_and_accrued():
    flows, accrued = bond_cashflows(6, "2026-08-31", 100, "2025-04-15")
    expected = pd.to_datetime(["2025-08-31", "2026-02-28", "2026-08-31"])
    days = (expected - pd.Timestamp("2025-04-15")).days
    np.testing.assert_allclose(flows.times, days / 365.25)
    np.testing.assert_allclose(flows.amounts, [3, 3, 103])
    assert accrued == pytest.approx(3 * 46 / 184)  # Feb 28 -> Apr 15 over Feb 28 -> Aug 31


def test_coupon_paid_on_valuation_date_is_excluded():
    flows, accrued = bond_cashflows(6, "2026-05-15", 100, "2025-11-15")
    np.testing.assert_allclose(flows.amounts, [103])
    assert accrued == 0


def test_matured_bond_is_rejected():
    with pytest.raises(ValueError, match="matured"):
        bond_cashflows(5, "2025-01-01", 100, "2025-01-01")


def test_zero_coupon_closed_form():
    bond = CashFlows(np.array([7.0]), np.array([100.0]))
    assert bond.value(FLAT) == pytest.approx(100 * np.exp(-0.28))
    assert bond.duration(FLAT) == pytest.approx(7)
    assert bond.convexity(FLAT) == pytest.approx(49)


def test_key_rate_dv01_matches_finite_difference(flows, zeros):
    today = zeros.iloc[-1].to_numpy()
    bumps = np.eye(len(TENORS)) * 1e-4
    numeric = (flows.value(today - bumps) - flows.value(today + bumps)) / 2
    np.testing.assert_allclose(flows.factor_dv01(today), numeric, rtol=1e-5)


def test_historical_var_on_known_parallel_shifts():
    bond = CashFlows(np.array([1.0]), np.array([100.0]))
    shifts = np.arange(101) * 1e-4
    risk = estimate("historical", bond, FLAT, np.outer(shifts, np.ones(len(TENORS))), 0.95)
    loss = bond.value(FLAT) * (1 - np.exp(-shifts))
    assert risk.var == pytest.approx(loss[95])
    assert risk.es == pytest.approx(loss[95:].mean())


def test_parametric_var_closed_form():
    bond = CashFlows(np.array([10.0]), np.array([100.0]))
    changes = np.outer([1e-3, -1e-3], np.ones(len(TENORS)))  # zero-mean sigma of 10bp
    risk = estimate("parametric", bond, FLAT, changes, 0.99, horizon=4)
    sigma = bond.value(FLAT) * 10 * 1e-3 * 2
    assert risk.var == pytest.approx(2.326348 * sigma)
    assert risk.es == pytest.approx(2.665214 * sigma)


def test_ewma_weights_recent_days_by_decay():
    bond = CashFlows(np.array([10.0]), np.array([100.0]))
    moves = np.array([3e-3, -1e-3, 2e-3])  # oldest first
    risk = estimate("ewma", bond, FLAT, np.outer(moves, np.ones(len(TENORS))), 0.99)
    variance = (0.94**2 * 9e-6 + 0.94 * 1e-6 + 4e-6) / (0.94**2 + 0.94 + 1)
    assert risk.var == pytest.approx(2.326348 * bond.value(FLAT) * 10 * np.sqrt(variance))


def test_ewma_equals_parametric_when_volatility_is_constant(flows, zeros):
    changes = np.outer(np.tile([1e-3, -1e-3], 50), np.ones(len(TENORS)))
    args = (flows, zeros.iloc[-1], changes)
    np.testing.assert_allclose(estimate("ewma", *args), estimate("parametric", *args))


def test_filtered_rescales_by_volatility_known_before_each_day():
    bond = CashFlows(np.array([1.0]), np.array([100.0]))
    moves = np.array([1e-3, 3e-3])
    v0 = 5e-6  # window average of squared moves
    v1 = 0.94 * v0 + 0.06 * 1e-6
    v2 = 0.94 * v1 + 0.06 * 9e-6
    shocks = moves * np.sqrt(v2 / np.array([v0, v1]))
    risk = estimate("filtered", bond, FLAT, np.outer(moves, np.ones(len(TENORS))), 0.5)
    losses = bond.value(FLAT) * (1 - np.exp(-shocks))
    assert risk.var == pytest.approx(losses.mean())
    assert risk.es == pytest.approx(losses[1])


def test_filtered_equals_historical_when_volatility_is_constant(flows, zeros):
    changes = np.outer(np.tile([1e-3, -1e-3], 50), np.ones(len(TENORS)))
    args = (flows, zeros.iloc[-1], changes)
    np.testing.assert_allclose(estimate("filtered", *args), estimate("historical", *args))


def test_monte_carlo_agrees_with_parametric_for_small_moves(flows, zeros):
    args = (flows, zeros.iloc[-1], zeros.diff().iloc[-500:] / 100)
    simulated = estimate("monte_carlo", *args, n_sims=200_000)
    np.testing.assert_allclose(simulated, estimate("parametric", *args), rtol=0.02)


def test_kupiec_known_value():
    breaches = np.zeros(250, dtype=bool)
    breaches[:5] = True
    lr, p = kupiec(breaches, 0.99)
    assert lr == pytest.approx(1.9568, abs=1e-4)
    assert p == pytest.approx(0.1619, abs=1e-4)


def test_christoffersen_flags_clusters_only():
    clustered, spread = np.zeros(500, dtype=bool), np.zeros(500, dtype=bool)
    clustered[100:110] = True
    spread[::50] = True
    assert christoffersen(clustered)[1] < 0.001
    assert christoffersen(spread)[1] > 0.05
    assert christoffersen(np.zeros(500, dtype=bool)) == (0.0, 1.0)


def _breach_days(losses, es=100.0):
    losses = np.asarray(losses, dtype=float)
    return pd.DataFrame({"es": es, "pnl": -losses, "breach": losses > 80})


def test_mcneil_frey_rejects_only_es_that_is_too_low():
    # Normal breach days average 100 and must pass; quiet days must be ignored.
    fair = np.r_[np.linspace(85, 115, 20), np.zeros(500)]
    ratio, p = mcneil_frey(_breach_days(fair))
    assert ratio == pytest.approx(1) and 0.4 < p < 0.6
    ratio, p = mcneil_frey(_breach_days(fair * 1.2))
    assert ratio == pytest.approx(1.2) and p < 0.01
    assert mcneil_frey(_breach_days(fair, es=120))[1] > 0.95


def test_mcneil_frey_needs_two_breaches():
    ratio, p = mcneil_frey(_breach_days([110, 0]))
    assert ratio == pytest.approx(1.1) and np.isnan(p)
    assert np.isnan(mcneil_frey(_breach_days([0, 0]))).all()


@pytest.mark.parametrize("method", ["historical", "filtered", "ewma"])
def test_backtest_var_uses_no_future_data(method, flows, zeros):
    base = rolling_backtest(method, flows, zeros.iloc[:120], window=100)
    altered = zeros.iloc[:120].copy()
    altered.iloc[-1] += 0.05
    shocked = rolling_backtest(method, flows, altered, window=100)
    pd.testing.assert_frame_equal(base[["var", "es"]], shocked[["var", "es"]])
    assert shocked["breach"].iloc[-1]
    assert len(base) == 19 and base.index[-1] == zeros.index[119]


def test_monte_carlo_backtest_has_no_persistent_sampling_bias(flows, zeros):
    # Small moves, so Monte Carlo and parametric VaR should agree on average.
    small = zeros.iloc[-1] + (zeros.iloc[-400:] - zeros.iloc[-1]) / 100
    simulated = rolling_backtest("monte_carlo", flows, small, window=100)
    exact = rolling_backtest("parametric", flows, small, window=100)
    assert (simulated["var"] / exact["var"]).mean() == pytest.approx(1, abs=0.015)


@pytest.fixture(scope="module")
def spread_csv(par, tmp_path_factory):
    """Synthetic spreads: the real ICE BofA data must not be redistributed."""
    dates = par.index[-700:]
    noise = np.random.default_rng(3).normal(0, 0.01, (len(dates), len(RATINGS)))
    levels = np.array([0.5, 0.7, 0.9, 1.3, 2.2, 4, 10]) + noise.cumsum(axis=0) / 5
    path = tmp_path_factory.mktemp("spreads") / "oas.csv"
    pd.DataFrame(levels, index=dates, columns=list(FRED_SPREADS)).to_csv(path)
    return path


@pytest.fixture(scope="module")
def mixed(zeros, spread_csv):
    factors = zeros.join(load_spreads(spread_csv), how="inner")
    holdings = load_portfolio(DATA / "sample_corporate_portfolio.csv")
    return portfolio_cashflows(holdings, factors.index[-1], with_spreads=True), factors


def test_spread_discounting_closed_form():
    bbb = np.array([[rating == "BBB" for rating in RATINGS]], dtype=float)
    bond = CashFlows(np.array([7.0]), np.array([100.0]), bbb)
    factors = np.r_[FLAT, [0.01, 0.01, 0.01, 0.02, 0.05, 0.05, 0.05]]
    assert bond.value(factors) == pytest.approx(100 * np.exp(-0.06 * 7))


def test_factor_dv01_with_spreads_matches_finite_difference(mixed):
    flows, factors = mixed
    today = factors.iloc[-1].to_numpy()
    bumps = np.eye(len(today)) * 1e-4
    numeric = (flows.value(today - bumps) - flows.value(today + bumps)) / 2
    np.testing.assert_allclose(flows.factor_dv01(today), numeric, rtol=1e-5, atol=1e-6)
    spread_dv01 = pd.Series(flows.factor_dv01(today)[len(TENORS):], index=RATINGS)
    assert set(spread_dv01.index[spread_dv01 > 0]) == {"AA", "A", "BBB", "BB", "B"}


def test_treasuries_ignore_spreads(flows, zeros, mixed):
    _, factors = mixed
    holdings = load_portfolio(DATA / "sample_portfolio.csv")
    with_spreads = portfolio_cashflows(holdings, zeros.index[-1], with_spreads=True)
    assert with_spreads.value(factors.iloc[-1]) == pytest.approx(flows.value(zeros.iloc[-1]))


def test_rated_bonds_need_known_ratings_and_spreads(tmp_path):
    holdings = load_portfolio(DATA / "sample_corporate_portfolio.csv")
    with pytest.raises(ValueError, match="need credit spread data"):
        portfolio_cashflows(holdings, "2026-12-29")
    holdings.assign(rating="Baa").to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(ValueError, match="unknown ratings"):
        load_portfolio(tmp_path / "p.csv")


def test_filtered_handles_factors_that_never_move(mixed):
    flows, factors = mixed
    changes = factors.diff().iloc[-300:].to_numpy()
    rates_only = changes * (np.arange(changes.shape[1]) < len(TENORS))
    risk = estimate("filtered", flows, factors.iloc[-1], rates_only)
    assert np.isfinite(risk).all() and risk.var > 0


def test_cli_report_with_spreads(capsys, spread_csv):
    main(["--portfolio", str(DATA / "sample_corporate_portfolio.csv"),
          "--yields", str(DATA / "treasury_par_yields.csv"), "--spreads", str(spread_csv),
          "--stress", str(DATA / "stress_scenarios.csv"), "--by-position",
          "--default-rates", str(DATA / "default_rates.csv")])
    out = capsys.readouterr().out
    assert all(word in out for word in ["Spread DV01", "VaR spreads only", "Corp BB 5Y",
                                    "Fed 2026 rates and credit",
                                    "VaR contribution", "Stress P&L by position",
                                    "Simulated loss at 99.9%"])


@pytest.mark.parametrize("method", METHODS)
def test_contributions_add_up_to_portfolio_risk(method, mixed):
    flows, factors = mixed
    holdings = load_portfolio(DATA / "sample_corporate_portfolio.csv")
    holdings.loc[1, "face"] *= -1  # include a short
    date, today = factors.index[-1], factors.iloc[-1].to_numpy()
    changes = factors.diff().iloc[-250:].to_numpy()
    table = position_risk(holdings, date, today, changes, method, 0.975, horizon=5)
    pooled = portfolio_cashflows(holdings, date, with_spreads=True)
    total = estimate(method, pooled, today, changes, 0.975, horizon=5)
    assert table["VaR contribution"].iloc[:-1].sum() == pytest.approx(total.var)
    assert table["ES contribution"].iloc[:-1].sum() == pytest.approx(total.es)


def test_contributions_separate_a_hedge_from_the_risk_it_offsets():
    # Losses only depend on the net position: +100 and -60 of the same zero-coupon bond.
    long, short = (CashFlows(np.array([5.0]), np.array([a])) for a in (100.0, -60.0))
    changes = np.outer(np.linspace(-1e-3, 1e-3, 101), np.ones(len(TENORS)))
    for method in ("historical", "parametric"):
        var, es = contributions(method, [long, short], FLAT, changes, 0.95)
        assert var[1] == pytest.approx(-0.6 * var[0]) and es[1] == pytest.approx(-0.6 * es[0])


def test_single_position_is_all_of_the_risk(zeros):
    holdings = load_portfolio(DATA / "sample_portfolio.csv").iloc[:1]
    row = position_risk(holdings, zeros.index[-1], zeros.iloc[-1].to_numpy(),
                        zeros.diff().iloc[-250:].to_numpy(), "historical").iloc[0]
    assert row["VaR contribution"] == pytest.approx(row["VaR alone"])
    assert row["VaR without it"] == 0


def test_position_stress_adds_up(mixed):
    flows, factors = mixed
    scenarios = load_scenarios(DATA / "stress_scenarios.csv")
    holdings = load_portfolio(DATA / "sample_corporate_portfolio.csv")
    table = position_stress(holdings, factors.index[-1], factors.iloc[-1], scenarios)
    total = stress_test(flows, factors.iloc[-1], scenarios)["P&L"]
    np.testing.assert_allclose(table.iloc[:-1].sum(), total)
    assert (table.loc["Note 5Y", ["Fed 2026 credit"]] == 0).all()


def test_default_loss_arithmetic():
    rates = load_default_rates(DATA / "default_rates.csv")
    # The average rates are the EU 3-year benchmarks spread evenly over three years.
    three_year = 1 - (1 - rates["average"]) ** 3
    np.testing.assert_allclose(three_year[RATINGS], [.001, .001, .0025, .01, .075, .2, .34], atol=2e-5)
    holdings = pd.DataFrame({
        "name": ["UST", "BB", "B half year"], "issuer": ["UST", "BB", "B half year"],
        "rating": ["", "BB", "B"], "face": [100.0, 100.0, 200.0],
        "maturity": pd.to_datetime(["2030-01-01", "2030-01-01", "2026-07-02"]),
    })
    risk = default_risk(holdings, [101.0, 90.0, 210.0], "2026-01-01", rates, loss_rate=0.7)
    assert list(risk.positions.index) == ["BB", "B half year"]
    np.testing.assert_allclose(risk.positions["loss_if_default"], [60, 150])
    half = 182 / 365.25
    np.testing.assert_allclose(risk.positions["severe_loss"], [0.15 * 60, (1 - 0.7**half) * 150])
    assert risk.summary["largest_issuer"] == "B half year"


def test_simulated_defaults_match_the_exact_joint_probability():
    p = np.array([0.05, 0.10])
    rho = asset_correlation(p)
    market = np.linspace(-8, 8, 4001)
    given = norm.cdf((norm.ppf(p) - np.sqrt(rho) * market[:, None]) / np.sqrt(1 - rho))
    both = (given.prod(axis=1) * norm.pdf(market)).sum() * (market[1] - market[0])
    losses = simulate_losses(p, [1.0, 2.0], ["x", "y"])
    assert losses.mean() == pytest.approx(0.25, rel=0.03)
    assert (losses == 3).mean() == pytest.approx(both, rel=0.05)
    assert both > 1.5 * p.prod()  # defaults cluster
    same_issuer = simulate_losses([0.05, 0.05], [1.0, 2.0], ["x", "x"])
    assert set(same_issuer) == {0.0, 3.0}
    assert asset_correlation([1e-9, 0.9]) == pytest.approx([0.24, 0.12])


def test_default_risk_without_rated_bonds_and_bad_inputs(tmp_path):
    rates = load_default_rates(DATA / "default_rates.csv")
    holdings = load_portfolio(DATA / "sample_portfolio.csv")
    risk = default_risk(holdings, holdings["face"], "2026-12-29", rates)
    assert risk.positions.empty and risk.summary["q999"] == risk.summary["expected"] == 0
    with pytest.raises(ValueError, match="loss rate"):
        default_risk(holdings, holdings["face"], "2026-12-29", rates, loss_rate=60)
    (tmp_path / "r.csv").write_text("rating,average_pct,severe_pct\nAAA,0.1,1\n")
    with pytest.raises(ValueError, match="exactly one row"):
        load_default_rates(tmp_path / "r.csv")


@pytest.mark.parametrize("row, message", [
    ("A,5,05/06/2030,1000,", "05/06/2030.*YYYY-MM-DD"),
    ('A,5,2030-06-05,"1,000,000",', "face '1,000,000'"),
    ("A,5%,2030-06-05,1000,", "coupon '5%'"),
    ("A,5,2030-06-05,1000,N/A", "unknown ratings"),
    ("A,5,2030-06-05,,", "blank values"),
])
def test_portfolio_rejects_ambiguous_or_unclear_values(row, message, tmp_path):
    (tmp_path / "p.csv").write_text(f"name,coupon,maturity,face,rating\n{row}\n")
    with pytest.raises(ValueError, match=message):
        load_portfolio(tmp_path / "p.csv")


def test_portfolio_accepts_files_saved_by_excel(tmp_path):
    (tmp_path / "p.csv").write_bytes(
        b"\xef\xbb\xbfname,coupon,maturity,face\r\nA,5,2036-11-15,1000\r\n,,,\r\n")
    holdings = load_portfolio(tmp_path / "p.csv")
    assert len(holdings) == 1 and holdings["face"].iloc[0] == 1000


def test_blank_issuers_fall_back_to_the_bond_name(tmp_path):
    (tmp_path / "p.csv").write_text(
        "name,coupon,maturity,face,rating,issuer\nX 5Y,5,2031-01-15,100,BBB,X Corp\n"
        "X 9Y,5,2035-01-15,100,BBB,X Corp\nY,5,2031-01-15,100,A,\n")
    assert list(load_portfolio(tmp_path / "p.csv")["issuer"]) == ["X Corp", "X Corp", "Y"]


def _fred(rows, series=FRED_SPREADS):
    """FRED-style CSV with the same value for every series on each date."""
    lines = [",".join(["observation_date", *series])]
    lines += [",".join([date] + [str(value)] * len(series)) for date, value in rows.items()]
    return "\n".join(lines) + "\n"


def test_update_adds_days_and_revisions_but_keeps_old_history(tmp_path, monkeypatch):
    path = tmp_path / "s.csv"
    path.write_text(_fred({"2024-01-02": 1.0, "2024-01-03": 1.1, "2024-01-04": 1.2}))
    # FRED no longer has 2 January, has blanked the 3rd, revised the 4th and added the 5th.
    latest = _fred({"2024-01-03": "", "2024-01-04": 1.25, "2024-01-05": 1.3})
    monkeypatch.setattr(update, "download", lambda series: latest)
    message = update.update_file(path, FRED_SPREADS)
    assert message.startswith("new days: 1, revised values: 7, now 2024-01-02 to 2024-01-05")
    assert path.read_text() == _fred(
        {"2024-01-02": 1.0, "2024-01-03": 1.1, "2024-01-04": 1.25, "2024-01-05": 1.3})
    assert update.update_file(path, FRED_SPREADS).startswith("new days: 0, revised values: 0")
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left behind


def test_update_warns_about_a_gap(tmp_path, monkeypatch):
    path = tmp_path / "s.csv"
    path.write_text(_fred({"2020-01-02": 1.0}))
    monkeypatch.setattr(update, "download", lambda series: _fred({"2024-01-02": 1.0}))
    assert "Warning: gap before 2024-01-02" in update.update_file(path, FRED_SPREADS)


@pytest.mark.parametrize("bad", ["<html>Service unavailable</html>", "", _fred({}),
                                 "observation_date,DGS10\n2024-01-02,4\n"])
def test_update_leaves_the_file_alone_when_the_download_is_bad(bad, tmp_path, monkeypatch, capsys):
    yields, spreads = tmp_path / "y.csv", tmp_path / "s.csv"
    yields.write_text(_fred({"2024-01-02": 4.0}, FRED_TENORS))
    before = _fred({"2024-01-02": 1.0})
    spreads.write_text(before)
    good = _fred({"2024-01-02": 4.0, "2024-01-03": 4.1}, FRED_TENORS)
    monkeypatch.setattr(update, "download", lambda s: good if s is FRED_TENORS else bad)
    with pytest.raises(SystemExit):
        main(["update", "--yields", str(yields), "--spreads", str(spreads)])
    assert spreads.read_text() == before and "not updated" in capsys.readouterr().out
    assert len(load_par_yields(yields)) == 2  # the other file is still refreshed


def _report(tmp_path, portfolio, *options):
    path = tmp_path / "new folder" / "report.html"
    main(["--portfolio", str(portfolio), "--yields", str(DATA / "treasury_par_yields.csv"),
          "--date", "2024-06-28", "--window", "800", "--html", str(path), *options])
    page = path.read_text(encoding="utf-8")
    return page, json.loads(re.search(r'<script id="data"[^>]*>(.*?)</script>', page, re.S)[1])


def test_html_report_matches_the_engine(tmp_path, zeros):
    portfolio = DATA / "sample_portfolio.csv"
    page, data = _report(tmp_path, portfolio, "--stress", str(DATA / "stress_scenarios.csv"))
    known = zeros.loc[:"2024-06-28"]
    flows = portfolio_cashflows(load_portfolio(portfolio), known.index[-1])
    args = (flows, known.iloc[-1], known.diff().iloc[-800:])
    for method in METHODS:
        risk = estimate(method, *args)
        assert data["risk"][method] == pytest.approx({"var": risk.var, "es": risk.es})
        assert sum(p["es"] for p in data["contributions"][method]) == pytest.approx(risk.es)
        backtest = data["backtest"][method]
        breaches = sum(p < -v for p, v in zip(backtest["pnl"], backtest["var"]))
        assert backtest["stats"]["breaches"] == breaches
    for scenario in data["stress"]:
        assert sum(scenario["positions"]) == pytest.approx(scenario["pnl"])
    assert not data["uses_ice_data"] and data["spread_dv01"] is None
    assert not re.search(r'(src|href)="?http', page)  # works offline


def test_html_report_escapes_names_from_the_portfolio(tmp_path):
    name = "</script><script>alert(1)</script>"
    portfolio = tmp_path / "p.csv"
    portfolio.write_text(f"name,coupon,maturity,face\n{name},4,2030-05-15,1000000\n")
    page, data = _report(tmp_path, portfolio)
    assert name not in page and data["holdings"][0]["name"] == name
    assert data["stress"] is None


def test_stress_closed_form():
    bbb = np.array([[rating == "BBB" for rating in RATINGS]], dtype=float)
    bond = CashFlows(np.array([5.0]), np.array([100.0]), bbb)
    factors = np.r_[FLAT, np.full(len(RATINGS), 0.02)]
    shocks = pd.DataFrame(0.0, index=["x"], columns=SHOCK_COLUMNS)
    shocks[["5Y", "BBB", "BB"]] = [100.0, 300.0, 900.0]  # BB must not matter
    base = 100 * np.exp(-0.3)
    result = stress_test(bond, factors, shocks).loc["x"]
    assert result["P&L"] == pytest.approx(base * (np.exp(-0.2) - 1))
    assert result["% of value"] == pytest.approx((np.exp(-0.2) - 1) * 100)
    assert result["rates only"] == pytest.approx(base * (np.exp(-0.05) - 1))
    assert result["spreads only"] == pytest.approx(base * (np.exp(-0.15) - 1))


def test_stress_scenarios_on_treasuries(flows, zeros):
    result = stress_test(flows, zeros.iloc[-1], load_scenarios(DATA / "stress_scenarios.csv"))
    assert (result.loc["credit", "P&L"] == 0).all()
    up, down = (result.loc[("rates", f"Yields {s}100bp"), "P&L"] for s in "+-")
    assert up < 0 < down and down > -up  # convexity


def test_scenario_file_is_validated(tmp_path):
    table = pd.read_csv(DATA / "stress_scenarios.csv")
    table.rename(columns={"BBB": "Baa"}).to_csv(tmp_path / "s.csv", index=False)
    with pytest.raises(ValueError, match="BBB.*Baa"):
        load_scenarios(tmp_path / "s.csv")
    table["BBB"] = np.nan
    table.to_csv(tmp_path / "s.csv", index=False)
    assert (load_scenarios(tmp_path / "s.csv")["BBB"] == 0).all()


def test_cli_report(capsys):
    main(["--portfolio", str(DATA / "sample_portfolio.csv"),
          "--yields", str(DATA / "treasury_par_yields.csv"), "--date", "2026-12-29"])
    out = capsys.readouterr().out
    assert all(word in out for word in ["Key-rate DV01", "historical", "monte_carlo", "Bond 30Y"])
