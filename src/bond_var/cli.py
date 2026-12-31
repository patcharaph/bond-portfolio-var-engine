"""Command line report: positions, sensitivities, VaR/ES, optional stress tests and backtest."""

import argparse
import sys

import numpy as np
import pandas as pd

from .attribution import position_risk, position_stress
from .backtest import christoffersen, kupiec, mcneil_frey, rolling_backtest
from .curve import RATINGS, TENORS, bootstrap, load_par_yields, load_spreads
from .default import LOSS_RATE, default_risk, load_default_rates
from .portfolio import load_portfolio, portfolio_cashflows, position_report
from .report import report_data, write_report
from .stress import load_scenarios, stress_test
from .update import main as update
from .var import METHODS, estimate


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["update"]:
        return update(argv[1:])
    parser = argparse.ArgumentParser(
        prog="bond-var", description=__doc__,
        epilog="Run 'bond-var update' to refresh the market data files from FRED.",
    )
    parser.add_argument("--portfolio", required=True, help="holdings CSV")
    parser.add_argument("--yields", required=True, help="FRED par yield CSV")
    parser.add_argument("--spreads", help="FRED credit spread CSV, needed for rated bonds")
    parser.add_argument("--stress", help="stress scenario CSV, shocks in bp")
    parser.add_argument("--default-rates", help="default rate CSV, adds one-year default losses")
    parser.add_argument("--loss-rate", type=float, default=LOSS_RATE,
                        help="share of face lost when a bond defaults (default: 0.6)")
    parser.add_argument(
        "--by-position", nargs="?", const="filtered", choices=METHODS, metavar="METHOD",
        help="show each position's share of the risk (default method: filtered)",
    )
    parser.add_argument("--date", help="valuation date (default: latest curve)")
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--horizon", type=int, default=1, help="VaR horizon in trading days")
    parser.add_argument("--window", type=int, default=500, help="daily changes used for VaR")
    parser.add_argument("--backtest", action="store_true", help="run a rolling one-day backtest")
    parser.add_argument("--html", help="write an HTML report here; also runs the backtest")
    args = parser.parse_args(argv)
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    if args.horizon < 1 or args.window < 2:
        parser.error("--horizon must be at least 1 and --window at least 2")

    try:
        run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def print_with_total(values, labels):
    series = pd.Series(values, index=labels)
    series["Total"] = series.sum()
    print(series.to_string(float_format="{:,.0f}".format))


def print_defaults(risk):
    print("\nOne-year default losses (not part of VaR)")
    if risk.positions.empty:
        print("No rated bonds. Treasuries are treated as free of default risk.")
        return
    s = risk.summary
    for label, value in (
        ("Expected loss, average year", f"{s['expected']:,.0f}"),
        ("Expected loss, severe year", f"{s['severe']:,.0f}"),
        ("Simulated loss at 99%", f"{s['q99']:,.0f}"),
        ("Simulated loss at 99.9%", f"{s['q999']:,.0f}"),
        ("Chance of any default", f"{s['any_default']:.1%}"),
        (f"Largest single issuer ({s['largest_issuer']})", f"{s['largest']:,.0f}"),
    ):
        print(f"{label:45s}{value:>12s}")
    table = risk.positions.assign(default_rate=risk.positions["default_rate"] * 100)
    print("\n" + table.rename(columns={"default_rate": "default_%"}).to_string(
        float_format="{:,.0f}".format, formatters={"default_%": "{:.2f}".format}))


def run(args):
    par = load_par_yields(args.yields)
    if args.spreads:
        spreads = load_spreads(args.spreads)
        par = par.loc[par.index.intersection(spreads.index)]
    if args.date:
        date = pd.Timestamp(args.date)
        if date not in par.index:
            raise ValueError(f"no complete market data for {args.date}")
        par = par.loc[:date]
    if len(par) <= args.window:
        raise ValueError(f"--window {args.window} needs {args.window + 1} curves, got {len(par)}")
    factors = bootstrap(par)
    if args.spreads:
        factors = factors.join(spreads)
    date, today = factors.index[-1], factors.iloc[-1].to_numpy()
    changes = factors.diff().iloc[-args.window :].to_numpy()

    holdings = load_portfolio(args.portfolio)
    flows = portfolio_cashflows(holdings, date, with_spreads=bool(args.spreads))
    positions = position_report(holdings, date, today)

    print(f"Valuation date {date:%Y-%m-%d}, market value {flows.value(today):,.0f}\n")
    print(positions.to_string(float_format="{:,.2f}".format))
    print("\nKey-rate DV01")
    dv01 = flows.factor_dv01(today)
    print_with_total(dv01[: len(TENORS)], [f"{t:g}Y" for t in TENORS])
    if args.spreads:
        print("\nSpread DV01")
        print_with_total(dv01[len(TENORS) :], RATINGS)

    print(f"\n{args.horizon}-day risk at {args.confidence:.1%}, {args.window}-day window")
    by_method = {
        m: estimate(m, flows, today, changes, args.confidence, args.horizon) for m in METHODS
    }
    risk = pd.DataFrame(by_method, index=["VaR", "ES"]).T
    if args.spreads:
        is_rate = np.arange(changes.shape[1]) < len(TENORS)
        for label, used in (("VaR rates only", is_rate), ("VaR spreads only", ~is_rate)):
            risk[label] = [
                estimate(m, flows, today, changes * used, args.confidence, args.horizon).var
                for m in METHODS
            ]
    print(risk.to_string(float_format="{:,.0f}".format))

    if args.by_position:
        print(f"\nRisk by position, {args.by_position} method")
        table = position_risk(
            holdings, date, today, changes, args.by_position, args.confidence, args.horizon
        )
        print(table.to_string(float_format="{:,.0f}".format, na_rep=""))

    scenarios = stress = backtests = None
    if args.stress:
        scenarios = load_scenarios(args.stress)
        stress = stress_test(flows, today, scenarios)
        print("\nStress tests")
        print(stress.to_string(formatters={"% of value": "{:,.2f}".format},
                               float_format="{:,.0f}".format))

        if args.by_position:
            print("\nStress P&L by position")
            for kind, group in scenarios.groupby(level="type", sort=False):
                table = position_stress(holdings, date, today, group)
                print(f"\n{kind}\n" + table.to_string(float_format="{:,.0f}".format))

    defaults = None
    if args.default_rates:
        defaults = default_risk(
            holdings, positions["market_value"], date, load_default_rates(args.default_rates),
            args.loss_rate,
        )
        print_defaults(defaults)

    if args.backtest or args.html:
        backtests = {}
        for method in METHODS:
            result = rolling_backtest(method, flows, factors, args.confidence, args.window)
            breach = result["breach"]
            loss_to_es, es_p = mcneil_frey(result)
            backtests[method] = result, {
                "days": len(breach),
                "breaches": breach.sum(),
                "expected": len(breach) * (1 - args.confidence),
                "kupiec_p": kupiec(breach, args.confidence)[1],
                "christoffersen_p": christoffersen(breach)[1],
                "loss_to_es": loss_to_es,
                "es_p": es_p,
            }
        table = pd.DataFrame({method: stats for method, (_, stats) in backtests.items()}).T
        table = table.round({"expected": 1, "loss_to_es": 3}).round(4)
        print("\nOne-day backtest (p-value below 0.05 rejects the model)")
        table = table.rename(columns={"loss_to_es": "loss/ES"})
        print(table.astype({"days": int, "breaches": int}).to_string())

    if args.html:
        data = report_data(
            holdings, positions, date, today, changes, dv01, by_method,
            args.by_position or "filtered", args.confidence, args.horizon,
            scenarios, stress, backtests, defaults,
        )
        write_report(data, args.html)
        print(f"\nReport written to {args.html}")


if __name__ == "__main__":
    main()
