"""Command line report: positions, key-rate DV01s, VaR/ES and optional backtest."""

import argparse

import pandas as pd

from .backtest import christoffersen, kupiec, mcneil_frey, rolling_backtest
from .curve import TENORS, bootstrap, load_par_yields
from .portfolio import load_portfolio, portfolio_cashflows, position_report
from .var import METHODS, estimate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bond-var", description=__doc__)
    parser.add_argument("--portfolio", required=True, help="holdings CSV")
    parser.add_argument("--yields", required=True, help="FRED par yield CSV")
    parser.add_argument("--date", help="valuation date (default: latest curve)")
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--horizon", type=int, default=1, help="VaR horizon in trading days")
    parser.add_argument("--window", type=int, default=500, help="daily changes used for VaR")
    parser.add_argument("--backtest", action="store_true", help="run a rolling one-day backtest")
    args = parser.parse_args(argv)
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1")
    if args.horizon < 1 or args.window < 2:
        parser.error("--horizon must be at least 1 and --window at least 2")

    try:
        run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


def run(args):
    par = load_par_yields(args.yields)
    if args.date:
        date = pd.Timestamp(args.date)
        if date not in par.index:
            raise ValueError(f"no complete yield curve for {args.date}")
        par = par.loc[:date]
    if len(par) <= args.window:
        raise ValueError(f"--window {args.window} needs {args.window + 1} curves, got {len(par)}")
    zeros = bootstrap(par)
    date, today = zeros.index[-1], zeros.iloc[-1].to_numpy()
    changes = zeros.diff().iloc[-args.window :]

    holdings = load_portfolio(args.portfolio)
    flows = portfolio_cashflows(holdings, date)
    positions = position_report(holdings, date, today)

    print(f"Valuation date {date:%Y-%m-%d}, market value {flows.value(today):,.0f}\n")
    print(positions.to_string(float_format="{:,.2f}".format))
    print("\nKey-rate DV01")
    dv01 = pd.Series(flows.key_rate_dv01(today), index=[f"{t:g}Y" for t in TENORS])
    dv01["Total"] = dv01.sum()
    print(dv01.to_string(float_format="{:,.0f}".format))

    print(f"\n{args.horizon}-day risk at {args.confidence:.1%}, {args.window}-day window")
    risk = pd.DataFrame(
        {m: estimate(m, flows, today, changes, args.confidence, args.horizon) for m in METHODS},
        index=["VaR", "ES"],
    ).T
    print(risk.to_string(float_format="{:,.0f}".format))

    if args.backtest:
        rows = {}
        for method in METHODS:
            result = rolling_backtest(method, flows, zeros, args.confidence, args.window)
            breach = result["breach"]
            loss_to_es, es_p = mcneil_frey(result)
            rows[method] = {
                "days": len(breach),
                "breaches": breach.sum(),
                "expected": round(len(breach) * (1 - args.confidence), 1),
                "kupiec_p": round(kupiec(breach, args.confidence)[1], 4),
                "christoffersen_p": round(christoffersen(breach)[1], 4),
                "loss/ES": round(loss_to_es, 3),
                "es_p": round(es_p, 4),
            }
        print("\nOne-day backtest (p-value below 0.05 rejects the model)")
        print(pd.DataFrame(rows).T.astype({"days": int, "breaches": int}).to_string())


if __name__ == "__main__":
    main()
