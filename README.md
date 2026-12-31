# Bond Portfolio VaR Engine

Interest rate Value at Risk for US Treasury portfolios: curve bootstrapping, full
revaluation, key-rate DV01s, three VaR methods with expected shortfall, and backtesting.

## Usage

```
pip install -e ".[dev]"
bond-var --portfolio data/sample_portfolio.csv --yields data/treasury_par_yields.csv --backtest
pytest
```

Options: `--date`, `--confidence` (0.99), `--horizon` in trading days (1), `--window` (500).

## Inputs

**Portfolio** CSV: `name,coupon,maturity,face`, with the coupon in percent. A negative face is
a short position. `data/sample_portfolio.csv` is made up for illustration.

**Yields** CSV: Treasury constant maturity par yields from FRED. The sample runs from 2021 to
2026-12-29. To refresh it (no API key needed):

```
curl -o data/treasury_par_yields.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO,DGS6MO,DGS1,DGS2,DGS3,DGS5,DGS7,DGS10,DGS20,DGS30"
```

## Method

- **Curve:** zero rates at 10 key tenors, solved so that par bonds reprice exactly. Rates are
  continuously compounded and linear between tenors.
- **Historical:** replays the window's daily zero rate changes with full revaluation.
- **Parametric:** delta-normal on key-rate DV01s, so it ignores convexity.
- **Monte Carlo:** multivariate normal shocks with full revaluation.
- **Backtest:** rolling one-day VaR with Kupiec (breach rate) and Christoffersen
  (breach independence) tests.

## Limitations

- Interest rate risk only: no credit, liquidity, or issue-specific spreads. Bonds are priced
  off the fitted curve, not from market quotes.
- P&L is an instantaneous rate move, excluding carry and roll-down.
- Horizons over one day scale rate moves by the square root of time.
- Settlement is same-day, and payments falling on weekends are not moved.
- The backtest holds today's cash flow times fixed through history.
