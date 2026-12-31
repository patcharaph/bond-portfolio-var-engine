# Bond Portfolio VaR Engine

[![Tests](https://github.com/patcharaph/bond-portfolio-var-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/patcharaph/bond-portfolio-var-engine/actions/workflows/tests.yml)

Value at Risk and expected shortfall for bond portfolios, covering interest rate and credit
spread risk, with stress tests and one-year default losses. An independent educational project, not a production risk model. It has two separate parts:

| | Python engine (`src/bond_var`) | Web lab (`index.html`) |
|---|---|---|
| Purpose | Main engine | Teaching and checking against Excel |
| Data | Real US Treasury yields from FRED | Synthetic yields and holdings (THB) |
| Bonds | US Treasuries and rated corporates, semiannual coupons, any maturity | Annual coupons, 1Y/2Y/3Y, valued on a coupon date |
| VaR methods | Historical, filtered historical, parametric, EWMA, Monte Carlo | Historical: full repricing and key-rate DV01 |
| Stress tests | Rates, credit and combined scenarios | None |
| Default losses | One-year expected and simulated losses | None |
| Backtest | Kupiec, Christoffersen and McNeil-Frey | None |

Their results are not directly comparable: the data, compounding, and quantile and ES
conventions differ.

## Python engine

### Usage

```
pip install -e ".[dev]"
bond-var --portfolio data/sample_portfolio.csv --yields data/treasury_par_yields.csv --backtest
pytest
```

With corporate bonds (run `bond-var update` first to download the spreads):

```
bond-var --portfolio data/sample_corporate_portfolio.csv --yields data/treasury_par_yields.csv \
  --spreads data/ice_bofa_oas.csv --window 250 --backtest \
  --stress data/stress_scenarios.csv --by-position \
  --default-rates data/default_rates.csv
```

Add `--html reports/report.html` to any of these for a charted report in a single file that works
offline. It also runs the backtest. **Do not publish a report made with `--spreads`:** it contains
figures derived from ICE data. Git ignores the `reports/` folder.

Options: `--date`, `--confidence` (0.99), `--horizon` in trading days (1), `--window` (500).

### Inputs

**Portfolio** CSV: `name,coupon,maturity,face`, with the coupon in percent and the maturity as
YYYY-MM-DD. A negative face is
a short position. An optional `rating` column (AAA, AA, A, BBB, BB, B, CCC) marks corporate
bonds; blank means Treasury. An optional `issuer` column links bonds of one company, which then
default together. Both sample portfolios are made up for illustration. Keep your own holdings in
`private/`, which git ignores.

**Market data** is refreshed with one command, with no API key:

```
bond-var update
```

It downloads the latest yields and spreads from FRED and merges them into the files in `data/`.
New days and revisions are added, and existing days are never dropped. That matters for spreads:
FRED only serves the latest three years, so your file is the only copy of anything older. Use
`--no-spreads` for Treasury yields only.

**Yields** CSV: Treasury constant maturity par yields from FRED. The included file starts in 2021.

**Credit spreads** CSV, only needed for rated bonds: ICE BofA option-adjusted spread indices by
rating, from FRED. ICE does not allow redistribution, so the file is not included and is ignored
by git. `bond-var update` downloads your own copy; do not commit it. With only about three years
of history, use a window of about 250 days when backtesting.

**Stress scenarios** CSV, optional: one row per scenario with a shock in basis points for each
tenor and rating. Edit `data/stress_scenarios.csv` to change or add scenarios. The Fed 2026 rows
come from the Federal Reserve's final 2026 severely adverse
[global market shock](https://www.federalreserve.gov/supervisionreg/files/2026_Final_Severely_Adverse_Market_Shock_simplified-shocks.xlsx)
(US government yields, and advanced economy corporate bond spreads; its non-defaulted "below B"
shock is used for CCC). The half-size, parallel, steeper and flatter rows are simple choices, not
published scenarios.

**Default rates** CSV, optional: `data/default_rates.csv` has one-year default rates by rating, in
percent, and can be edited.

- `average_pct` is the long-run three-year benchmark in Annex I of
  [EU Regulation 2016/1799](https://www.legislation.gov.uk/eur/2016/1799/annexes) (Open Government
  Licence), converted to one year at a constant rate. Its credit quality steps 1 to 6 are read as
  AAA/AA, A, BBB, BB, B and CCC.
- `severe_pct` is the default risk weight in the Basel Framework,
  [MAR22](https://www.bis.org/committees/bcbs/basel-framework/81322/chapter.pdf) Table 2. Source:
  BIS. These weights set bank capital and are not average default rates.

### Method

- **Curve:** zero rates at 10 key tenors, solved so that par bonds reprice exactly. Rates are
  continuously compounded and linear between tenors.
- **Credit spreads:** one spread per rating, added to the zero curve at every maturity. The seven
  spreads join the zero rates as risk factors, so every VaR method captures how the two move
  together. The report also shows VaR from rates alone and from spreads alone.
- **Historical:** replays the window's daily factor changes with full revaluation.
- **Filtered historical:** rescales each past change from the volatility at the time to current
  volatility (EWMA per factor, daily decay 0.94), then replays it with full revaluation.
- **Parametric:** delta-normal on key-rate DV01s, so it ignores convexity.
- **EWMA:** parametric VaR with exponentially weighted covariance (daily decay 0.94), so it reacts
  faster to changes in volatility.
- **Monte Carlo:** multivariate normal shocks with full revaluation.
- **Stress tests:** full revaluation under each scenario's instant shocks, with the rate and
  spread parts also shown on their own.
- **Default losses:** a separate one-year measure. A default costs the market value less a 40%
  recovery of face (change it with `--loss-rate`). Losses at 99% and 99.9% come from 200,000
  simulated years at the average rates, in a one-factor model with the Basel corporate
  correlations. The severe year is the expected loss at the severe rates.
- **Risk by position:** `--by-position` splits VaR, ES and stress P&L across the holdings, using
  filtered historical VaR unless another method is named. Contributions add up to the portfolio
  total, and a negative one is a hedge. For simulated methods the VaR split rests on one or two
  scenarios, so prefer the ES split when choosing what to reduce.
- **Backtest:** rolling one-day VaR and ES. Kupiec tests the breach rate, Christoffersen tests
  breach independence, and McNeil-Frey tests whether losses on breach days exceed ES on average
  (one-sided, studentised bootstrap).

### Limitations

- VaR and stress tests exclude default losses, which are reported separately. Downgrades,
  liquidity and issuer-specific price moves are not covered.
- One-year default rates spread evenly from a three-year rate are probably too low for CCC, where
  defaults come early, and too high for BB and B.
- With few issuers, simulated default losses move in large steps from one issuer to the next.
- Bonds are priced off the fitted curve and rating spread, not from market quotes. Embedded
  options are ignored, and quoted spreads are applied as continuously compounded.
- Spread shocks are the same at every maturity within a rating.
- Stress shocks have no probability or time horizon attached.
- P&L is an instantaneous rate move, excluding carry and roll-down.
- Horizons over one day scale rate moves by the square root of time.
- Settlement is same-day, and payments falling on weekends are not moved.
- The ES test sees only breach days, so it has limited power at 99%. Run it at
  `--confidence 0.975` or `0.95` as well.
- The backtest holds today's cash flow times fixed through history.

## Web lab

Open `index.html` in a desktop browser. It needs no installation or network access. Enter the
same inputs in `excel/Bond_Portfolio_Full_Repricing_VaR.xlsx` to compare. All its data is
synthetic; do not add internal or proprietary data to this repository.

### Model

- 251 synthetic spot curves give 250 one-day shocks, which are added to the current curve.
  Scenario 1 is a tutorial shock (+50, +100, 0 bp), not a sampled move.
- Full repricing discounts every cash flow at its shocked spot rate with annual compounding.
- Key-rate DV01 bumps each spot rate by +1 bp and applies the shocks linearly.
- VaR is the nearest-rank loss quantile. ES averages the worst tail with fractional weights.
- Not covered: credit spread, carry, default, FX, accrued interest and non-annual dates.

### Expected results

Face 100M THB each, 3% coupons and curve, maturities 1/2/3 years, amounts in THB:

| Case | VaR | ES |
|---|---:|---:|
| Full repricing, 99% | 635,052.81 | 1,389,175.12 |
| Key-rate DV01, 99% | 636,146.49 | 1,401,974.67 |
| Full repricing, 95% | 479,469.59 | 697,751.76 |
| Full repricing, 99%, no Bond C | 348,680.75 | 1,153,866.73 |

Portfolio value is 300,000,000 and scenario 1 loses 2,423,440.84. That one scenario makes up
about 70% of the 99% full repricing ES, so do not read the ES as a realistic risk level.

### Verification

```
node tests/verify.cjs index.html tests/excel_expected.json
```

This needs Node.js but no npm packages. It checks all 250 scenario P&Ls and 750 bond values
against Excel within 0.02 THB, plus edge cases. The page has also been checked in Chrome.
