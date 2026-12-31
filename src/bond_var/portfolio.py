"""Bond cash flows, pricing and sensitivities to rates and credit spreads."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .curve import RATINGS, TENORS, interp_weights

DAYS_PER_YEAR = 365.25
BP = 1e-4


@dataclass(frozen=True)
class CashFlows:
    """Dollar cash flows at times (in years) from the valuation date.

    Risk factors are the zero rates at TENORS. If `spread_weights` is given
    (cash flows x RATINGS, 1 for the bond's rating), they are followed by the
    spreads for RATINGS.
    """

    times: np.ndarray
    amounts: np.ndarray
    spread_weights: np.ndarray | None = None

    def __post_init__(self):
        weights = interp_weights(self.times)
        if self.spread_weights is not None:
            weights = np.hstack([weights, self.spread_weights])
        object.__setattr__(self, "weights", weights)

    def _pvs(self, factors) -> np.ndarray:
        return self.amounts * np.exp(-(np.asarray(factors) @ self.weights.T) * self.times)

    def value(self, factors):
        """PV for one set of factors (factors,) or many (scenarios, factors)."""
        return self._pvs(factors).sum(axis=-1)

    def factor_dv01(self, factors) -> np.ndarray:
        """Dollar gain per 1bp fall in each factor: key-rate DV01s, then spread DV01s."""
        return (self._pvs(factors) * self.times) @ self.weights * BP

    def duration(self, factors) -> float:
        """Sensitivity to a parallel shift in continuously compounded zero rates."""
        return self._pvs(factors) @ self.times / self.value(factors)

    def convexity(self, factors) -> float:
        return self._pvs(factors) @ self.times**2 / self.value(factors)


def load_portfolio(path) -> pd.DataFrame:
    """CSV columns: name, coupon (percent), maturity (YYYY-MM-DD), face (negative = short).

    An optional rating column marks corporate bonds; blank means Treasury. An
    optional issuer column links bonds that default together; blank means the
    bond has its own issuer.
    """
    # Only empty cells count as blank: a rating of "N/A" must not pass for a Treasury.
    holdings = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    holdings = holdings.dropna(how="all")
    columns = ["name", "coupon", "maturity", "face"]
    missing = set(columns) - set(holdings.columns)
    if missing:
        raise ValueError(f"portfolio is missing columns: {sorted(missing)}")
    if holdings.empty or holdings[columns].isna().any().any():
        raise ValueError("portfolio is empty or has blank values")
    # Spreadsheets often save dates like 05/06/2030, which could be May or June.
    dates = pd.to_datetime(holdings["maturity"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        bad = holdings["maturity"][dates.isna()].iloc[0]
        raise ValueError(f"maturity {bad!r} is not a date written as YYYY-MM-DD")
    holdings["maturity"] = dates
    for column in ("coupon", "face"):
        numbers = pd.to_numeric(holdings[column], errors="coerce")
        if numbers.isna().any():
            bad = holdings[column][numbers.isna()].iloc[0]
            raise ValueError(f"{column} {bad!r} is not a plain number (no commas or % signs)")
        holdings[column] = numbers
    ratings = holdings["rating"].fillna("") if "rating" in holdings else ""
    issuers = holdings["issuer"].fillna(holdings["name"]) if "issuer" in holdings else holdings["name"]
    holdings = holdings[columns].assign(rating=ratings, issuer=issuers)
    unknown = set(holdings["rating"]) - {"", *RATINGS}
    if unknown:
        raise ValueError(f"unknown ratings {sorted(unknown)}, expected {RATINGS} or blank")
    return holdings


def _months_before(maturity, months):
    date = maturity - pd.DateOffset(months=months)
    # Treasuries maturing at month end pay every coupon at month end.
    return date + pd.offsets.MonthEnd(0) if maturity.is_month_end else date


def bond_cashflows(coupon, maturity, face, valuation_date) -> tuple[CashFlows, float]:
    """Remaining cash flows and accrued interest of a semiannual bond (coupon in percent)."""
    maturity, valuation_date = pd.Timestamp(maturity), pd.Timestamp(valuation_date)
    if maturity <= valuation_date:
        raise ValueError(f"bond matured on {maturity:%Y-%m-%d}")
    dates = [maturity]
    while (previous := _months_before(maturity, 6 * len(dates))) > valuation_date:
        dates.append(previous)
    dates.reverse()

    payment = face * coupon / 200
    amounts = np.full(len(dates), payment, dtype=float)
    amounts[-1] += face
    times = (pd.DatetimeIndex(dates) - valuation_date).days.to_numpy() / DAYS_PER_YEAR
    accrued = payment * (valuation_date - previous).days / (dates[0] - previous).days
    keep = amounts != 0
    return CashFlows(times[keep], amounts[keep]), accrued


def portfolio_cashflows(holdings, valuation_date, with_spreads=False) -> CashFlows:
    """All cash flows of the portfolio pooled together."""
    rated = holdings["rating"] != ""
    if rated.any() and not with_spreads:
        raise ValueError("rated bonds need credit spread data")
    flows = [
        bond_cashflows(h.coupon, h.maturity, h.face, valuation_date)[0]
        for h in holdings.itertuples()
    ]
    spread_weights = None
    if with_spreads:
        by_bond = (holdings["rating"].to_numpy()[:, None] == np.array(RATINGS)).astype(float)
        spread_weights = np.repeat(by_bond, [len(f.times) for f in flows], axis=0)
    return CashFlows(
        np.concatenate([f.times for f in flows]),
        np.concatenate([f.amounts for f in flows]),
        spread_weights,
    )


def position_report(holdings, valuation_date, factors) -> pd.DataFrame:
    with_spreads = len(factors) > len(TENORS)
    rows = []
    for i, h in enumerate(holdings.itertuples()):
        _, accrued = bond_cashflows(h.coupon, h.maturity, h.face, valuation_date)
        flows = portfolio_cashflows(holdings.iloc[[i]], valuation_date, with_spreads)
        value = flows.value(factors)
        rows.append({
            "name": h.name,
            "market_value": value,
            "clean_price": (value - accrued) / h.face * 100,
            "duration": flows.duration(factors),
            "convexity": flows.convexity(factors),
            "dv01": flows.factor_dv01(factors)[: len(TENORS)].sum(),
        })
    return pd.DataFrame(rows).set_index("name")
