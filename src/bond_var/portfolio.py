"""Treasury cash flows, pricing and rate sensitivities."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .curve import interp_weights

DAYS_PER_YEAR = 365.25
BP = 1e-4


@dataclass(frozen=True)
class CashFlows:
    """Dollar cash flows at times (in years) from the valuation date."""

    times: np.ndarray
    amounts: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "weights", interp_weights(self.times))

    def _pvs(self, zeros) -> np.ndarray:
        return self.amounts * np.exp(-(np.asarray(zeros) @ self.weights.T) * self.times)

    def value(self, zeros):
        """PV for one zero curve (tenors,) or many (scenarios, tenors)."""
        return self._pvs(zeros).sum(axis=-1)

    def key_rate_dv01(self, zeros) -> np.ndarray:
        """Dollar gain per 1bp fall in each key zero rate."""
        return (self._pvs(zeros) * self.times) @ self.weights * BP

    def duration(self, zeros) -> float:
        """Sensitivity to a parallel shift in continuously compounded zero rates."""
        return self._pvs(zeros) @ self.times / self.value(zeros)

    def convexity(self, zeros) -> float:
        return self._pvs(zeros) @ self.times**2 / self.value(zeros)


def load_portfolio(path) -> pd.DataFrame:
    """CSV columns: name, coupon (percent), maturity, face (negative = short)."""
    holdings = pd.read_csv(path, parse_dates=["maturity"])
    columns = ["name", "coupon", "maturity", "face"]
    missing = set(columns) - set(holdings.columns)
    if missing:
        raise ValueError(f"portfolio is missing columns: {sorted(missing)}")
    if holdings.empty or holdings[columns].isna().any().any():
        raise ValueError("portfolio is empty or has blank values")
    return holdings[columns]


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


def portfolio_cashflows(holdings, valuation_date) -> CashFlows:
    """All cash flows of the portfolio pooled together."""
    flows = [
        bond_cashflows(h.coupon, h.maturity, h.face, valuation_date)[0]
        for h in holdings.itertuples()
    ]
    return CashFlows(
        np.concatenate([f.times for f in flows]), np.concatenate([f.amounts for f in flows])
    )


def position_report(holdings, valuation_date, zeros) -> pd.DataFrame:
    rows = []
    for h in holdings.itertuples():
        flows, accrued = bond_cashflows(h.coupon, h.maturity, h.face, valuation_date)
        value = flows.value(zeros)
        rows.append({
            "name": h.name,
            "market_value": value,
            "clean_price": (value - accrued) / h.face * 100,
            "duration": flows.duration(zeros),
            "convexity": flows.convexity(zeros),
            "dv01": flows.key_rate_dv01(zeros).sum(),
        })
    return pd.DataFrame(rows).set_index("name")
