"""Risk by position: contributions to VaR, ES and stress losses."""

import numpy as np
import pandas as pd

from .curve import TENORS
from .portfolio import BP, portfolio_cashflows
from .stress import stress_test
from .var import ANALYTIC, Risk, covariance, estimate, normal_risk, simulated_shocks


def contributions(
    method, position_flows, factors, changes, confidence=0.99, horizon=1, n_sims=10_000, seed=0
) -> Risk:
    """Arrays with each position's share of portfolio VaR and ES, adding up to `estimate`.

    Analytic methods use the marginal effect of each position. Simulated methods
    use each position's loss in the scenarios that set the portfolio's VaR and
    ES. For VaR that is only one or two scenarios, so ES contributions are the
    more stable of the two.
    """
    factors, changes = np.asarray(factors), np.asarray(changes)
    scale = np.sqrt(horizon)
    if method in ANALYTIC:
        deltas = np.array([f.factor_dv01(factors) for f in position_flows]) / BP
        total = deltas.sum(axis=0)
        cov = covariance(method, changes)
        sigma = np.sqrt(total @ cov @ total)
        return normal_risk(scale * (deltas @ cov @ total) / sigma, confidence)

    shocked = factors + scale * simulated_shocks(method, changes, n_sims, seed)
    losses = np.column_stack([f.value(factors) - f.value(shocked) for f in position_flows])
    losses = losses[np.argsort(losses.sum(axis=1))]
    # Same interpolated quantile as np.quantile, which `estimate` uses.
    rank = (len(losses) - 1) * confidence
    low, high = int(np.floor(rank)), int(np.ceil(rank))
    var = losses[low] + (rank - low) * (losses[high] - losses[low])
    return Risk(var, losses[high:].mean(axis=0))


def _flows_by_position(holdings, valuation_date, factors):
    with_spreads = len(factors) > len(TENORS)
    everything = range(len(holdings))
    flows = lambda rows: portfolio_cashflows(holdings.iloc[rows], valuation_date, with_spreads)
    alone = [flows([i]) for i in everything]
    without = [flows([j for j in everything if j != i]) if len(holdings) > 1 else None
               for i in everything]
    return alone, without


def position_risk(
    holdings, valuation_date, factors, changes, method, confidence=0.99, horizon=1
) -> pd.DataFrame:
    """Contributions, plus the VaR of each position alone and of the portfolio without it."""
    alone, without = _flows_by_position(holdings, valuation_date, factors)
    var = lambda f: estimate(method, f, factors, changes, confidence, horizon).var if f else 0.0
    parts = contributions(method, alone, factors, changes, confidence, horizon)
    table = pd.DataFrame(
        {
            "VaR contribution": parts.var,
            "ES contribution": parts.es,
            "% of ES": parts.es / parts.es.sum() * 100,
            "VaR alone": [var(f) for f in alone],
            "VaR without it": [var(f) for f in without],
        },
        index=holdings["name"],
    )
    table.loc["Total"] = [parts.var.sum(), parts.es.sum(), 100, np.nan, np.nan]
    return table


def position_stress(holdings, valuation_date, factors, scenarios) -> pd.DataFrame:
    """P&L of each position (rows) in each scenario (columns)."""
    alone, _ = _flows_by_position(holdings, valuation_date, factors)
    table = pd.DataFrame(
        [stress_test(f, factors, scenarios)["P&L"].to_numpy() for f in alone],
        index=holdings["name"],
        columns=scenarios.index.get_level_values("scenario"),
    )
    table.loc["Total"] = table.sum()
    return table
