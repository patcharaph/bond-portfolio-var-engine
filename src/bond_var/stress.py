"""Stress tests: full revaluation under fixed shocks to rates and credit spreads."""

import numpy as np
import pandas as pd

from .curve import RATINGS, TENORS
from .portfolio import BP

SHOCK_COLUMNS = [f"{t:g}Y" for t in TENORS] + RATINGS


def load_scenarios(path) -> pd.DataFrame:
    """CSV columns: type, scenario, then a shock in bp for each tenor and rating (blank = 0)."""
    table = pd.read_csv(path)
    expected = ["type", "scenario", *SHOCK_COLUMNS]
    if set(table.columns) != set(expected):
        wrong = sorted(set(table.columns) ^ set(expected))
        raise ValueError(f"scenario columns missing or not recognised: {wrong}")
    table[SHOCK_COLUMNS] = table[SHOCK_COLUMNS].fillna(0).astype(float)
    return table.set_index(["type", "scenario"])[SHOCK_COLUMNS]


def stress_test(flows, factors, scenarios) -> pd.DataFrame:
    """P&L of each scenario, and of its rate and spread shocks on their own.

    The two parts do not add up exactly to the total, because of convexity.
    """
    factors = np.asarray(factors)
    # Without spread factors the portfolio is all Treasuries, which spreads do not affect.
    shocks = scenarios.to_numpy()[:, : len(factors)] * BP
    is_rate = np.arange(len(factors)) < len(TENORS)
    base = flows.value(factors)
    pnl = lambda moves: flows.value(factors + moves) - base
    return pd.DataFrame(
        {
            "P&L": pnl(shocks),
            "% of value": pnl(shocks) / base * 100,
            "rates only": pnl(shocks * is_rate),
            "spreads only": pnl(shocks * ~is_rate),
        },
        index=scenarios.index,
    )
