"""Value at Risk and expected shortfall, both reported as positive losses.

P&L is the instantaneous effect of moves in the risk factors (zero rates and,
for corporate bonds, credit spreads). Carry, roll-down and default are
excluded. Horizons beyond one day scale moves by sqrt(horizon).
"""

from typing import NamedTuple

import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm

from .portfolio import BP, CashFlows

METHODS = ("historical", "filtered", "parametric", "ewma", "monte_carlo")
ANALYTIC = ("parametric", "ewma")  # the others revalue simulated scenarios
EWMA_DECAY = 0.94  # RiskMetrics daily decay


class Risk(NamedTuple):
    var: float
    es: float


def _tail(pnl, confidence) -> Risk:
    losses = -pnl
    var = np.quantile(losses, confidence)
    return Risk(float(var), float(losses[losses >= var].mean()))


def _rescale_to_current_volatility(changes):
    """Scale each day's change by current volatility / volatility forecast for that day.

    EWMA volatility per factor, started at the window average. Each day's forecast
    uses that starting value and earlier days only, never the day itself.
    """
    start = (changes**2).mean(axis=0)
    updates = np.vstack([start, (1 - EWMA_DECAY) * changes**2])
    variance = lfilter([1], [1, -EWMA_DECAY], updates, axis=0)
    # A factor that never moves has zero variance and needs no scaling.
    ratio = np.divide(variance[-1], variance[:-1], out=np.ones_like(changes), where=start > 0)
    return changes * np.sqrt(ratio)


def simulated_shocks(method, changes, n_sims, seed) -> np.ndarray:
    """One-day factor moves (scenarios x factors) for the methods that revalue scenarios."""
    if method == "historical":
        return changes
    if method == "filtered":
        return _rescale_to_current_volatility(changes)
    if method == "monte_carlo":
        cov = covariance(method, changes)
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(np.zeros(len(cov)), cov, size=n_sims)
    raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")


def covariance(method, changes) -> np.ndarray:
    """Daily covariance with zero drift; EWMA weights recent days more."""
    weights = np.ones(len(changes))
    if method == "ewma":
        weights = EWMA_DECAY ** np.arange(len(changes))[::-1]
    return (changes.T * (weights / weights.sum())) @ changes


def normal_risk(sigma, confidence) -> Risk:
    z = norm.ppf(confidence)
    return Risk(sigma * z, sigma * norm.pdf(z) / (1 - confidence))


def estimate(
    method, flows: CashFlows, factors, changes, confidence=0.99, horizon=1, n_sims=10_000, seed=0
) -> Risk:
    """VaR and ES at `factors`, given one-day factor `changes` (days x factors)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    factors, changes = np.asarray(factors), np.asarray(changes)
    if len(changes) < 2:
        raise ValueError("need at least two daily changes")
    scale = np.sqrt(horizon)
    if method in ANALYTIC:
        delta = flows.factor_dv01(factors) / BP
        return normal_risk(scale * np.sqrt(delta @ covariance(method, changes) @ delta), confidence)
    shocks = simulated_shocks(method, changes, n_sims, seed)
    return _tail(flows.value(factors + scale * shocks) - flows.value(factors), confidence)
