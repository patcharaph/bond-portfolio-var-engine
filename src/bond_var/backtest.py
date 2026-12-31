"""Rolling one-day backtest: Kupiec and Christoffersen for VaR, McNeil-Frey for ES."""

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from .var import estimate


def rolling_backtest(method, flows, factors: pd.DataFrame, confidence=0.99, window=500, n_sims=2_000):
    """One row per day: VaR and ES set the day before from trailing data, and the realised P&L.

    Cash flow times are held fixed, so every day tests today's portfolio
    against that day's rates and spreads.
    """
    levels = factors.to_numpy()
    changes = np.diff(levels, axis=0)
    if len(changes) <= window:
        raise ValueError(f"backtest needs more than {window} daily changes, got {len(changes)}")
    pnl = np.diff(flows.value(levels))
    # changes[i] is the move from day i to i+1, so VaR set on day i uses changes[:i].
    days = range(window, len(changes))
    risk = [
        # A new seed each day, so that Monte Carlo sampling error averages out over the backtest.
        estimate(
            method, flows, levels[i], changes[i - window : i], confidence, n_sims=n_sims, seed=i
        )
        for i in days
    ]
    result = pd.DataFrame(risk, columns=["var", "es"], index=factors.index[window + 1 :])
    result["pnl"] = pnl[window:]
    result["breach"] = result["pnl"] < -result["var"]
    return result


def _log_likelihood(breaches, total, p):
    return xlogy(breaches, p) + xlogy(total - breaches, 1 - p)


def kupiec(breaches, confidence) -> tuple[float, float]:
    """Unconditional coverage: is the breach rate 1 - confidence? Returns (LR, p-value)."""
    breaches = np.asarray(breaches, dtype=bool)
    n, x = len(breaches), breaches.sum()
    lr = 2 * (_log_likelihood(x, n, x / n) - _log_likelihood(x, n, 1 - confidence))
    lr = max(float(lr), 0.0)
    return lr, float(chi2.sf(lr, 1))


def christoffersen(breaches) -> tuple[float, float]:
    """Independence: is a breach equally likely after a breach? Returns (LR, p-value)."""
    breaches = np.asarray(breaches, dtype=bool)
    before, after = breaches[:-1], breaches[1:]
    n0, n1 = (~before).sum(), before.sum()
    x0, x1 = (after & ~before).sum(), (after & before).sum()
    rate = lambda x, n: x / n if n else 0.0
    lr = 2 * (
        _log_likelihood(x0, n0, rate(x0, n0))
        + _log_likelihood(x1, n1, rate(x1, n1))
        - _log_likelihood(x0 + x1, n0 + n1, rate(x0 + x1, n0 + n1))
    )
    lr = max(float(lr), 0.0)
    return lr, float(chi2.sf(lr, 1))


def mcneil_frey(result: pd.DataFrame, n_boot=10_000, seed=0) -> tuple[float, float]:
    """ES size: on breach days, is the average loss larger than ES?

    Takes the output of rolling_backtest. Returns (average loss / ES on breach
    days, p-value). The p-value is one-sided, so only ES that is too low is
    rejected, and comes from a studentised bootstrap. It is NaN with fewer than
    two breaches.
    """
    breaches = result[result["breach"]]
    excess = (-breaches["pnl"] / breaches["es"] - 1).to_numpy()
    n = len(excess)
    if n < 2:
        return (float(excess.mean() + 1) if n else np.nan), np.nan
    mean, std = excess.mean(), excess.std(ddof=1)
    # Resample under the null hypothesis that the average excess is zero.
    draws = (excess - mean)[np.random.default_rng(seed).integers(0, n, size=(n_boot, n))]
    means, stds = draws.mean(axis=1), draws.std(axis=1, ddof=1)
    t = np.divide(means, stds, out=np.zeros(n_boot), where=stds > 0)
    p = (1 + (t >= mean / std).sum()) / (n_boot + 1)
    return float(mean + 1), float(p)
