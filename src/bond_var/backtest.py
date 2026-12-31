"""Rolling one-day VaR backtest with Kupiec and Christoffersen tests."""

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from .var import estimate


def rolling_backtest(method, flows, zeros: pd.DataFrame, confidence=0.99, window=500, n_sims=2_000):
    """One row per day: VaR set the day before from trailing data, and the realised P&L.

    Cash flow times are held fixed, so every day tests today's portfolio
    against that day's rates.
    """
    levels = zeros.to_numpy()
    changes = np.diff(levels, axis=0)
    if len(changes) <= window:
        raise ValueError(f"backtest needs more than {window} daily changes, got {len(changes)}")
    pnl = np.diff(flows.value(levels))
    # changes[i] is the move from day i to i+1, so VaR set on day i uses changes[:i].
    days = range(window, len(changes))
    var = [
        estimate(method, flows, levels[i], changes[i - window : i], confidence, n_sims=n_sims).var
        for i in days
    ]
    result = pd.DataFrame({"var": var, "pnl": pnl[window:]}, index=zeros.index[window + 1 :])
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
