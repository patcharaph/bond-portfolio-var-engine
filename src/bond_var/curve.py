"""Risk factors: Treasury zero rates at key tenors, and credit spreads by rating.

The zero curve is linear in the zero rate between key tenors and flat outside
them, with continuous compounding. Spreads are ICE BofA option-adjusted spread
indices, added to the zero curve in parallel at every maturity.
"""

import numpy as np
import pandas as pd

FRED_TENORS = {
    "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1.0, "DGS2": 2.0, "DGS3": 3.0,
    "DGS5": 5.0, "DGS7": 7.0, "DGS10": 10.0, "DGS20": 20.0, "DGS30": 30.0,
}
TENORS = np.array(list(FRED_TENORS.values()))
FRED_SPREADS = {
    "BAMLC0A1CAAA": "AAA", "BAMLC0A2CAA": "AA", "BAMLC0A3CA": "A", "BAMLC0A4CBBB": "BBB",
    "BAMLH0A1HYBB": "BB", "BAMLH0A2HYB": "B", "BAMLH0A3HYC": "CCC",
}
RATINGS = list(FRED_SPREADS.values())
MAX_GAP_DAYS = 10


def _load_fred(path, names) -> pd.DataFrame:
    """Load FRED series (percent) as decimals, renamed by `names`.

    Days with any missing series (holidays) are dropped. If that leaves a gap
    longer than MAX_GAP_DAYS (e.g. the 30Y was not published in 2002-2006),
    only the history after the last gap is kept, so that a multi-year move is
    never mistaken for a daily change.
    """
    raw = pd.read_csv(path, index_col="observation_date", parse_dates=True)
    data = raw[list(names)].dropna().sort_index() / 100
    data.columns = list(names.values())
    gaps = np.flatnonzero(data.index.to_series().diff().dt.days > MAX_GAP_DAYS)
    return data.iloc[gaps[-1]:] if len(gaps) else data


def load_par_yields(path) -> pd.DataFrame:
    """Treasury par yields, one column per tenor."""
    return _load_fred(path, FRED_TENORS)


def load_spreads(path) -> pd.DataFrame:
    """Option-adjusted spreads, one column per rating."""
    return _load_fred(path, FRED_SPREADS)


def interp_weights(times, tenors=TENORS) -> np.ndarray:
    """Matrix W (times x tenors) such that zero(times) = W @ zero(tenors)."""
    return np.column_stack([np.interp(times, tenors, unit) for unit in np.eye(len(tenors))])


def bootstrap(par: pd.DataFrame) -> pd.DataFrame:
    """Solve for zero rates that reprice every par bond to 100, for all dates at once."""
    tenors = par.columns.to_numpy(dtype=float)
    y = par.to_numpy()
    zeros = np.zeros_like(y)
    for k, tenor in enumerate(tenors):
        if tenor <= 0.5:  # single payment, simple interest (bond-equivalent yield)
            zeros[:, k] = np.log1p(y[:, k] * tenor) / tenor
            continue
        times = np.arange(1, round(tenor * 2) + 1) / 2
        weights = interp_weights(times, tenors[: k + 1])
        cashflows = np.repeat(y[:, [k]] / 2, len(times), axis=1)
        cashflows[:, -1] += 1
        zeros[:, k] = y[:, k]
        for _ in range(50):  # Newton
            pv = cashflows * np.exp(-(zeros[:, : k + 1] @ weights.T) * times)
            step = (pv.sum(axis=1) - 1) / (pv @ (times * weights[:, k]))
            zeros[:, k] += step
            if np.abs(step).max() < 1e-13:
                break
        else:
            raise ValueError(f"bootstrap did not converge at the {tenor:g}Y tenor")
    return pd.DataFrame(zeros, index=par.index, columns=par.columns)
