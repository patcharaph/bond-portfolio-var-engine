"""One-year losses from issuers defaulting. Separate from VaR, which has no defaults."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from .curve import RATINGS
from .portfolio import DAYS_PER_YEAR

LOSS_RATE = 0.6
CHUNK = 20_000


class DefaultRisk(NamedTuple):
    positions: pd.DataFrame  # rated bonds only
    summary: dict


def load_default_rates(path) -> pd.DataFrame:
    """CSV columns: rating, average_pct, severe_pct (one-year default rates in percent)."""
    table = pd.read_csv(path)
    if list(table.columns) != ["rating", "average_pct", "severe_pct"]:
        raise ValueError("default rate columns must be rating, average_pct, severe_pct")
    if sorted(table["rating"]) != sorted(RATINGS):
        raise ValueError(f"default rates need exactly one row for each of {RATINGS}")
    rates = table.set_index("rating") / 100
    if not ((rates > 0) & (rates < 1)).all().all():
        raise ValueError("default rates must be between 0 and 100 percent")
    return rates.rename(columns={"average_pct": "average", "severe_pct": "severe"})


def asset_correlation(pd_) -> np.ndarray:
    """Basel correlation for corporates: 24% for the safest names, falling to 12%."""
    weight = (1 - np.exp(-50 * np.asarray(pd_))) / (1 - np.exp(-50))
    return 0.12 * weight + 0.24 * (1 - weight)


def simulate_losses(probabilities, losses, issuers, n_sims=200_000, seed=0) -> np.ndarray:
    """Portfolio loss in each simulated year.

    One-factor Gaussian model: an issuer defaults when its asset value, driven
    partly by a market factor shared by all issuers, falls below a threshold.
    Bonds of one issuer share the same asset value.
    """
    probabilities, losses = np.asarray(probabilities), np.asarray(losses)
    codes, names = pd.factorize(np.asarray(issuers))
    threshold = norm.ppf(probabilities)
    rho = asset_correlation(probabilities)
    rng = np.random.default_rng(seed)
    result = []
    for start in range(0, n_sims, CHUNK):  # in chunks, to limit memory for large portfolios
        n = min(CHUNK, n_sims - start)
        market = rng.standard_normal((n, 1))
        own = rng.standard_normal((n, len(names)))[:, codes]
        assets = np.sqrt(rho) * market + np.sqrt(1 - rho) * own
        result.append((assets < threshold) @ losses)
    return np.concatenate(result)


def default_risk(holdings, market_values, valuation_date, rates, loss_rate=LOSS_RATE) -> DefaultRisk:
    """Expected and simulated one-year default losses, against today's market value.

    A default costs the market value less the recovery, which is (1 - loss_rate)
    of face. Treasuries are treated as free of default risk.
    """
    if not 0 < loss_rate <= 1:
        raise ValueError("loss rate must be between 0 and 1")
    rated = (holdings["rating"] != "").to_numpy()
    bonds = holdings[rated]
    loss = np.asarray(market_values)[rated] - (1 - loss_rate) * bonds["face"].to_numpy()
    # A bond that matures within the year is only exposed until then.
    years = ((bonds["maturity"] - pd.Timestamp(valuation_date)).dt.days / DAYS_PER_YEAR).clip(upper=1)
    average, severe = (
        1 - (1 - rates[column].reindex(bonds["rating"]).to_numpy()) ** years.to_numpy()
        for column in ("average", "severe")
    )
    positions = pd.DataFrame({
        "issuer": bonds["issuer"].to_numpy(),
        "rating": bonds["rating"].to_numpy(),
        "default_rate": average,
        "loss_if_default": loss,
        "expected_loss": average * loss,
        "severe_loss": severe * loss,
    }, index=bonds["name"])

    simulated = simulate_losses(average, loss, bonds["issuer"]) if len(bonds) else np.zeros(1)
    # inverted_cdf returns a loss that was actually simulated, as few issuers means few outcomes.
    quantile = lambda q: float(np.quantile(simulated, q, method="inverted_cdf"))
    by_issuer = positions.groupby("issuer", sort=False)["loss_if_default"].sum()
    summary = {
        "expected": float(positions["expected_loss"].sum()),
        "any_default": float((simulated != 0).mean()),
        "q99": quantile(0.99),
        "q999": quantile(0.999),
        "severe": float(positions["severe_loss"].sum()),
        "largest": float(by_issuer.max()) if len(bonds) else 0.0,
        "largest_issuer": by_issuer.idxmax() if len(bonds) else None,
        "loss_rate": loss_rate,
    }
    return DefaultRisk(positions, summary)
