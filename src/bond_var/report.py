"""Self-contained HTML risk report."""

import json
import math
from importlib.resources import files
from pathlib import Path

from .attribution import position_risk, position_stress
from .curve import RATINGS, TENORS


def _clean(value):
    """Plain JSON types, with NaN as null."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and math.isnan(value) else value


def report_data(
    holdings, positions, date, factors, changes, dv01, risk, method, confidence, horizon,
    scenarios=None, stress=None, backtests=None, defaults=None,
) -> dict:
    """Everything the page shows. `risk` and `backtests` are keyed by method."""
    has_spreads = len(factors) > len(TENORS)
    contributions = {}
    for name in risk:
        table = position_risk(holdings, date, factors, changes, name, confidence, horizon)[:-1]
        table.columns = ["var", "es", "share", "alone", "without"]
        contributions[name] = table.reset_index().to_dict("records")
    data = {
        "date": f"{date:%Y-%m-%d}",
        "market_value": positions["market_value"].sum(),
        "window": len(changes),
        "confidence": confidence,
        "horizon": horizon,
        "method": method,
        "uses_ice_data": has_spreads,
        "holdings": [
            {**h, "maturity": f"{h['maturity']:%Y-%m-%d}", **p}
            for h, p in zip(holdings.to_dict("records"), positions.to_dict("records"))
        ],
        "key_rate_dv01": [[f"{t:g}Y", v] for t, v in zip(TENORS, dv01)],
        "spread_dv01": list(zip(RATINGS, dv01[len(TENORS) :])) if has_spreads else None,
        "risk": {name: {"var": r.var, "es": r.es} for name, r in risk.items()},
        "contributions": contributions,
        "stress": None,
        "backtest": None,
        "defaults": None,
    }
    if stress is not None:
        by_position = position_stress(holdings, date, factors, scenarios)[:-1].to_numpy()
        data["stress"] = [
            {"type": kind, "name": name, "pnl": row["P&L"], "rates": row["rates only"],
             "spreads": row["spreads only"], "positions": list(by_position[:, i])}
            for i, ((kind, name), row) in enumerate(stress.iterrows())
        ]
    if backtests is not None:
        data["backtest"] = {
            name: {
                "dates": [f"{d:%Y-%m-%d}" for d in result.index],
                "pnl": [round(v, 2) for v in result["pnl"]],
                "var": [round(v, 2) for v in result["var"]],
                "stats": stats,
            }
            for name, (result, stats) in backtests.items()
        }
    if defaults is not None and len(defaults.positions):
        data["defaults"] = {
            "summary": defaults.summary,
            "positions": defaults.positions.reset_index().to_dict("records"),
        }
    return _clean(data)


def write_report(data, path):
    template = files("bond_var").joinpath("report_template.html").read_text(encoding="utf-8")
    # Names come from the user's files, so nothing in them may close the script element.
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__DATA__", payload), encoding="utf-8")
