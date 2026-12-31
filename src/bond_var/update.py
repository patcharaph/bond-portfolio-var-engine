"""Refresh the market data files from FRED: bond-var update."""

import argparse
import io
import os
import urllib.request
from pathlib import Path

import pandas as pd

from .curve import FRED_SPREADS, FRED_TENORS, MAX_GAP_DAYS

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="


def download(series) -> str:
    with urllib.request.urlopen(URL + ",".join(series), timeout=60) as response:
        return response.read().decode("utf-8")


def _parse(source, series) -> pd.DataFrame:
    table = pd.read_csv(source, index_col=0, na_values=["."])
    if table.index.name != "observation_date" or not set(series) <= set(table.columns):
        raise ValueError("not a FRED file with the expected series")
    table.index = pd.to_datetime(table.index, format="%Y-%m-%d")
    table = table[list(series)].astype(float)
    if table.dropna().empty:
        raise ValueError("no complete days of data")
    return table


def merge(old, new) -> pd.DataFrame:
    """Add new days and apply revisions, without ever dropping an existing value.

    FRED only serves the latest three years of spreads, so `old` can hold days
    that can no longer be downloaded. Days before the start of `old` are ignored.
    """
    return new.loc[old.index.min() :].combine_first(old)[old.columns]


def update_file(path, series) -> str:
    """Refresh one file and describe what changed."""
    path = Path(path)
    new = _parse(io.StringIO(download(series)), series)
    if path.exists():
        old = _parse(path, series)
        merged = merge(old, new)
        before = old.reindex(merged.index)
        revised = int((before.notna() & (before != merged)).sum().sum())
        added = len(merged.dropna()) - len(old.dropna())
    else:
        merged, revised, added = new, 0, len(new.dropna())

    if not path.exists() or not merged.equals(old):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write a complete copy first, so that a failure cannot damage the existing file.
        temporary = path.with_name(path.name + ".tmp")
        merged.to_csv(temporary, date_format="%Y-%m-%d", lineterminator="\n")
        os.replace(temporary, path)

    days = merged.dropna().index
    text = f"new days: {added}, revised values: {revised}, "
    text += f"now {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}"
    gaps = days.to_series().diff().dt.days
    if path.exists() and gaps.max() > MAX_GAP_DAYS:
        text += f"\n  Warning: gap before {gaps.idxmax():%Y-%m-%d}. Only later days are used for VaR."
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bond-var update", description=__doc__)
    parser.add_argument("--yields", default="data/treasury_par_yields.csv", help="file to refresh")
    parser.add_argument("--spreads", default="data/ice_bofa_oas.csv", help="file to refresh")
    parser.add_argument("--no-spreads", action="store_true", help="refresh Treasury yields only")
    args = parser.parse_args(argv)

    jobs = [("Treasury yields", args.yields, FRED_TENORS)]
    if not args.no_spreads:
        jobs.append(("Credit spreads", args.spreads, FRED_SPREADS))
    failed = False
    for name, path, series in jobs:
        try:
            print(f"{name} ({path}): {update_file(path, series)}")
        except (OSError, ValueError) as error:
            failed = True
            print(f"{name} ({path}): not updated, {error}")
    if not args.no_spreads:
        print("Credit spreads are licensed by ICE for your own use. Do not publish that file.")
    if failed:
        raise SystemExit(1)
