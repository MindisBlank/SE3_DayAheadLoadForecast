"""Fetch SE3 data from ENTSO-E and cache it to data/.

Usage (from the repo root):
    python src/fetch.py                                   # smoke test: last 7 days
    python src/fetch.py --start 2023-01-01 --end 2026-09-01   # history
    python src/fetch.py --update                          # daily job: extend data/load_se3_all.csv
    python src/fetch.py --tso                             # daily job: Svenska kraftnat's own forecast
    python src/fetch.py --tso --start 2026-09-18 --end 2026-12-01   # one-off backfill

Two different series:

ACTUAL LOAD (--update) is what happened. It is re-fetched for the last 3 days every run
because ENTSO-E revises recent values, and the newest value always wins.

THE TSO FORECAST (--tso) is Svenska kraftnat's own day-ahead forecast, kept so the project
can be scored against the operator rather than only against a naive baseline. Here the
merge rule is the opposite: the FIRST value seen for an hour wins and is never overwritten.
If ENTSO-E later revises a forecast, absorbing the revision would quietly improve the
benchmark's score after the fact, which is exactly what this project refuses to do with its
own forecasts. The archive is therefore a record of what the TSO was saying when we looked.

Note on timing: the Transparency Regulation requires the day-ahead load forecast to be
published by 18:00 Brussels time on the day before delivery, and the daily job runs in the
morning, so tomorrow's TSO figure usually is not there yet when we look. That is fine. The
window reaches back several days, so the next run picks it up, and scoring only ever looks
at days that have already finished.

Output: timestamps in UTC, native resolution for load (resampling is a later, documented
step); the TSO forecast is stored hourly, by the same rule the actual load uses.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

ZONE = "SE_3"  # EIC 10Y1001A1001A46L
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TSO_FILE = DATA_DIR / "tso_forecast_se3.csv"
TSO_LOOKBACK_DAYS = 10   # re-ask for recent days, in case a day was missing when we last looked


def fetch_load(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    load_dotenv()
    token = os.environ.get("ENTSOE_API_TOKEN")
    if not token:
        raise SystemExit("ENTSOE_API_TOKEN not set (put it in .env in the repo root)")
    client = EntsoePandasClient(api_key=token)

    # ENTSO-E allows max one year per request, so pull year by year.
    chunks = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.DateOffset(years=1), end)
        print(f"Fetching {chunk_start:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}")
        df = client.query_load(ZONE, start=chunk_start, end=chunk_end)
        chunks.append(df["Actual Load"])
        chunk_start = chunk_end

    load = pd.concat(chunks)
    load.index = load.index.tz_convert("UTC")  # UTC everywhere, convert at the edges only
    load = load[~load.index.duplicated(keep="first")].sort_index()
    load.name = "load_mw"
    load.index.name = "time_utc"
    return load


def fetch_tso_forecast(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Svenska kraftnat's published day-ahead total load forecast for SE3, hourly."""
    from features import to_hourly    # local import: features does not import fetch

    load_dotenv()
    token = os.environ.get("ENTSOE_API_TOKEN")
    if not token:
        raise SystemExit("ENTSOE_API_TOKEN not set (put it in .env in the repo root)")
    client = EntsoePandasClient(api_key=token)

    chunks, chunk_start = [], start
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.DateOffset(years=1), end)
        print(f"Fetching TSO forecast {chunk_start:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}")
        df = client.query_load_forecast(ZONE, start=chunk_start, end=chunk_end)
        chunks.append(df.iloc[:, 0] if isinstance(df, pd.DataFrame) else df)
        chunk_start = chunk_end

    s = pd.concat(chunks)
    s.index = s.index.tz_convert("UTC")
    s = s[~s.index.duplicated(keep="first")].sort_index()
    s = to_hourly(s)                      # same 15-min -> hourly rule as the actual load
    s.name, s.index.name = "tso_mw", "time_utc"
    return s


def update_tso(start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> None:
    """Extend data/tso_forecast_se3.csv. First value seen for an hour wins (see module docstring)."""
    from features import read_tso_archive   # local import: features does not import fetch

    existing = read_tso_archive()

    # Each end defaults independently, so `--tso --start 2026-09-18` works without an --end
    now = pd.Timestamp.now(tz="UTC")
    if start is None:
        start = now.floor("D") - pd.Timedelta(days=TSO_LOOKBACK_DAYS)
    if end is None:
        end = now.floor("D") + pd.Timedelta(days=2)      # tomorrow too, if it is published yet
    if start >= end:
        raise SystemExit(f"--start {start:%Y-%m-%d} is not before --end {end:%Y-%m-%d}")
    new = fetch_tso_forecast(start, end)

    # concat existing FIRST and keep="first", so an hour we already recorded is never replaced
    merged = pd.concat([existing, new])
    merged = merged[~merged.index.duplicated(keep="first")].sort_index()
    merged.name, merged.index.name = "tso_mw", "time_utc"

    added = len(merged) - len(existing)
    if merged.empty:
        # Writing an empty file would leave a stub that says "we have an archive" when we
        # do not, so leave the directory as it is and let the next run try again.
        print("\nTSO forecast: nothing returned for this window; wrote nothing")
        return
    DATA_DIR.mkdir(exist_ok=True)
    merged.to_csv(TSO_FILE)
    print(f"\nTSO forecast: {added} new hour(s), {len(merged)} total "
          f"({merged.index.min()} -> {merged.index.max()})")
    print(f"Saved {TSO_FILE}")


def report(load: pd.Series) -> None:
    """Print what the data looks like, so problems are seen, not assumed away."""
    steps = load.index.to_series().diff().value_counts()
    print(f"\nRows: {len(load)}  |  {load.index.min()} -> {load.index.max()}")
    print("Time steps found (count):")
    print(steps.to_string())
    print(f"Missing values: {load.isna().sum()}")
    print(f"Min / mean / max MW: {load.min():.0f} / {load.mean():.0f} / {load.max():.0f}")


def update() -> None:
    """Merge every cached load file, fetch from 3 days before the last value up to now,
    and write the result to one master file. Re-fetching a few days also picks up
    late corrections that ENTSO-E publishes after the first release."""
    from features import load_raw  # local import: features does not import fetch

    try:
        existing = load_raw()
        start = existing.index.max().floor("D") - pd.Timedelta(days=3)
    except SystemExit:
        existing = pd.Series(dtype=float, name="load_mw")
        start = pd.Timestamp("2023-01-01", tz="UTC")
    end = pd.Timestamp.now(tz="UTC").ceil("h")

    new = fetch_load(start, end)
    report(new)
    merged = pd.concat([existing, new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.name, merged.index.name = "load_mw", "time_utc"

    out = DATA_DIR / "load_se3_all.csv"
    merged.to_csv(out)
    print(f"\nSaved {out}  ({merged.index.min()} -> {merged.index.max()})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", help="YYYY-MM-DD (UTC)")
    p.add_argument("--end", help="YYYY-MM-DD (UTC)")
    p.add_argument("--update", action="store_true", help="extend data/load_se3_all.csv up to now")
    p.add_argument("--tso", action="store_true",
                   help="extend data/tso_forecast_se3.csv with Svenska kraftnat's day-ahead forecast")
    args = p.parse_args()

    if args.tso:
        update_tso(pd.Timestamp(args.start, tz="UTC") if args.start else None,
                   pd.Timestamp(args.end, tz="UTC") if args.end else None)
        return
    if args.update:
        update()
        return

    end = pd.Timestamp(args.end, tz="UTC") if args.end else pd.Timestamp.now(tz="UTC").floor("D")
    start = pd.Timestamp(args.start, tz="UTC") if args.start else end - pd.Timedelta(days=7)

    load = fetch_load(start, end)
    report(load)

    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / f"load_se3_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    load.to_csv(out)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
