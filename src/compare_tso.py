"""Svenska kraftnät's official day-ahead load forecast for SE3, scored next to ours.

    python src/compare_tso.py --live        # the PUBLISHED forecasts in forecasts/ (the real test)
    python src/compare_tso.py               # the backtest year 2025-09-01 -> 2026-09-01
    python src/compare_tso.py --test-start 2024-09-01 --test-end 2025-09-01

Why both modes. The backtest mode compares against a model run that used observed
temperature as if it were a perfect forecast, so our column is optimistic and the
comparison is unfair in our favour. The --live mode scores the files in forecasts/, which
were published before the outcome was known, so it is the honest comparison and the only
one worth quoting.

Why the TSO is the benchmark that matters: the seasonal-naive baseline says whether the
model does anything at all, which is a floor, not a standard. Svenska kraftnät forecasts
this exact zone operationally, so their error is the bar. Both are reported; neither
replaces the other.

One caveat the --live mode prints for you. Most of our forecasts were issued after the
day-ahead gate closure, and the TSO publishes before it, so on those days we held fresher
SMHI weather than they did. That flatters us. The run records `before_gate_closure`, so the
mode reports the fair subset separately.

Needs ENTSOE_API_TOKEN in .env. Backtest mode also needs the backtest file for the period
(run `python src/model.py` first).
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

from baseline import metrics
from features import load_hourly, to_hourly

ROOT = Path(__file__).resolve().parent.parent
FCST_DIR = ROOT / "forecasts"


def fetch_tso_forecast(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    load_dotenv()
    client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_TOKEN"])
    chunks, t = [], start
    while t < end:
        t_end = min(t + pd.DateOffset(years=1), end)
        print(f"Fetching TSO forecast {t:%Y-%m-%d} -> {t_end:%Y-%m-%d}")
        df = client.query_load_forecast("SE_3", start=t, end=t_end)
        chunks.append(df.iloc[:, 0])
        t = t_end
    s = pd.concat(chunks)
    s.index = s.index.tz_convert("UTC")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return to_hourly(s)  # same 15-min -> hourly rule as the actual load


def published_forecasts() -> pd.DataFrame:
    """Every forecast we published, one row per hour, with the baseline we published too."""
    rows = []
    for f in sorted(FCST_DIR.glob("*.csv")):
        if f.name == "run_log.csv":
            continue
        d = pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc")
        d["target_date"] = f.stem
        rows.append(d)
    if not rows:
        raise SystemExit("No published forecasts in forecasts/.")
    return pd.concat(rows).sort_index()


def live() -> None:
    fc = published_forecasts()
    load = load_hourly()
    fc["actual_mw"] = load.reindex(fc.index)
    tso = fetch_tso_forecast(fc.index.min().floor("D"),
                             fc.index.max().ceil("D") + pd.Timedelta(days=1))
    fc["tso_mw"] = tso.reindex(fc.index)

    scored = fc.dropna(subset=["actual_mw", "forecast_mw"])
    both = scored.dropna(subset=["tso_mw"])
    print(f"\nPublished hours scored: {len(scored)}")
    print(f"Of those, hours the TSO also forecast: {len(both)}"
          f" ({len(both) / max(len(scored), 1) * 100:.0f} %)\n")

    def table(df, title):
        if df.empty:
            print(f"{title}: no hours\n")
            return
        y = df["actual_mw"]
        days = df.target_date.nunique()
        print(f"{title}  ({len(df)} h over {days} days)")
        for name, col in [("Seasonal naive (last week)", "baseline_mw"),
                          ("Svenska kraftnat (TSO)", "tso_mw"),
                          ("This model", "forecast_mw")]:
            if col not in df:
                continue
            m = metrics(y, df[col])
            print(f"  {name:28s} MAE {m['MAE_MW']:6.1f} MW   MAPE {m['MAPE_%']:5.2f} %"
                  f"   bias {m['bias_MW']:+7.1f} MW")
        if "tso_mw" in df:
            gap = (df.forecast_mw - y).abs().mean() - (df.tso_mw - y).abs().mean()
            verdict = "better than" if gap < 0 else "worse than"
            print(f"  -> this model is {abs(gap):.1f} MW {verdict} the TSO\n")

    table(both, "ALL published hours")

    # The fair subset: issued before gate closure, so no information advantage over the TSO.
    if "before_gate_closure" in both:
        ontime = both[both.before_gate_closure.astype(str).str.lower() == "true"]
        table(ontime, "FAIR SUBSET: issued before gate closure")
        print("The all-hours block flatters this model: most of its forecasts were issued after\n"
              "gate closure, holding fresher SMHI weather than the TSO had. The fair subset is\n"
              "the comparable one, and it is small.\n")

    if "model_version" in both:
        print("By model version (all published hours):")
        for v, g in both.groupby("model_version"):
            y = g["actual_mw"]
            mm, mt = (g.forecast_mw - y).abs().mean(), (g.tso_mw - y).abs().mean()
            print(f"  {str(v):9s} {g.target_date.nunique():3d} d   model {mm:6.1f} MW   "
                  f"TSO {mt:6.1f} MW   gap {mm - mt:+6.1f} MW")

    out = ROOT / "backtest" / "compare_tso_live.csv"
    out.parent.mkdir(exist_ok=True)
    both.to_csv(out)
    print(f"\nSaved {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true",
                   help="score the published forecasts in forecasts/ (the honest comparison)")
    p.add_argument("--test-start", default="2025-09-01")
    p.add_argument("--test-end", default="2026-09-01")
    a = p.parse_args()
    if a.live:
        live()
        return
    t0, t1 = pd.Timestamp(a.test_start, tz="UTC"), pd.Timestamp(a.test_end, tz="UTC")

    bt_file = ROOT / "backtest" / f"backtest_{t0:%Y%m%d}_{t1:%Y%m%d}.csv"
    if not bt_file.exists():
        raise SystemExit(f"{bt_file} missing - run: python src/model.py --test-start {a.test_start} --test-end {a.test_end}")
    bt = pd.read_csv(bt_file, parse_dates=["time_utc"], index_col="time_utc")

    tso = fetch_tso_forecast(t0, t1)
    bt["tso_mw"] = tso.reindex(bt.index)
    both = bt.dropna()
    print(f"\nHours compared: {len(both)} of {len(bt)} (hours where the TSO forecast exists)\n")

    y = both["actual_mw"]
    for name, col in [("Seasonal naive (last week)", "baseline_mw"),
                      ("Svenska kraftnat (TSO)", "tso_mw"),
                      ("Model (backtest*)", "model_mw")]:
        m = metrics(y, both[col])
        print(f"{name:24s} MAE {m['MAE_MW']:6.1f} MW   MAPE {m['MAPE_%']:5.2f} %   bias {m['bias_MW']:+6.1f} MW")
    print("\n* observed temperature used as a perfect forecast, so optimistic")

    month = y.index.tz_convert(None).to_period("M")
    print("\nMAE by month (MW):")
    print(pd.DataFrame({
        "baseline": (both.baseline_mw - y).abs().groupby(month).mean(),
        "tso": (both.tso_mw - y).abs().groupby(month).mean(),
        "model": (both.model_mw - y).abs().groupby(month).mean(),
    }).round(0).to_string())


if __name__ == "__main__":
    main()
