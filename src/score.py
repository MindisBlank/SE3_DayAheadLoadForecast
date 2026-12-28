"""Score every published forecast against what actually happened.

Rebuilt from scratch on every run from the files in forecasts/, so the scores can always
be reproduced and a crashed run never leaves a half-written table. What is scored is the
forecast that stood when the day began. One that a later run replaced before then is kept
in forecasts/superseded/ and is not scored; the `replaces` column says when that happened.

Two references are scored alongside the model:
    seasonal naive   same hour last week. A floor: it says whether the model does anything.
    Svenska kraftnat their own published day-ahead forecast for SE3, from data/tso_forecast_se3.csv
                     (see fetch.py --tso). This is the benchmark that means something.

A day gets TSO figures only if the TSO forecast covers every one of its hours; a partial
day would compare the two over different hours. Days without it are scored as before, so
the TSO columns are simply blank for anything predating the archive.

Outputs:
    scores/hourly.csv   one row per forecast hour with an actual value
    scores/daily.csv    one row per fully-observed target day: MAE/MAPE model vs baseline vs TSO
    docs/data.json      what the GitHub Pages chart reads
Prints overall and rolling 7-day MAE.
"""
import json
from pathlib import Path

import pandas as pd

from features import load_hourly, read_tso_archive

ROOT = Path(__file__).resolve().parent.parent
FCST_DIR = ROOT / "forecasts"
SCORE_DIR = ROOT / "scores"
DOCS_DIR = ROOT / "docs"
CHART_DAYS = 14


def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe records (NaN -> null)."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


def write_site_data(fc: pd.DataFrame, daily: pd.DataFrame) -> None:
    now = pd.Timestamp.now(tz="UTC")
    dates = sorted(fc.target_date.unique())[-(CHART_DAYS + 1):]   # last 14 days + tomorrow
    hourly = fc[fc.target_date.isin(dates)].reset_index()[
        ["time_utc", "target_date", "actual_mw", "forecast_mw", "p10_mw", "p90_mw", "baseline_mw",
         "tso_mw", "method", "model_version"]]

    summary = {"days_scored": int(len(daily)), "days_published": int(fc.target_date.nunique())}
    if len(daily):
        last7 = daily.tail(7)
        summary.update({
            "first_day": daily.date.iloc[0], "last_day": daily.date.iloc[-1],
            "mae_model_7d": round(float(last7.mae_model.mean()), 1),
            "mae_baseline_7d": round(float(last7.mae_baseline.mean()), 1),
            "mae_model_all": round(float(daily.mae_model.mean()), 1),
            "mae_baseline_all": round(float(daily.mae_baseline.mean()), 1),
            "fallback_days": int((daily.method != "model").sum()),
            "replaced_days": int(daily.replaces.notna().sum()),
            "current_version": str(fc.sort_values("target_date")["model_version"].iloc[-1]),
        })
        # Svenska kraftnat, over the days their forecast covers in full. Scored on the SAME
        # days as the model it is compared with, never on a different subset.
        tso = daily.dropna(subset=["mae_tso"])
        if len(tso):
            summary.update({
                "tso_days": int(len(tso)),
                "mae_tso_all": round(float(tso.mae_tso.mean()), 1),
                "mae_tso_7d": round(float(tso.tail(7).mae_tso.mean()), 1),
                "mape_tso_all": round(float(tso.mape_tso.mean()), 2),
                "bias_tso_all": round(float(tso.bias_tso.mean()), 1),
                # the model over exactly those days, so the two numbers are comparable
                "mae_model_vs_tso": round(float(tso.mae_model.mean()), 1),
                "mae_model_vs_tso_7d": round(float(tso.tail(7).mae_model.mean()), 1),
                "mape_model_vs_tso": round(float(tso.mape_model.mean()), 2),
            })
        # 80 % range: only days that published one (the range started after v2 went live)
        ranged = daily.dropna(subset=["range_coverage"])
        if len(ranged):
            summary.update({
                "range_days": int(len(ranged)),
                "range_first_day": ranged.date.iloc[0],
                "range_coverage_7d": round(float(ranged.tail(7).range_coverage.mean()), 1),
                "range_coverage_all": round(float(ranged.range_coverage.mean()), 1),
                "range_width_all": round(float(ranged.range_width.mean()), 0),
            })
        # Error per model version, so a version change is visible in the numbers
        summary["by_version"] = {
            v: {"days": int(len(g)), "mae_model": round(float(g.mae_model.mean()), 1),
                "mae_baseline": round(float(g.mae_baseline.mean()), 1),
                **({"mae_tso": round(float(g.mae_tso.mean()), 1),
                    "mae_model_vs_tso": round(float(g.dropna(subset=["mae_tso"]).mae_model.mean()), 1),
                    "tso_days": int(g.mae_tso.notna().sum())}
                   if g.mae_tso.notna().any() else {})}
            for v, g in daily.groupby("model_version")
        }

    log = FCST_DIR / "run_log.csv"
    runs = pd.read_csv(log).tail(15).iloc[::-1] if log.exists() else pd.DataFrame()

    DOCS_DIR.mkdir(exist_ok=True)
    payload = {
        "updated_utc": now.strftime("%Y-%m-%dT%H:%MZ"),
        "summary": summary,
        "hourly": _records(hourly),
        "daily": _records(daily),
        "runs": _records(runs),
    }
    (DOCS_DIR / "data.json").write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote {DOCS_DIR / 'data.json'}")


def main() -> None:
    files = sorted(f for f in FCST_DIR.glob("*.csv") if f.name != "run_log.csv")
    if not files:
        print("No forecasts published yet.")
        return
    fc = pd.concat(
        pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc").assign(target_date=f.stem)
        for f in files
    )
    # Older files predate these columns: v1 model or baseline, timing unknown
    if "model_version" not in fc:
        fc["model_version"] = pd.NA
    fc["model_version"] = fc["model_version"].fillna(fc["method"].map({"model": "v1", "baseline": "baseline"}))
    if "before_gate_closure" not in fc:
        fc["before_gate_closure"] = pd.NA
    if "replaces" not in fc:                # replacing began with v5
        fc["replaces"] = pd.NA
    for c in ("p10_mw", "p90_mw"):          # the 80 % range started later than the forecasts
        if c not in fc:
            fc[c] = float("nan")

    actual = load_hourly()
    fc["actual_mw"] = actual.reindex(fc.index)
    fc["tso_mw"] = read_tso_archive().reindex(fc.index)
    fc["err_model"] = fc["forecast_mw"] - fc["actual_mw"]
    fc["err_baseline"] = fc["baseline_mw"] - fc["actual_mw"]
    fc["err_tso"] = fc["tso_mw"] - fc["actual_mw"]

    SCORE_DIR.mkdir(exist_ok=True)
    hourly = fc.dropna(subset=["actual_mw"])
    hourly.to_csv(SCORE_DIR / "hourly.csv")

    # A day counts only once every one of its hours has an actual value
    complete = fc.groupby("target_date")["actual_mw"].apply(lambda s: s.notna().all())
    days = [d for d, ok in complete.items() if ok]

    rows = []
    for d in days:
        x = fc[fc.target_date == d]
        rows.append({
            "date": d,
            "method": x["method"].iloc[0],
            "model_version": x["model_version"].iloc[0],
            "before_gate_closure": x["before_gate_closure"].iloc[0],
            "hours": len(x),
            "mae_model": x.err_model.abs().mean(),
            "mae_baseline": x.err_baseline.abs().mean(),
            "mape_model": (x.err_model.abs() / x.actual_mw).mean() * 100,
            "mape_baseline": (x.err_baseline.abs() / x.actual_mw).mean() * 100,
            "bias_model": x.err_model.mean(),
            # TSO columns only when their forecast covers the whole day, so the two are
            # never compared over different hours
            "mae_tso": x.err_tso.abs().mean() if x.tso_mw.notna().all() else float("nan"),
            "mape_tso": ((x.err_tso.abs() / x.actual_mw).mean() * 100
                         if x.tso_mw.notna().all() else float("nan")),
            "bias_tso": x.err_tso.mean() if x.tso_mw.notna().all() else float("nan"),
            # share of hours inside the published 80 % range (NaN if the day had no range)
            "range_coverage": (((x.actual_mw >= x.p10_mw) & (x.actual_mw <= x.p90_mw)).mean() * 100
                               if x.p10_mw.notna().all() else float("nan")),
            "range_width": (x.p90_mw - x.p10_mw).mean() if x.p10_mw.notna().all() else float("nan"),
            "replaces": x["replaces"].iloc[0],
        })
    cols = ["date", "method", "model_version", "before_gate_closure", "hours", "mae_model", "mae_baseline",
            "mae_tso", "mape_model", "mape_baseline", "mape_tso", "bias_model", "bias_tso",
            "range_coverage", "range_width", "replaces"]
    daily = pd.DataFrame(rows, columns=cols).round(2)
    daily.to_csv(SCORE_DIR / "daily.csv", index=False)

    write_site_data(fc, daily)

    if not days:
        print(f"{len(files)} forecast(s) published; none fully observed yet.")
        return
    h = hourly[hourly.target_date.isin(days)]
    last7 = h[h.target_date.isin(days[-7:])]
    print(f"Scored {len(days)} day(s): {days[0]} -> {days[-1]}")
    print(f"  all days   MAE model {h.err_model.abs().mean():6.1f} MW | baseline {h.err_baseline.abs().mean():6.1f} MW")
    print(f"  last 7     MAE model {last7.err_model.abs().mean():6.1f} MW | baseline {last7.err_baseline.abs().mean():6.1f} MW")
    print(f"  fallbacks  {(daily.method != 'model').sum()} of {len(daily)} day(s)")
    td = daily.dropna(subset=["mae_tso"])
    if len(td):
        gap = td.mae_model.mean() - td.mae_tso.mean()
        print(f"  vs TSO     {len(td)} day(s)  model {td.mae_model.mean():6.1f} MW | "
              f"Svenska kraftnat {td.mae_tso.mean():6.1f} MW  "
              f"({gap:+.1f} MW, {gap / td.mae_tso.mean() * 100:+.1f} %)")
    rd = daily.dropna(subset=["range_coverage"])
    if len(rd):
        print(f"  80% range  {len(rd)} day(s)  coverage {rd.range_coverage.mean():.1f} % (target 80)  "
              f"mean width {rd.range_width.mean():.0f} MW")
    for v, g in daily.groupby("model_version"):
        print(f"  {v:9s}  {len(g)} day(s)  MAE model {g.mae_model.mean():6.1f} | baseline {g.mae_baseline.mean():6.1f}")


if __name__ == "__main__":
    main()
