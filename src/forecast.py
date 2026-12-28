"""Publish tomorrow's hourly SE3 load forecast to forecasts/<date>.csv.

Run several times a day by GitHub Actions, before the outcome is known.
"Tomorrow" is the next calendar day in Swedish local time (23, 24 or 25 hours).

Fallback chain (every run logs which path it took in forecasts/run_log.csv):
  1. v5 model - v4, moved by a quarter of its own mean error since midnight (model.MORNING).
                Needs load up to 07:00 today, so a run from about 11:00 Swedish time, and a
                v4 or v5 forecast published for today to measure the error of.
  2. v4 model - v2 plus wind / cloud / humidity / rain, plus how long a run of days off
                this day sits in and where in it. No bias correction: the filter v3 shipped
                cost 14 MW of MAE over 74 live days and is switched off (model.BIAS_FILTER)
  3. v2 model - LightGBM on population-weighted temperature over 11 SE3 cities,
                using fresh SMHI forecasts (or the newest archived bundle that still
                covers tomorrow). Needs >= 80 % of the regional weight for every hour.
  4. v1 model - LightGBM on Stockholm temperature only (the original model)
  5. baseline - same hour last week, if no usable weather forecast or the 48 h lag is stale
  6. skipped  - not even last week's load is available; nothing is published

Each forecast records `model_version` and `before_gate_closure` (issued before 12:00
Swedish time on the day before, when the day-ahead market closes). Model forecasts also
carry an 80 % range: p10_mw and p90_mw (quantile models, see model.py).

A later run may replace a forecast, under rules that leave no room for picking winners:
  - only with a version higher up the chain, never with a second try at the same one
  - only before the day it covers has begun, since the target is always tomorrow
  - a model forecast issued before gate closure is never replaced by one issued after it;
    a baseline always may be
The file it replaces is kept unchanged in forecasts/superseded/, and the new file, the run
log and the Pages site all say what was replaced. Any other re-run logs "exists".

Usage:
    python src/forecast.py
    python src/forecast.py --dry-run              # print, write nothing
    python src/forecast.py --dry-run --now 2026-09-22T08:15Z   # test as of a past moment
"""
import argparse
import json
import shutil
from datetime import timedelta
from pathlib import Path

import pandas as pd

from features import (LOCAL_TZ, MIN_COVERAGE, DATA_DIR, add_run_shape, add_weather_features,
                      calendar_features,
                      extra_weather, extra_weather_weights, load_hourly, make_features,
                      regional_obs_hourly, temp_hourly, weighted_from, weighted_temperature)
from fetch_weather import (REGIONAL_FCST_DIR, fetch_forecast, fetch_regional_forecast,
                           load_regional_forecast, parse_forecast)
from model import (BIAS_FILTER, FEATURES, MORNING, VERSIONS, bias_shift, feature_list,
                   fit_predict_all, morning_shift, required)

ROOT = Path(__file__).resolve().parent.parent
FCST_DIR = ROOT / "forecasts"
SUPERSEDED_DIR = FCST_DIR / "superseded"     # a subfolder, so scoring never picks it up
WEATHER_ARCHIVE = DATA_DIR / "smhi_forecast"
LOG = FCST_DIR / "run_log.csv"

V4 = VERSIONS["regional+weather+runshape"]
V5 = VERSIONS["regional+weather+runshape+morning"]
RANK = ["baseline", *VERSIONS.values()]      # weakest first: baseline, v1, ... v5


# ------------------------------------------------------------------ time helpers
def target_hours(now: pd.Timestamp) -> tuple[str, pd.DatetimeIndex]:
    """UTC hours of tomorrow's local calendar day (handles the DST 23/25 h days).

    `date() + timedelta(days=1)` steps one CALENDAR day. Adding pd.Timedelta(days=1) to a
    tz-aware timestamp instead adds an absolute 24 hours, which is not the same thing on the
    autumn changeover: that local day has 25 hours, so midnight + 24 h is still the same
    date, and the job spends the day re-publishing today. That cost one silently missing
    forecast on 25 Oct 2026, and would have cost one every autumn.
    """
    tomorrow = now.tz_convert(LOCAL_TZ).date() + timedelta(days=1)
    start = pd.Timestamp(tomorrow, tz=LOCAL_TZ)
    end = pd.Timestamp(tomorrow + timedelta(days=1), tz=LOCAL_TZ)
    idx = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")
    return str(tomorrow), idx


def gate_closure(target_date: str) -> pd.Timestamp:
    """Day-ahead market gate closure: 12:00 Swedish time (CET/CEST) on the day before."""
    d = pd.Timestamp(target_date).date() - timedelta(days=1)
    return pd.Timestamp(f"{d} 12:00", tz=LOCAL_TZ).tz_convert("UTC")


def _stamp(name: str) -> pd.Timestamp:
    return pd.Timestamp(name.replace("Z", ""), tz="UTC")


def _hourly(df):
    return df.resample("1h").mean().interpolate(limit=6, limit_area="inside")


# ------------------------------------------------------------------ weather
def regional_weather(hours: pd.DatetimeIndex, now: pd.Timestamp, live: bool):
    """(hourly DataFrame per city, source) covering `hours` with enough weight, or (None, reason).
    Also returns the freshest bundle it saw, so v1 can borrow its Stockholm column."""
    def covered(fc: dict) -> bool:
        if not fc or "temp" not in fc or fc["temp"].empty:
            return False
        cov = weighted_temperature(_hourly(fc["temp"]))[1].reindex(hours).fillna(0)
        return bool((cov >= MIN_COVERAGE).all())

    seen = None
    if live:
        try:
            _, fc = fetch_regional_forecast(now)
            seen = fc
            if covered(fc):
                return fc, f"smhi regional {len(fc['temp'].columns)} cities (fresh)", seen
            print("Fresh regional forecast does not cover enough weight for every target hour")
        except Exception as e:  # network, HTTP error, changed format ...
            print(f"Regional forecast fetch failed: {e}")

    for f in sorted(REGIONAL_FCST_DIR.glob("*.json"), reverse=True):
        if _stamp(f.stem) > now:        # never use a forecast fetched after `now`
            continue
        fc = load_regional_forecast(f)
        seen = fc if seen is None else seen
        if covered(fc):
            return fc, f"smhi regional {len(fc['temp'].columns)} cities (archive {f.stem})", seen
        break
    return None, "no regional forecast covers tomorrow", seen


def stockholm_weather(hours, now, live, regional_seen=None):
    """Stockholm-only forecast for v1: fresh, else the regional bundle's Stockholm column, else archive."""
    def covers(s):
        return _hourly(s).reindex(hours).notna().all()

    if live:
        try:
            _, payload = fetch_forecast()
            s = parse_forecast(payload)
            if covers(s):
                return s, f"smhi stockholm {payload.get('referenceTime')}"
        except Exception as e:
            print(f"Stockholm forecast fetch failed: {e}")
    seen_temp = (regional_seen or {}).get("temp")
    if seen_temp is not None and "Stockholm" in seen_temp and covers(seen_temp["Stockholm"]):
        return seen_temp["Stockholm"], "smhi stockholm (from regional bundle)"
    for f in sorted(WEATHER_ARCHIVE.glob("*.json"), reverse=True):
        if _stamp(f.stem) > now:
            continue
        s = parse_forecast(json.loads(f.read_text(encoding="utf-8")))
        if covers(s):
            return s, f"smhi stockholm (archive {f.stem})"
        break
    return None, "no Stockholm forecast covers tomorrow"


def live_weather(fc: dict, now: pd.Timestamp) -> pd.DataFrame | None:
    """Observed extra weather up to `now`, continued by the SMHI forecast, weighted the same
    way the training data is. None when the extra weather has never been fetched."""
    weights = extra_weather_weights()
    if not weights:
        return None
    obs = extra_weather()
    obs = obs[obs.index < now] if not obs.empty else obs
    out = {}
    for var, w in weights.items():
        cols = [c for c in fc.get(var, pd.DataFrame()).columns if c in w]
        fc_w = weighted_from(_hourly(fc[var][cols]), {c: w[c] for c in cols}) if cols else None
        o = obs[var] if var in obs else None
        out[var] = o.combine_first(fc_w) if o is not None and fc_w is not None else (fc_w if o is None else o)
    return pd.DataFrame({k: v for k, v in out.items() if v is not None})


def describe_gaps(X: pd.DataFrame, feats: list) -> str:
    """Which features the target day lacks, and for which hours.

    The observation files keep filling in after the run, so the log is the only lasting
    record of what was missing when the forecast was made."""
    parts = [f"{c} absent" for c in feats if c not in X.columns]
    for c in (c for c in feats if c in X.columns):
        blank = X.index[X[c].isna()]
        if len(blank):
            parts.append(f"{c} blank for {len(blank)} of {len(X)} h "
                         f"({blank.min():%Y-%m-%d %H:%M} to {blank.max():%Y-%m-%d %H:%M} UTC)")
    return " and ".join(parts)


# ------------------------------------------------------------------ replacing a forecast
def standing_forecast(path: Path, now: pd.Timestamp) -> dict | None:
    """The forecast already published for this day, or None. One issued after `now` is
    ignored, which only happens when --now replays a past moment."""
    if not path.exists():
        return None
    row = pd.read_csv(path, nrows=1).iloc[0]
    if pd.Timestamp(row["issued_utc"]) > now:
        return None
    return {"version": str(row["model_version"]), "issued": str(row["issued_utc"]),
            "on_time": str(row["before_gate_closure"]) == "True"}


def why_keep(old: dict, new_version: str, on_time: bool) -> str | None:
    """Why the published forecast stays, or None if `new_version` may replace it."""
    if RANK.index(new_version) <= RANK.index(old["version"]):
        return f"nothing better than {old['version']} available"
    if old["version"] != "baseline" and old["on_time"] and not on_time:
        return "issued before gate closure, so a later one may not replace it"
    return None


def uncorrected(d: pd.DataFrame) -> pd.Series:
    """A published forecast with every shift applied to it added back: the model's own word.
    Each correction must be sized on that. Sized on corrected forecasts, it would chase its
    own tail."""
    raw = d["forecast_mw"]
    for c in ("bias_shift_mw", "morning_shift_mw"):
        if c in d:
            raw = raw + d[c].fillna(0.0)
    return raw


def morning_error(load: pd.Series, now: pd.Timestamp) -> tuple[float | None, str]:
    """v4's mean error (forecast - actual) from midnight to 07:00 today, or (None, reason).

    Only a v4 or v5 forecast for today counts. The correction was measured on v4's own error;
    what v2 got wrong this morning says little about what v4 will get wrong tomorrow."""
    today = now.tz_convert(LOCAL_TZ).date()
    hours = pd.date_range(pd.Timestamp(today, tz=LOCAL_TZ),
                          pd.Timestamp(f"{today} {MORNING['until_hour']:02d}:00", tz=LOCAL_TZ),
                          freq="h", inclusive="left").tz_convert("UTC")
    f = FCST_DIR / f"{today}.csv"
    if not f.exists():
        return None, "no forecast was published for today"
    d = pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc")
    version = str(d["model_version"].iloc[0]) if "model_version" in d else "v1"
    if version not in (V4, V5):
        return None, f"today's forecast is {version}, so v4's error this morning is unknown"
    actual = load.reindex(hours)
    if actual.isna().any():
        return None, f"load since midnight is not in yet, it ends {load.index.max():%Y-%m-%d %H:%M} UTC"
    return float((uncorrected(d).reindex(hours) - actual).mean()), ""


def recent_daily_errors(load: pd.Series) -> pd.Series:
    """Mean daily error of the UNCORRECTED model, per published day that is fully observed.
    Read from the forecasts themselves, so it does not depend on whether score.py has run yet.

    Any shift already applied is added back first, see uncorrected(). That matters: the filter
    is meant to estimate the model's own bias. With damping 0.5, fed its own corrected
    forecasts, it would settle at a third of the bias instead of the half the sweep measured."""
    rows = {}
    for f in sorted(FCST_DIR.glob("*.csv")):
        if f.name == "run_log.csv":
            continue
        d = pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc")
        if "method" in d and str(d["method"].iloc[0]) != "model":
            continue
        actual = load.reindex(d.index)
        if actual.isna().any():            # day not finished (or not settled) yet
            continue
        rows[pd.Timestamp(f.stem).date()] = float((uncorrected(d) - actual).mean())
    return pd.Series(rows, dtype=float).sort_index()


# ------------------------------------------------------------------ run log
def log_run(row: dict, dry: bool) -> None:
    """Append one row. Rewrites the file so that new columns never corrupt older rows."""
    print("RUN:", row)
    if dry:
        return
    FCST_DIR.mkdir(exist_ok=True)
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(LOG, index=False)


# ------------------------------------------------------------------ main
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--now", help="pretend it is this UTC time (only with --dry-run)")
    a = p.parse_args()
    if a.now and not a.dry_run:
        raise SystemExit("--now is only allowed with --dry-run: a live forecast must be made live.")

    now = pd.Timestamp(a.now) if a.now else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    live = not a.now
    date, hours = target_hours(now)
    out = FCST_DIR / f"{date}.csv"
    on_time = bool(now < gate_closure(date))
    run = {"run_utc": now.strftime("%Y-%m-%dT%H:%MZ"), "target_date": date}

    if now >= hours[0]:
        raise SystemExit(f"{date} has already begun; a forecast for it would not be a forecast")

    # Only use data that existed at `now` (matters for --now tests; a no-op live)
    load = load_hourly()
    load = load[load.index < now]
    morning, no_morning = morning_error(load, now)

    # Already published? Stop here unless this run could end up with something better.
    standing = standing_forecast(out, now)
    if standing and not a.dry_run:
        keep = why_keep(standing, V4 if morning is None else V5, on_time)
        if keep:
            why = f"; v5 not possible: {no_morning}" if standing["version"] == V4 and no_morning else ""
            log_run({**run, "method": "exists",
                     "note": f"{out.name} already published ({standing['version']}, issued "
                             f"{standing['issued']}); {keep}{why}"}, a.dry_run)
            return
    baseline = load.shift(168, freq="h").reindex(hours)
    if baseline.isna().any():
        log_run({**run, "method": "skipped", "model_version": "none", "before_gate_closure": on_time,
                 "note": f"load data ends {load.index.max()}; even last week's values are missing"}, a.dry_run)
        return
    lag48 = load.shift(48, freq="h").reindex(hours)
    lag48_ok = bool(lag48.notna().all())

    notes, rng, version, weather_src, temp_used = [], None, None, "none", None

    if not lag48_ok:
        # Name the hours, not just the end of the series: a truncated tail and an interior
        # hole both land here, and the note is the only record of which it was.
        gaps = lag48[lag48.isna()].index - pd.Timedelta(hours=48)
        notes.append(f"load data stale: {len(gaps)} of {len(hours)} target hours lack their "
                     f"48 h lag ({gaps.min():%Y-%m-%d %H:%M} to {gaps.max():%Y-%m-%d %H:%M} UTC); "
                     f"load ends {load.index.max()}")
    else:
        # ---- 1. v2: regional temperature
        regional_seen = None
        try:
            obs = regional_obs_hourly()
            obs = obs[obs.index < now]
            fc, src, regional_seen = regional_weather(hours, now, live)
            if fc is None:
                notes.append(f"v2 skipped: {src}")
            else:
                temps = obs.combine_first(_hourly(fc["temp"]))  # observed where known, forecast after
                temp, _ = weighted_temperature(temps)
                X = make_features(load, temp, hours)
                if X[["temp_c", "temp_24h_mean"]].isna().any().any():
                    notes.append("v2 skipped: regional temperature has gaps in the target day")
                else:
                    train_df = make_features(load, weighted_temperature(obs)[0], load.index)
                    # v4: the extra weather if it covers every target hour, plus the
                    # break-shape calendar pair, which is pure calendar and never missing.
                    # Without the weather this falls back to v2, as before: v2 + run_shape
                    # is a combination nothing has measured, so it is not one to invent live.
                    wx_live = live_weather(fc, now)
                    Xw = add_weather_features(X.copy(), wx_live) if wx_live is not None else X
                    train_w = add_weather_features(train_df.copy())
                    Xw, train_w = add_run_shape(Xw), add_run_shape(train_w)
                    feats = feature_list(train_w)
                    use_v4 = (wx_live is not None and set(feats) <= set(Xw.columns)
                              and not Xw[feats].isna().any().any())
                    if use_v4:
                        X, train_df, version = Xw, train_w, VERSIONS["regional+weather+runshape"]
                    else:
                        if wx_live is not None:
                            notes.append(f"v4 skipped: {describe_gaps(Xw, feats)}")
                        elif extra_weather_weights():
                            notes.append("v4 skipped: extra weather not available")
                        feats, version = FEATURES, VERSIONS["regional"]
                    rng = fit_predict_all(train_df, X, feats)
                    weather_src, temp_used = src, X["temp_c"]
                    notes.append(f"trained on {len(train_df.dropna(subset=required(feats)))} h "
                                 f"on {len(feats)} features")
        except (SystemExit, Exception) as e:   # no station list, bad file, ...: fall back, never crash
            notes.append(f"v2 skipped: {type(e).__name__}: {e}")

        # ---- 2. v1: Stockholm temperature
        if rng is None:
            s, src = stockholm_weather(hours, now, live, regional_seen)
            if s is None:
                notes.append(f"v1 skipped: {src}")
            else:
                t_obs = temp_hourly()
                t_obs = t_obs[t_obs.index < now]
                X = make_features(load, t_obs.combine_first(_hourly(s)), hours)
                if X[["temp_c", "temp_24h_mean"]].isna().any().any():
                    notes.append("v1 skipped: Stockholm temperature has gaps in the target day")
                else:
                    train_df = make_features(load, t_obs, load.index)
                    rng = fit_predict_all(train_df, X, FEATURES)
                    version, weather_src, temp_used = VERSIONS["stockholm"], src, X["temp_c"]
                    notes.append(f"trained on {len(train_df.dropna(subset=required(FEATURES)))} h")

    # ---- bias correction (v4 only)
    shift = 0.0
    if rng is not None and version == V4:
        day_off = bool(calendar_features(hours)[["is_holiday", "is_eve", "is_bridge"]].to_numpy().any())
        if BIAS_FILTER["skip_days_off"] and day_off:
            notes.append("bias shift not applied: holiday/eve/bridge day")
        else:
            errs = recent_daily_errors(load)
            shift = bias_shift(errs)
            notes.append(f"bias shift {shift:+.0f} MW from {len(errs)} scored day(s)")
            for c in ("forecast_mw", "p10_mw", "p90_mw"):
                rng[c] = rng[c] - shift

    # ---- v5: move v4 by a fraction of its own error this morning
    moved = 0.0
    if rng is not None and version == V4:
        if morning is None:
            notes.append(f"v5 skipped: {no_morning}")
        else:
            moved, version = morning_shift(morning), V5
            notes.append(f"morning shift {-moved:+.0f} MW: v4 ran {morning:+.0f} MW off since midnight")
            for c in ("forecast_mw", "p10_mw", "p90_mw"):
                rng[c] = rng[c] - moved

    # ---- 3. baseline
    method = "model" if rng is not None else "baseline"
    if rng is None:   # baseline has no range: last week's value comes with no uncertainty estimate
        rng = pd.DataFrame({"forecast_mw": baseline, "p10_mw": float("nan"), "p90_mw": float("nan")}, index=hours)
        version = "baseline"

    # ---- does it earn the place of what is already published?
    replaces = ""
    if standing:
        keep = why_keep(standing, version, on_time)
        if keep and not a.dry_run:
            log_run({**run, "method": "exists",
                     "note": "; ".join([f"{out.name} already published ({standing['version']}, issued "
                                        f"{standing['issued']}); {keep}: this run reached {version}"]
                                       + notes)}, a.dry_run)
            return
        replaces = f"{standing['version']} issued {standing['issued']}"
        print(f"{'Would keep' if keep else 'Replaces'} {replaces}{': ' + keep if keep else ''}")
        if not keep:
            notes.insert(0, f"replaced {replaces}")

    result = pd.DataFrame({
        "forecast_mw": rng["forecast_mw"].round(1),
        "p10_mw": rng["p10_mw"].round(1),
        "p90_mw": rng["p90_mw"].round(1),
        "baseline_mw": baseline.round(1),
        "temp_fc_c": (temp_used.round(1) if temp_used is not None else float("nan")),
        "method": method,
        "model_version": version,
        "bias_shift_mw": round(shift, 1),
        "morning_shift_mw": round(moved, 1),
        "issued_utc": run["run_utc"],
        "before_gate_closure": on_time,
        "replaces": replaces,
        "weather": weather_src,
    }, index=hours.rename("time_utc"))

    print(result[["forecast_mw", "p10_mw", "p90_mw", "baseline_mw", "temp_fc_c"]].to_string())
    print(f"\n{date}: {len(hours)} h, {method} {version}, weather={weather_src}, "
          f"{'before' if on_time else 'AFTER'} gate closure ({gate_closure(date):%H:%M} UTC)")
    if not a.dry_run:
        FCST_DIR.mkdir(exist_ok=True)
        if standing:             # keep the old file first, so no crash can lose it
            SUPERSEDED_DIR.mkdir(exist_ok=True)
            stamp = standing["issued"].replace("-", "").replace(":", "")
            shutil.copyfile(out, SUPERSEDED_DIR / f"{date}_issued_{stamp}.csv")
        result.to_csv(out)
        print(f"Saved {out}")
    log_run({**run, "method": method, "model_version": version, "before_gate_closure": on_time,
             "bias_shift_mw": round(shift, 1), "morning_shift_mw": round(moved, 1),
             "replaced": replaces,
             "note": "; ".join(notes + [f"weather: {weather_src}"])}, a.dry_run)


if __name__ == "__main__":
    main()
