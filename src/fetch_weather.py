"""Fetch temperature from SMHI Open Data (no token needed) and cache it to data/.

Modes:
    python src/fetch_weather.py                       # refresh observed history: Stockholm + regional stations
    python src/fetch_weather.py --forecast            # archive the Stockholm SNOW1g forecast (v1 input)
    python src/fetch_weather.py --regional-forecast   # archive the 9-city SNOW1g forecasts (v2 input)
    python src/fetch_weather.py --relookup            # re-pick the regional stations, then fetch them

Observations: metobs parameter 1 = air temperature, timestamps in UTC. Two periods are stitched:
    corrected-archive  quality-controlled, up to ~3 months ago
    latest-months      the last ~4 months, not yet fully controlled
Output: data/temp_obs_<station>.csv  (time_utc, temp_c, quality)
        data/wx_<variable>_<station>.csv  for the extra weather variables (--extra)

Regional stations: for each city in REGIONAL, the nearest active station that reports
HOURLY (at least 90 % of hours over the last year) is chosen once and saved to
data/regional_stations.csv. Later runs reuse that list, so the inputs never change
silently. Use --relookup to choose again.

Forecasts: SMHI does not keep old forecasts, so every one we use is archived.
    data/smhi_forecast/<referenceTime>.json            Stockholm, raw response (v1)
    data/smhi_forecast_regional/<fetched-UTC>.json     9 cities, temperature + wind, cloud,
                                                       humidity and rain (v2/v3); named by
                                                       FETCH time, so an archived forecast is
                                                       never dated after it was used
"""
import argparse
import io
import json
import math
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REGIONAL_META = DATA_DIR / "regional_stations.csv"
REGIONAL_FCST_DIR = DATA_DIR / "smhi_forecast_regional"

# Stockholm-Observatoriekullen A (v1 model input)
STATIONS = {"98230": "Stockholm"}
LON, LAT = 18.0549, 59.3417  # Observatoriekullen: forecast at the same spot as the observations

# SE3 population centres and rough weights (share of SE3 population, rounded).
REGIONAL = {
    "Stockholm": (59.33, 18.07, 0.38),
    "Göteborg":  (57.71, 11.97, 0.20),
    "Uppsala":   (59.86, 17.64, 0.08),
    "Linköping": (58.41, 15.62, 0.08),   # Östergötland (Linköping + Norrköping)
    "Örebro":    (59.27, 15.21, 0.06),
    "Västerås":  (59.61, 16.55, 0.06),
    "Jönköping": (57.78, 14.16, 0.06),
    "Karlstad":  (59.40, 13.50, 0.05),
    "Gävle":     (60.67, 17.14, 0.03),   # northern edge of SE3, colder
}

# Fetched like any other station, and forecast with them, but NOT averaged into temp_c.
# Each becomes its own "this station minus the mainland" feature instead. The weight is
# carried for bookkeeping only; nothing multiplies by it while in_composite is 0.
# Visby was picked by src/station_scout.py: 22 % of what it says in winter cannot be
# reconstructed from the other nine, against 14 % for the most distinctive of them.
# Borlänge rides along at 8 % so the ablation prices both in one run.
GAP_STATIONS = {
    "Visby":    (57.63, 18.29, 0.014),
    "Borlänge": (60.49, 15.42, 0.013),
}
MIN_HOURLY_SHARE = 0.90   # a regional station must report at least this share of hours
MAX_CANDIDATES = 6        # stations tried per city, nearest first
MAX_EXTRA_KM = 60         # an extra-weather station further away than this is not that city

STATION_LIST_URL = "https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/{param}.json"
OBS_URL = ("https://opendata-download-metobs.smhi.se/api/version/1.0/"
           "parameter/{param}/station/{station}/period/{period}/data.csv")
PARAM_LIST_URL = "https://opendata-download-metobs.smhi.se/api/version/1.0.json"

# Extra weather for the "does more than temperature help?" experiment. SMHI parameter ids;
# the fetch prints each parameter's official title so they can be checked on first run.
EXTRA_PARAMS = {"4": "wind", "6": "humidity", "7": "precip", "16": "cloud"}
EXTRA_CITIES = 4        # only the biggest cities, to keep the repo small (~74 % of the weight)
FCST_URL = ("https://opendata-download-metfcst.smhi.se/api/category/snow1g/version/1/"
            "geotype/point/lon/{lon}/lat/{lat}/data.json")


def get(url: str, retries: int = 3) -> requests.Response:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if status == 404:        # "this station has no such data": permanent, don't retry
                raise
            if attempt == retries:
                raise
            print(f"  attempt {attempt} failed ({e}); retrying")
            time.sleep(5 * attempt)


# ------------------------------------------------------------------ observations
VALUE_NAMES = {"1": "Lufttemperatur", "4": "Vindhastighet", "6": "Relativ Luftfuktighet",
               "7": "Nederbördsmängd", "16": "Total molnmängd"}


def parse_obs_csv(text: str, param: str = "1") -> pd.DataFrame:
    """SMHI CSVs start with station metadata; the table begins at the 'Datum;Tid (UTC)' row.
    Column layout varies by parameter (some files carry two measurements), so the value
    column is found by NAME and its quality flag is the column right after it."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Datum;Tid"))
    header = [h.strip() for h in lines[start].split(";")]
    print(f"  station: {lines[1].split(';')[0]}")

    want = VALUE_NAMES.get(param, "")
    col = next((i for i, h in enumerate(header) if h.lower().startswith(want.lower()) and want), 2)
    keep = [0, 1, col, col + 1 if col + 1 < len(header) else col]
    rows = []
    for l in lines[start + 1:]:
        if not l.strip():
            continue
        f = l.split(";")
        if len(f) <= max(keep) or not f[0][:4].isdigit():
            continue
        rows.append([f[i] for i in keep])
    df = pd.DataFrame(rows, columns=["date", "time", "value", "quality"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["time_utc"] = pd.to_datetime(df["date"] + " " + df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time_utc", "value"])
    return df.set_index("time_utc")[["value", "quality"]]


def fetch_obs(station: str, since: str, param: str = "1") -> pd.DataFrame:
    parts = []
    for period in ["corrected-archive", "latest-months"]:
        print(f"Fetching station {station}, parameter {param}, {period}")
        try:
            r = get(OBS_URL.format(param=param, station=station, period=period))
        except Exception as e:      # a parameter may exist in only one of the two periods
            print(f"  {period} not available ({str(e)[:60]})")
            continue
        r.encoding = "utf-8"
        parts.append(parse_obs_csv(r.text, param))
    if not parts:
        raise RuntimeError(f"station {station} has no data for parameter {param}")
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="last")].sort_index()   # overlap: keep the newer pull
    df = df[df.index >= pd.Timestamp(since, tz="UTC")]

    steps = df.index.to_series().diff().value_counts().head(3)
    print(f"  {len(df)} rows, {df.index.min()} -> {df.index.max()}")
    print(f"  time steps: {dict(steps)}")
    print(f"  quality flags: {df['quality'].value_counts().to_dict()}")
    print(f"  min/mean/max: {df.value.min():.1f} / {df.value.mean():.1f} / {df.value.max():.1f}")
    return df


def hourly_share(df: pd.DataFrame, days: int = 365) -> float:
    """Share of hours in the last `days` days that have a reading."""
    if df.empty:
        return 0.0
    end = df.index.max()
    recent = df[df.index > end - pd.Timedelta(days=days)]
    return recent.index.floor("h").nunique() / (days * 24)


def candidate_stations(lat: float, lon: float, since: str, param: str = "1") -> list[dict]:
    """Active stations REPORTING THIS PARAMETER whose record reaches back to `since`,
    nearest first. Each parameter has its own station list: most automatic stations
    measure temperature and wind, while cloud cover is observed at far fewer."""
    stations = get(STATION_LIST_URL.format(param=param)).json()["station"]
    t_since = pd.Timestamp(since, tz="UTC").value // 10**6   # SMHI uses epoch ms
    recent = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)).value // 10**6
    out = []
    for st in stations:
        if not st.get("active") or st.get("from", 0) > t_since:
            continue
        if st.get("to", 0) and st["to"] < recent:    # stopped reporting this parameter
            continue
        dy = (st["latitude"] - lat) * 111
        dx = (st["longitude"] - lon) * 111 * math.cos(math.radians(lat))
        out.append({"id": str(st["id"]), "station": st["name"], "km": round(math.hypot(dx, dy), 1),
                    "lat": st["latitude"], "lon": st["longitude"]})
    return sorted(out, key=lambda s: s["km"])


def lookup_regional(since: str) -> pd.DataFrame:
    """Pick, per city, the nearest station that really reports hourly. Saves the list."""
    rows = []
    previous = {}
    if REGIONAL_META.exists():      # keep in_composite across a re-lookup
        old = pd.read_csv(REGIONAL_META, dtype={"id": str})
        if "in_composite" in old.columns:
            previous = dict(zip(old.city, old.in_composite.fillna(1).astype(int)))
    for city, (lat, lon, w) in {**REGIONAL, **GAP_STATIONS}.items():
        chosen = None
        for st in candidate_stations(lat, lon, since)[:MAX_CANDIDATES]:
            print(f"{city}: trying {st['station']} (id {st['id']}, {st['km']} km)")
            try:
                df = fetch_obs(st["id"], since)
            except Exception as e:
                print(f"  failed: {e}")
                continue
            share = hourly_share(df)
            if share < MIN_HOURLY_SHARE:
                print(f"  rejected: only {share:.0%} of hours reported over the last year\n")
                continue
            write_obs(df, DATA_DIR / f"temp_obs_{st['id']}.csv", "temp_c")
            in_comp = previous.get(city, 0 if city in GAP_STATIONS else 1)
            chosen = {"city": city, "weight": w, **st, "in_composite": in_comp}
            print(f"  accepted ({share:.0%} hourly)\n")
            break
        if chosen:
            rows.append(chosen)
        else:
            print(f"{city}: NO hourly station found within {MAX_CANDIDATES} candidates - left out\n")
    meta = pd.DataFrame(rows)
    meta.to_csv(REGIONAL_META, index=False)
    n_comp = int(meta["in_composite"].sum()) if len(meta) else 0
    print(f"Saved {REGIONAL_META}  ({len(meta)} stations, {n_comp} in the composite)")
    return meta


def add_missing_stations(since: str) -> None:
    """Look up only the cities not already in the station list, and append them.

    Deliberately not --relookup. That re-picks every city, and if SMHI availability has
    shifted since, a city can quietly move to a different station whose file then starts at
    `since` with no history behind it. Nine working stations are not worth re-rolling to add
    two new ones.
    """
    if not REGIONAL_META.exists():
        raise SystemExit("No station list yet; run --relookup first.")
    meta = pd.read_csv(REGIONAL_META, dtype={"id": str})
    if "in_composite" not in meta.columns:
        meta["in_composite"] = 1
    have = set(meta.city)
    wanted = {**REGIONAL, **GAP_STATIONS}
    todo = {c: v for c, v in wanted.items() if c not in have}
    if not todo:
        print("Station list already has every city; nothing to add.")
        return

    rows = []
    for city, (lat, lon, w) in todo.items():
        print(f"{city}: looking up")
        for st in candidate_stations(lat, lon, since)[:MAX_CANDIDATES]:
            print(f"  trying {st['station']} (id {st['id']}, {st['km']} km)")
            try:
                df = fetch_obs(st["id"], since)
            except Exception as e:
                print(f"    failed: {e}")
                continue
            share = hourly_share(df)
            if share < MIN_HOURLY_SHARE:
                print(f"    rejected: only {share:.0%} hourly")
                continue
            write_obs(df, DATA_DIR / f"temp_obs_{st['id']}.csv", "temp_c")
            rows.append({"city": city, "weight": w, **st,
                         "in_composite": 0 if city in GAP_STATIONS else 1})
            print(f"    accepted ({share:.0%} hourly)")
            break
        else:
            print(f"  NO hourly station found for {city}")
        print()

    if not rows:
        print("Nothing added.")
        return
    out = pd.concat([meta, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(REGIONAL_META, index=False)
    added = ", ".join(f"{r['city']} ({'composite' if r['in_composite'] else 'gap feature'})"
                      for r in rows)
    print(f"Added: {added}")
    print(f"Saved {REGIONAL_META}  ({len(out)} stations, "
          f"{int(out['in_composite'].sum())} in the composite)")


def refresh_regional(since: str) -> None:
    """Re-download history for the saved regional stations (daily job)."""
    meta = pd.read_csv(REGIONAL_META, dtype={"id": str})
    for _, r in meta.iterrows():
        if r["id"] in STATIONS:      # Stockholm is already refreshed as the v1 station
            continue
        print(f"{r['city']}:")
        try:
            write_obs(fetch_obs(r["id"], since), DATA_DIR / f"temp_obs_{r['id']}.csv", "temp_c")
        except Exception as e:      # keep the old file; the forecast step checks coverage
            print(f"  FAILED ({e}); keeping the cached file")
        print()


# Plausible ranges; values outside are dropped, after clean_extra() has read the cloud code
EXTRA_LIMITS = {"wind": (0, 60), "humidity": (0, 100), "precip": (0, 100), "cloud": (0, 100)}

# SMHI reports total cloud cover in percent, plus one code: 113 means the sky is obscured,
# so the meter found no cloud base (fog, heavy precipitation, blowing snow). It is an
# approved reading, not a missing one.
CLOUD_OBSCURED = 113

# SNOW1g field -> our name. Cloud is reported in octas (0-8) and converted to percent,
# so the forecast matches the observed scale the model was trained on.
FORECAST_VARS = {"air_temperature": "temp", "wind_speed": "wind", "relative_humidity": "humidity",
                 "precipitation_amount_mean_deterministic": "precip", "cloud_area_fraction": "cloud"}


def clean_extra(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, int]:
    """Usable readings of one extra variable, and how many out-of-range ones were dropped.

    An obscured sky counts as 100 % cloud. It used to be dropped with the impossible values,
    which blanked Goteborg (Vinga A) for as long as the fog lasted. Goteborg is 27 % of the
    cloud weight, so SE3 cloud went blank with it, and v4 fell back to v2 on four days in
    December 2026 with nothing wrong at SMHI.
    """
    if name == "cloud":
        df = df.assign(value=df["value"].mask(df["value"] == CLOUD_OBSCURED, 100))
    ok = df["value"].between(*EXTRA_LIMITS[name])
    return df[ok], int((~ok).sum())


def fetch_extra(since: str) -> None:
    """Observed wind / humidity / precipitation / cloud cover near the biggest cities.

    Not every station reports every variable: cloud cover in particular is a manual
    observation that automatic stations do not make. So for each city and variable the
    nearest station that actually has it is used, and which one is recorded in
    data/wx_stations.csv. One file per city and variable: data/wx_<name>_<station>.csv."""
    titles = {p["key"]: f"{p['title']} ({p.get('summary', '')})"
              for p in get(PARAM_LIST_URL).json()["resource"]}
    meta = pd.read_csv(REGIONAL_META, dtype={"id": str}).nlargest(EXTRA_CITIES, "weight")
    print("Cities: " + ", ".join(f"{c} ({w:.0%})" for c, w in zip(meta.city, meta.weight)))
    found = []
    for param, name in EXTRA_PARAMS.items():
        print(f"\n=== {name}: SMHI parameter {param} = {titles.get(param, 'UNKNOWN - check this!')}")
        for _, city in meta.iterrows():
            for st in candidate_stations(city["lat"], city["lon"], since, param)[:MAX_CANDIDATES]:
                if st["km"] > MAX_EXTRA_KM:
                    print(f"  {city['city']}: nearest station with {name} is {st['km']} km away - too far")
                    break
                try:
                    df = fetch_obs(st["id"], since, param=param)
                except Exception as e:
                    print(f"  {city['city']}: {st['station']} has no parameter {param} ({str(e)[:50]})")
                    continue
                df, n_bad = clean_extra(df, name)
                share = hourly_share(df)
                if share < 0.8:
                    print(f"  {city['city']}: {st['station']} only {share:.0%} hourly - trying next")
                    continue
                write_obs(df, DATA_DIR / f"wx_{name}_{st['id']}.csv", name)
                found.append({"city": city["city"], "variable": name, "weight": city["weight"],
                              "id": st["id"], "station": st["station"], "km": st["km"]})
                print(f"  {city['city']}: {st['station']} ({st['km']} km, {share:.0%} hourly"
                      + (f", {n_bad} out-of-range values dropped" if n_bad else "") + ")")
                break
            else:
                print(f"  {city['city']}: NO station within {MAX_CANDIDATES} candidates has {name}")
    out = DATA_DIR / "wx_stations.csv"
    pd.DataFrame(found).to_csv(out, index=False)
    print(f"\nSaved {out}")
    cov = pd.DataFrame(found).groupby("variable")["weight"].sum() if found else pd.Series(dtype=float)
    print("Population weight covered per variable: " +
          ", ".join(f"{v} {w:.0%}" for v, w in cov.items()))


def write_obs(df: pd.DataFrame, path: Path, column: str) -> None:
    """Merge an observation download into its cached file. Never shrinks it.

    The daily refresh used to write whatever it had just downloaded straight over the file.
    fetch_obs tolerates one missing SMHI period, so on a day when the corrected archive was
    unavailable it returned the last few months alone and that slice replaced three and a
    half years. That is what happened to Goteborg's cloud series on 5 Dec 2026: 984 kB of
    history became 91 kB in one run, and because one missing city drops the weighted series
    below its coverage threshold, every cloud hour before 29 July 2026 silently became NaN.

    Newest value wins where the two overlap, because SMHI corrects recent observations, the
    same rule the load fetch uses. A download that is somehow empty leaves the file alone.
    """
    new = df.rename(columns={"value": column})[[column]]
    if new.empty:
        print(f"  nothing returned; keeping {path.name} as it is")
        return
    if path.exists():
        old = pd.read_csv(path, parse_dates=["time_utc"], index_col="time_utc")
        idx = pd.DatetimeIndex(old.index)
        old.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        before = len(old)
        merged = pd.concat([old[[column]], new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        if len(merged) < before:
            raise SystemExit(f"{path.name}: merge would drop rows ({before} -> {len(merged)}); "
                             "refusing to write")
        grew = len(merged) - before
        print(f"  {before} rows + {len(new)} fetched -> {len(merged)} ({grew:+d})")
    else:
        merged = new.sort_index()
        print(f"  new file, {len(merged)} rows")
    merged.index.name = "time_utc"
    merged.to_csv(path)


def refresh_extra(since: str) -> None:
    """Re-download the extra weather history for the stations already chosen (daily job)."""
    meta = pd.read_csv(DATA_DIR / "wx_stations.csv", dtype={"id": str})
    param_of = {v: k for k, v in EXTRA_PARAMS.items()}
    for _, r in meta.iterrows():
        print(f"{r['city']} {r['variable']}:")
        try:
            df = fetch_obs(r["id"], since, param=param_of[r["variable"]])
        except Exception as e:
            print(f"  FAILED ({e}); keeping the cached file")
            continue
        df, _ = clean_extra(df, r["variable"])
        write_obs(df, DATA_DIR / f"wx_{r['variable']}_{r['id']}.csv", r["variable"])
        print()


# ------------------------------------------------------------------ forecasts
def parse_forecast_vars(payload: dict) -> dict:
    """All model-relevant variables from one SNOW1g response: {name: hourly Series}."""
    times = [pd.Timestamp(e["time"]) for e in payload["timeSeries"]]
    out = {}
    for field, name in FORECAST_VARS.items():
        vals = [e["data"].get(field) for e in payload["timeSeries"]]
        s = pd.Series(vals, index=pd.DatetimeIndex(times), dtype=float).sort_index()
        s.index = s.index.tz_convert("UTC")
        s = s.where(s != 9999)
        if name == "cloud" and s.notna().any() and s.max() <= 8:     # octas -> percent
            s = s / 8 * 100
        out[name] = s
    return out


def parse_forecast(payload: dict) -> pd.Series:
    """SNOW1g: timeSeries[i].time and timeSeries[i].data.air_temperature. 9999 = missing."""
    rows = {pd.Timestamp(e["time"]): e["data"].get("air_temperature") for e in payload["timeSeries"]}
    s = pd.Series(rows, name="temp_c", dtype=float).sort_index()
    s.index = s.index.tz_convert("UTC")
    return s.where(s != 9999)


def fetch_forecast() -> tuple[Path, dict]:
    """Stockholm SNOW1g forecast, archived raw (v1 model input)."""
    r = get(FCST_URL.format(lon=LON, lat=LAT))
    payload = r.json()
    issued = payload.get("referenceTime") or payload.get("approvedTime") or pd.Timestamp.now(tz="UTC").isoformat()
    stamp = pd.Timestamp(issued).tz_convert("UTC").strftime("%Y%m%dT%H%MZ")
    out_dir = DATA_DIR / "smhi_forecast"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stamp}.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    temps = parse_forecast(payload)
    print(f"Forecast issued {issued}: {len(temps)} steps, {temps.index.min()} -> {temps.index.max()}")
    print(f"Saved {out}")
    return out, payload


def _forecast_point(city: str, meta: pd.DataFrame) -> tuple[float, float]:
    """Forecast at the observing station when its coordinates are known, else at the city."""
    row = meta[meta.city == city]
    if len(row) and {"lat", "lon"} <= set(meta.columns) and pd.notna(row.iloc[0].get("lat")):
        return float(row.iloc[0]["lat"]), float(row.iloc[0]["lon"])
    lat, lon, _ = REGIONAL[city]
    return lat, lon


def fetch_regional_forecast(now: pd.Timestamp | None = None) -> tuple[Path | None, pd.DataFrame]:
    """Fetch SNOW1g for every regional city; archive a compact bundle of all five variables.
    Cities that fail are simply missing; the caller checks weight coverage."""
    now = now or pd.Timestamp.now(tz="UTC")
    meta = pd.read_csv(REGIONAL_META, dtype={"id": str})
    bundle = {"fetched_utc": now.strftime("%Y-%m-%dT%H:%MZ"), "cities": {}}
    cols = {v: {} for v in FORECAST_VARS.values()}
    for city in meta.city:
        lat, lon = _forecast_point(city, meta)
        try:
            payload = get(FCST_URL.format(lon=round(lon, 4), lat=round(lat, 4))).json()
            series = parse_forecast_vars(payload)
        except Exception as e:
            print(f"  {city}: forecast FAILED ({e})")
            continue
        for name, s in series.items():
            cols[name][city] = s
        bundle["cities"][city] = {
            "referenceTime": payload.get("referenceTime"), "lat": lat, "lon": lon,
            "vars": {name: {t.strftime("%Y-%m-%dT%H:%MZ"): (None if pd.isna(v) else round(float(v), 2))
                            for t, v in s.items()} for name, s in series.items()},
        }
        print(f"  {city}: {len(series['temp'])} steps, issued {payload.get('referenceTime')}")
    if not cols["temp"]:
        return None, {}
    REGIONAL_FCST_DIR.mkdir(parents=True, exist_ok=True)
    out = REGIONAL_FCST_DIR / f"{now:%Y%m%dT%H%MZ}.json"
    out.write_text(json.dumps(bundle), encoding="utf-8")
    print(f"Saved {out}  ({len(cols['temp'])} of {len(meta)} cities, {len(cols)} variables)")
    return out, {k: pd.DataFrame(v) for k, v in cols.items() if v}


def load_regional_forecast(path: Path) -> dict:
    """Archived bundle -> {variable: DataFrame of city columns}. Bundles written before the
    extra variables existed hold temperature only, under the old "series" key."""
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    cols = {}
    for city, c in bundle["cities"].items():
        per_var = c.get("vars") or {"temp": c.get("series", {})}
        for name, series in per_var.items():
            s = pd.Series(series, dtype=float)
            s.index = pd.to_datetime(s.index, utc=True)
            cols.setdefault(name, {})[city] = s.sort_index()
    return {k: pd.DataFrame(v) for k, v in cols.items()}


# ------------------------------------------------------------------ CLI
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--forecast", action="store_true", help="archive the Stockholm SNOW1g forecast")
    p.add_argument("--regional-forecast", action="store_true", help="archive the 9-city SNOW1g forecasts")
    p.add_argument("--relookup", action="store_true", help="re-pick ALL regional stations (hourly only)")
    p.add_argument("--add-stations", action="store_true",
                   help="look up only cities missing from the station list, and append them")
    p.add_argument("--extra", action="store_true", help="observed wind/cloud/humidity/rain history")
    p.add_argument("--regional", action="store_true", help="alias of --relookup when no station list exists yet")
    p.add_argument("--since", default="2023-01-01")
    a = p.parse_args()
    DATA_DIR.mkdir(exist_ok=True)

    if a.forecast:
        fetch_forecast()
        return
    if a.regional_forecast:
        fetch_regional_forecast()
        return
    if a.extra:
        fetch_extra(a.since)
        return
    if a.add_stations:
        add_missing_stations(a.since)
        return
    if a.relookup or (a.regional and not REGIONAL_META.exists()):
        lookup_regional(a.since)
        return

    # Default (daily job): Stockholm history, then the saved regional stations
    for station in STATIONS:
        df = fetch_obs(station, a.since).rename(columns={"value": "temp_c"})
        out = DATA_DIR / f"temp_obs_{station}.csv"
        df.to_csv(out)
        print(f"Saved {out}\n")
    if REGIONAL_META.exists():
        refresh_regional(a.since)
    if (DATA_DIR / "wx_stations.csv").exists():
        refresh_extra(a.since)
    else:
        print("No regional station list yet - run: python src/fetch_weather.py --relookup")


if __name__ == "__main__":
    main()
