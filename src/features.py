"""Turn cached raw pulls into one clean hourly feature table (index = UTC hour).

Data decisions (keep this list in sync with the README):
- All timestamps are UTC. Local Swedish time is derived ONLY for calendar features.
- ENTSO-E SE3 load is hourly until 2025-12-01 22:00 UTC and 15-minute from
  2025-12-01 23:00 UTC onward. Everything is resampled to hourly MEAN MW (= MWh
  per hour). An hour is kept only if fully covered; otherwise it becomes NaN.
- The newest SETTLE_HOURS (3) hours of load are ignored: ENTSO-E publishes them
  preliminary and they can be far too low until corrected.
- ENTSO-E load timestamps mark the START of the hour. SMHI temperature is an
  instantaneous reading AT the timestamp. Temperature at 12:00 is therefore paired
  with the load averaged over 12:00-13:00.
- Temperature gaps of up to 3 hours are linearly interpolated; longer gaps stay NaN.
- v2 temperature = population-weighted mean over the regional stations in
  data/regional_stations.csv. Each hour uses the stations that have a value, with the
  weights renormalised; an hour whose available weight is below MIN_COVERAGE is NaN.
- Holidays are computed in holidays_se() below (no external package).

Usage:
    python src/features.py            # build and summarise the table
    python src/features.py --check    # alignment sanity checks (regional temperature)
    python src/features.py --check --temp stockholm
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOCAL_TZ = "Europe/Stockholm"
MIN_COVERAGE = 0.8   # share of the regional weight that must be present for an hour to count


# ---------------------------------------------------------------- load
def load_raw(pattern: str = "load_se3_*.csv") -> pd.Series:
    files = sorted(DATA_DIR.glob(pattern))
    if not files:
        raise SystemExit(f"No files matching {pattern} in {DATA_DIR}")
    parts = [pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc")["load_mw"] for f in files]
    s = pd.concat(parts)
    return s[~s.index.duplicated(keep="last")].sort_index()


def to_hourly(s: pd.Series) -> pd.Series:
    # Minutes each reading covers = gap to the next reading. The LAST reading has no next one,
    # so it gets the previous gap (15 min in the 15-minute era), not a full hour; otherwise a
    # final hour with only 3 of its 4 quarter-hours would wrongly count as complete.
    step = s.index.to_series().diff().shift(-1).ffill().fillna(pd.Timedelta("1h"))
    covered = (step.dt.total_seconds() / 60).clip(upper=60).resample("1h").sum()
    hourly = s.resample("1h").mean()
    hourly[covered < 60] = float("nan")
    hourly.name = "load_mw"
    return hourly


SETTLE_HOURS = 3   # ENTSO-E's newest values are preliminary (seen: last 45 min ~28 % too low)


def load_hourly(settle_hours: int = SETTLE_HOURS) -> pd.Series:
    """Hourly load, minus the newest `settle_hours` hours, which are often still incomplete.
    Nothing needs them: the model's shortest lag is 48 h, and only finished days are scored.
    They come back once settled, because fetch.py --update re-fetches the last 3 days."""
    h = to_hourly(load_raw())
    h = h[h.notna().cumsum() > 0]                       # drop leading gaps, if any
    last = h.last_valid_index()
    return h[h.index <= last - pd.Timedelta(hours=settle_hours)] if last is not None else h


# ---------------------------------------------------------------- temperature
def temp_hourly(station: str = "98230") -> pd.Series:
    f = DATA_DIR / f"temp_obs_{station}.csv"
    if not f.exists():
        raise SystemExit(f"{f} missing - run: python src/fetch_weather.py")
    df = pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc")
    s = df["temp_c"].resample("1h").mean()  # also puts it on a strict hourly grid
    s = s.interpolate(limit=3, limit_area="inside")
    s.name = "temp_c"
    return s


def regional_meta() -> pd.DataFrame:
    """The regional station list. `in_composite` says whether a station is averaged into
    temp_c; files written before that column existed are read as all-in, so the composite
    is unchanged by the upgrade."""
    f = DATA_DIR / "regional_stations.csv"
    if not f.exists():
        raise SystemExit(f"{f} missing - run: python src/fetch_weather.py --relookup")
    meta = pd.read_csv(f, dtype={"id": str})
    if "in_composite" not in meta.columns:
        meta["in_composite"] = 1
    meta["in_composite"] = meta["in_composite"].fillna(1).astype(int)
    return meta


def regional_obs_hourly() -> pd.DataFrame:
    """Observed temperature per regional city on a strict hourly grid (one column per city)."""
    cols = {}
    for _, r in regional_meta().iterrows():
        f = DATA_DIR / f"temp_obs_{r['id']}.csv"
        if not f.exists():
            print(f"warning: {f.name} missing - {r['city']} left out")
            continue
        df = pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc")
        cols[r["city"]] = df["temp_c"].resample("1h").mean().interpolate(limit=3, limit_area="inside")
    return pd.DataFrame(cols)


def composite_cities() -> list:
    """Cities averaged into temp_c. Stations fetched for a gap feature are excluded, so
    adding one cannot move the composite or dilute its coverage test."""
    meta = regional_meta()
    return list(meta.loc[meta["in_composite"] == 1, "city"])


def weighted_temperature(temps: pd.DataFrame, min_coverage: float = MIN_COVERAGE) -> tuple[pd.Series, pd.Series]:
    """Population-weighted temperature over the composite city columns in `temps`.

    Returns (temperature, coverage). Coverage is the share of the total COMPOSITE weight
    that had a value that hour; hours below `min_coverage` get NaN temperature. Cities
    marked in_composite=0 are ignored here even if present in `temps`: they are fetched for
    their own feature, and letting them into the average is exactly what would destroy the
    information they were added for."""
    meta = regional_meta().set_index("city")
    w_all = meta.loc[meta["in_composite"] == 1, "weight"]
    temps = temps[[c for c in temps.columns if c in w_all.index]]
    w = w_all.reindex(temps.columns).fillna(0.0)
    have = temps.notna().astype(float) * w
    coverage = have.sum(axis=1) / w_all.sum()
    temp = (temps.fillna(0.0) * w).sum(axis=1) / have.sum(axis=1).replace(0.0, float("nan"))
    temp[coverage < min_coverage] = float("nan")
    temp.name = "temp_c"
    return temp, coverage


# Industrisemester: the Swedish industrial shutdown. Measured on this project's own load,
# ordinary weekdays against the surrounding nine weeks: week 28 is 2.8 % low, weeks 29 to 31
# are 9.2, 9.8 and 8.4 % low, and weeks 27 and 32 are normal. Roughly 800 MW for three
# weeks. The model has `doy`, so it can half-learn this, but the shutdown follows ISO weeks
# and those slide against the calendar by up to six days a year, which smears it.
INDUSTRISEMESTER_WEEKS = (28, 29, 30, 31)

# Deliberately absent: sportlov and höstlov. The same measurement found no trace of either
# (weeks 7, 8, 9 came out +3.5, +4.7, -2.4 %, week 44 at -0.3 %). School holidays do not
# shut down industry or heating, so there is nothing for a feature to find.


def _holiday_codes() -> dict:
    """A stable integer per named holiday, so the model can tell them apart.

    `is_holiday` is one bit covering days that behave nothing alike: Midsommardagen runs
    14 % below the surrounding weeks and Kristi himmelsfärd runs level with them, a spread
    of 22 points against 4.8 points of year-to-year noise within a single holiday. The code
    is assigned alphabetically, not by observed size: ordering them by their measured drop
    would be fitting the label to the test years.
    """
    pub, eves = holidays_se(range(2000, 2051))
    names = sorted({*pub.values(), *eves.values()})
    return {n: i + 1 for i, n in enumerate(names)}


def add_run_shape(df: pd.DataFrame) -> pd.DataFrame:
    """How long a run of days off this day sits in, and where in it (v4).

    `is_holiday` is one bit, and it says the same thing about a lone Thursday holiday and
    about day four of a five-day Christmas break, which do not look alike at all. Giving the
    model the length of the break and the position within it cut mean absolute error by
    7.3 MW over 604 test days, p = 0.0003, and cut error on days off from 383 to 309 MW.
    That is the only change since v3 that is distinguishable from luck: the smallest effect
    these two test years can confirm is about 4.8 MW, and everything else tried came in
    under it.

    Pure calendar, so it is known years ahead and can never be missing or late.
    """
    index = df.index
    local = index.tz_convert(LOCAL_TZ)
    days = pd.Index(local.date)
    pub, eves = holidays_se(range(local.year.min() - 1, local.year.max() + 2))
    base = calendar_features(index)
    bridge = {d for d, b in zip(days, base["is_bridge"].to_numpy()) if b}
    all_off = set(pub) | set(eves) | bridge

    def is_off(d):
        return d in all_off or d.weekday() >= 5

    span, pos = {}, {}
    for d in pd.unique(days):
        if not is_off(d):
            span[d], pos[d] = 0, 0
            continue
        start = end = d
        while is_off(start - timedelta(1)):
            start -= timedelta(1)
        while is_off(end + timedelta(1)):
            end += timedelta(1)
        span[d], pos[d] = (end - start).days + 1, (d - start).days
    df["cal_run_length"] = [span[d] for d in days]
    df["cal_run_position"] = [pos[d] for d in days]
    return df


def add_calendar_extra(df: pd.DataFrame) -> pd.DataFrame:
    """Every candidate calendar feature, for the ablation. The live model takes only the
    run-shape pair; holiday identity and industrisemester were measured at 2.2 and 1.4 MW,
    both under what the data can confirm, so they are tested here and not shipped."""
    index = df.index
    local = index.tz_convert(LOCAL_TZ)
    days = pd.Index(local.date)
    iso = local.isocalendar()
    week = np.asarray(iso.week if hasattr(iso, "week") else [d.isocalendar()[1] for d in days])

    df["cal_iso_week"] = week
    df["cal_industrisemester"] = np.isin(week, INDUSTRISEMESTER_WEEKS).astype(int)

    pub, eves = holidays_se(range(local.year.min() - 1, local.year.max() + 2))
    codes = _holiday_codes()
    named = {**pub, **eves}
    df["cal_holiday_id"] = [codes.get(named.get(d, ""), 0) for d in days]

    # How long a run of days off this day sits in, and where in it. A single Thursday
    # holiday and the fourth day of the Christmas break are both is_holiday=1 today.
    return add_run_shape(df)


def _slug(city: str) -> str:
    out = city.lower()
    for a, b in (("å", "a"), ("ä", "a"), ("ö", "o"), ("é", "e")):
        out = out.replace(a, b)
    return "".join(ch if ch.isalnum() else "_" for ch in out)


def add_gap_features(df: pd.DataFrame, temps: pd.DataFrame) -> pd.DataFrame:
    """One feature per non-composite station: that station minus the mainland composite.

    Why a gap and not another term in the average. Visby carries more information the nine
    existing stations lack than any of them carries against the others, 22 % in winter
    against 14 % for the best of them, because Gotland is an island and the Baltic holds
    heat into January while the mainland cools. But Gotland is 61k people out of 4.5
    million, so by population it would get 1.4 % of the average and shift it by about
    0.05 C. Averaging is what destroys the signal. The difference keeps it: several degrees
    in winter, and it says whether the sea is holding the zone mild.
    """
    spare = [c for c in temps.columns if c not in composite_cities()]
    if not spare:
        return df
    mainland, _ = weighted_temperature(temps)
    for city in spare:
        gap = (temps[city] - mainland).sort_index()
        df[f"tx_gap_{_slug(city)}"] = gap.reindex(df.index)
    return df


EXTRA_VARS = ["wind", "cloud", "humidity", "precip"]


def extra_weather_weights() -> dict:
    """{variable: {city: weight}} - which cities have each extra variable, and their weights."""
    meta_f = DATA_DIR / "wx_stations.csv"
    if not meta_f.exists():
        return {}
    meta = pd.read_csv(meta_f, dtype={"id": str})
    return {var: dict(zip(g.city, g.weight)) for var, g in meta.groupby("variable")}


def weighted_from(frame: pd.DataFrame, weights: dict, min_coverage: float = MIN_COVERAGE) -> pd.Series:
    """Weighted mean over the city columns present, renormalised; NaN below min_coverage."""
    w = pd.Series(weights).reindex(frame.columns).fillna(0.0)
    have = frame.notna().astype(float) * w
    coverage = have.sum(axis=1) / sum(weights.values())
    out = (frame.fillna(0.0) * w).sum(axis=1) / have.sum(axis=1).replace(0.0, float("nan"))
    return out.where(coverage >= min_coverage)


def extra_weather() -> pd.DataFrame:
    """Observed weighted series for the extra weather variables (whatever was fetched).

    Each variable may come from a different station per city (cloud cover, for instance, is
    only observed at some), so the station per city and variable is read from
    data/wx_stations.csv. Empty frame when `fetch_weather.py --extra` has never been run."""
    meta_f = DATA_DIR / "wx_stations.csv"
    if not meta_f.exists():
        return pd.DataFrame()
    meta = pd.read_csv(meta_f, dtype={"id": str})
    out = {}
    for var, g in meta.groupby("variable"):
        cols = {}
        for _, r in g.iterrows():
            f = DATA_DIR / f"wx_{var}_{r['id']}.csv"
            if f.exists():
                d = pd.read_csv(f, parse_dates=["time_utc"], index_col="time_utc")
                cols[r["city"]] = d[var].resample("1h").mean().interpolate(limit=3, limit_area="inside")
        if cols:
            out[var] = weighted_from(pd.DataFrame(cols), dict(zip(g.city, g.weight)))
    return pd.DataFrame(out)


TSO_FILE = DATA_DIR / "tso_forecast_se3.csv"


def read_tso_archive() -> pd.Series:
    """Svenska kraftnat's archived day-ahead forecast, hourly and UTC.

    Empty series when the file is missing or holds no rows, so a first run and a run after
    an empty fetch both behave. Timestamps are localised if the file was written without a
    zone, because tz_convert raises on naive input and an empty CSV always reads back naive.
    """
    if not TSO_FILE.exists():
        return pd.Series(dtype=float, name="tso_mw",
                         index=pd.DatetimeIndex([], tz="UTC", name="time_utc"))
    s = pd.read_csv(TSO_FILE, parse_dates=["time_utc"], index_col="time_utc")["tso_mw"]
    idx = pd.DatetimeIndex(s.index)
    s.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    s.index.name = "time_utc"
    s.name = "tso_mw"
    return s.sort_index()


def temperature(source: str = "regional") -> pd.Series:
    """The temperature series a model version trains on: 'regional' (v2) or 'stockholm' (v1)."""
    if source == "stockholm":
        return temp_hourly()
    return weighted_temperature(regional_obs_hourly())[0]


# ---------------------------------------------------------------- calendar
def _easter(y: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(y, month, day)


def _saturday_from(start: date) -> date:
    return start + timedelta((5 - start.weekday()) % 7)


def holidays_se(years) -> tuple[dict, dict]:
    """Returns (public_holidays, de_facto_eves). Sundays are NOT included on purpose."""
    public, eves = {}, {}
    for y in years:
        e = _easter(y)
        midsummer_day = _saturday_from(date(y, 6, 20))   # Saturday 20-26 June
        all_saints = _saturday_from(date(y, 10, 31))     # Saturday 31 Oct - 6 Nov
        public.update({
            date(y, 1, 1): "Nyårsdagen", date(y, 1, 6): "Trettondedag jul",
            e - timedelta(2): "Långfredagen", e: "Påskdagen", e + timedelta(1): "Annandag påsk",
            date(y, 5, 1): "Första maj", e + timedelta(39): "Kristi himmelsfärd",
            e + timedelta(49): "Pingstdagen", date(y, 6, 6): "Nationaldagen",
            midsummer_day: "Midsommardagen", all_saints: "Alla helgons dag",
            date(y, 12, 25): "Juldagen", date(y, 12, 26): "Annandag jul",
        })
        eves.update({
            e - timedelta(1): "Påskafton", midsummer_day - timedelta(1): "Midsommarafton",
            date(y, 12, 24): "Julafton", date(y, 12, 31): "Nyårsafton",
        })
    return public, eves


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(LOCAL_TZ)
    days = pd.Index(local.date)
    public, eves = holidays_se(range(local.year.min() - 1, local.year.max() + 2))
    off = set(public) | set(eves)

    is_holiday = days.isin(list(public))
    is_eve = days.isin(list(eves))
    # Bridge day ("klämdag"): Friday after a day off, or Monday before one
    prev_off = pd.Index([d - timedelta(1) for d in days]).isin(list(off))
    next_off = pd.Index([d + timedelta(1) for d in days]).isin(list(off))
    dow = local.dayofweek
    is_bridge = ((dow == 4) & prev_off) | ((dow == 0) & next_off)

    md = local.month * 100 + local.day
    return pd.DataFrame({
        "hour": local.hour,
        "dow": dow,
        "month": local.month,
        "doy": local.dayofyear,
        "is_weekend": (dow >= 5).astype(int),
        "is_holiday": is_holiday.astype(int),
        "is_eve": is_eve.astype(int),
        "is_bridge": (is_bridge & ~is_holiday & ~is_eve).astype(int),
        "xmas_period": ((md >= 1224) | (md <= 106)).astype(int),
    }, index=index)


# ---------------------------------------------------------------- the table
def make_features(load: pd.Series, temp: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Feature table for the hours in `index`. Used by BOTH training and live forecasting,
    so the model never sees features computed two different ways.

    load: hourly actuals (may end before `index` ends; lags reach back far enough).
    temp: hourly temperature covering `index` plus the 24 h before it
          (observed history, and in live runs the SMHI forecast appended).
    """
    t = temp.sort_index()
    df = pd.DataFrame(index=index)
    df["load_mw"] = load.reindex(index)
    df["temp_c"] = t.reindex(index)
    df["temp_24h_mean"] = t.rolling(24, min_periods=18).mean().reindex(index)  # buildings respond slowly
    df["hdh"] = (17 - df["temp_c"]).clip(lower=0)                               # heating degree-hours, 17 C base
    # Lags must be known at forecast time (morning of D-1). All of D-2 is known then,
    # so 48h is the shortest safe lag for every hour of D. 24h is NOT safe.
    df["load_lag_48"] = load.shift(48, freq="h").reindex(index)
    df["load_lag_168"] = load.shift(168, freq="h").reindex(index)           # same hour last week
    return df.join(calendar_features(index))


def add_weather_features(df: pd.DataFrame, wx: pd.DataFrame | None = None) -> pd.DataFrame:
    """Extra weather columns, from `wx` if given (live: observed history + SMHI forecast),
    otherwise from the observed history alone. Same formulas either way, so training and
    forecasting can never drift apart. wx_* columns are absent when nothing was fetched."""
    wx = extra_weather() if wx is None else wx
    if wx is None or wx.empty:
        return df
    # Roll on the full series and reindex afterwards (as make_features does for temperature):
    # rolling after reindexing would leave the first 18 h of a one-day live frame empty.
    wx, idx = wx.sort_index(), df.index
    for var in wx.columns:
        df[f"wx_{var}"] = wx[var].reindex(idx)
    if "wind" in wx:
        # wind only matters when it is cold: a crude wind-chill style interaction
        df["wx_wind_chill"] = df["wx_wind"] * (15 - df["temp_c"]).clip(lower=0)
        df["wx_wind_24h"] = wx["wind"].rolling(24, min_periods=18).mean().reindex(idx)
    if "cloud" in wx:
        df["wx_cloud_24h"] = wx["cloud"].rolling(24, min_periods=18).mean().reindex(idx)
    return df


# Retention factors for the smoothed temperatures, as used in the GAM load-forecasting
# literature: T_bar(t) = a * T_bar(t-1) + (1 - a) * T(t), at hourly steps. pandas takes the
# complementary weight, so a = 0.95 is ewm(alpha=0.05), a half-life of about 13.5 hours.
TEMP_SMOOTH = {"fast": 0.95, "slow": 0.99}


def add_temp_features(df: pd.DataFrame, temp: pd.Series) -> pd.DataFrame:
    """Thermal-inertia and trajectory temperature features, prefixed tx_.

    Buildings do not respond to the temperature at this instant; they respond to how cold it
    has been for a while. One instantaneous reading and a 24 h mean, which is all the model
    had before this, cannot express that. The smoothed series carry days of memory, and the
    difference between the instantaneous and the slow series says which way it is moving,
    which is the one thing the model has no way of knowing today.

    Computed on the full series and reindexed afterwards, so a one-day live frame gets the
    same values as training rather than a window that starts at midnight.
    """
    t = temp.sort_index()
    idx = df.index
    smooth = {}
    for name, retention in TEMP_SMOOTH.items():
        smooth[name] = t.ewm(alpha=1 - retention).mean()
        df[f"tx_smooth_{name}"] = smooth[name].reindex(idx)

    slow = smooth["slow"]
    df["tx_slow_min24"] = slow.rolling(24, min_periods=18).min().reindex(idx)
    df["tx_slow_max24"] = slow.rolling(24, min_periods=18).max().reindex(idx)
    df["tx_hdh_slow"] = (17 - df["tx_smooth_slow"]).clip(lower=0)

    # Trajectory: where today sits against the multi-day level, and how fast that level moves.
    df["tx_vs_slow"] = df["temp_c"] - df["tx_smooth_slow"]
    df["tx_slow_change_24"] = (slow - slow.shift(24, freq="h")).reindex(idx)

    # The recency effect: Wang, Liu and Hong found lagged hourly temperatures worth 18 to
    # 21 % on their aggregate model. Whether that survives next to the smoothed series on a
    # boosted tree is exactly what the ablation is for.
    for lag in (1, 2, 3, 24):
        df[f"tx_lag_{lag}"] = t.shift(lag, freq="h").reindex(idx)
    return df


def build_dataset(temp_source: str = "regional", weather: bool = False,
                  temp_extra: bool = False, gaps: bool = False,
                  calendar_extra: bool = False, run_shape: bool = False) -> pd.DataFrame:
    y = load_hourly()
    temp = temperature(temp_source)
    df = make_features(y, temp, y.index)
    if weather:
        df = add_weather_features(df)
    if temp_extra:
        df = add_temp_features(df, temp)
    if gaps:
        df = add_gap_features(df, regional_obs_hourly())
    if calendar_extra:
        df = add_calendar_extra(df)
    elif run_shape:
        df = add_run_shape(df)
    return df


def check(df: pd.DataFrame) -> None:
    """If these look wrong, something is shifted. Expected values are for Sweden."""
    print("1) Mean load by LOCAL hour - expect minimum ~03-05, peaks ~08-09 and ~17-19:")
    prof = df.groupby("hour")["load_mw"].mean()
    print(f"   min at {prof.idxmin():02d}h, max at {prof.idxmax():02d}h")
    print("2) Mean temperature by LOCAL hour - expect minimum ~04-06, maximum ~14-16:")
    tp = df.groupby("hour")["temp_c"].mean()
    print(f"   min at {tp.idxmin():02d}h, max at {tp.idxmax():02d}h")
    print("3) Correlation load vs temperature (expect strongly negative, about -0.8 or lower):")
    print(f"   {df['load_mw'].corr(df['temp_c']):.2f}  |  vs 24h mean temp: {df['load_mw'].corr(df['temp_24h_mean']):.2f}")
    print("4) Weekday holidays vs the same hour one week earlier (expect clearly negative, ~-5% or more):")
    h = df[(df.is_holiday == 1) & (df.is_weekend == 0)]
    print(f"   {(h.load_mw / h.load_lag_168 - 1).mean() * 100:+.1f} %  over {h.index.normalize().nunique()} days")
    print("5) Missing values per column:")
    na = df.isna().sum()
    print("   " + (", ".join(f"{k}={v}" for k, v in na[na > 0].items()) or "none"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--temp", choices=["regional", "stockholm"], default="regional")
    a = p.parse_args()
    df = build_dataset(a.temp)
    print(f"{df.index.min()} -> {df.index.max()}  |  {len(df)} rows  |  {df.shape[1]} columns")
    if a.check:
        check(df)
