"""Score candidate weather stations by how much NEW information they carry.

    python src/station_scout.py                      # the built-in candidate list
    python src/station_scout.py --since 2023-01-01
    python src/station_scout.py --keep               # also write the fetched series to data/

Why this exists, and why population is the wrong criterion.

The nine stations already in data/regional_stations.csv are almost the same number. Their
median pairwise correlation is 0.961, the first principal component explains 96.4 % of the
variance, and the participation ratio of the correlation matrix is 1.08 out of 9. Nine
stations, one dimension. Two consequences follow, and both are counter-intuitive:

  1. Re-weighting the existing stations cannot help much. Swapping population weights for
     equal weights changes the composite by 0.62 C on a series whose own sd is 8.01 C, and
     200 random weightings all correlate above 0.984 with the population-weighted one.
     Fitting weights by ridge or cross-validation would be optimising something that barely
     moves. That was measured before writing this, and it is why no weight fitting is here.

  2. A tenth mainland station near the existing ones adds nothing, however many people live
     there. What adds information is a station that does NOT load onto that first component:
     a different climate rather than a different postcode. A maritime island, a cold inland
     basin, a far corner of the zone.

So each candidate is scored on how much of it the existing stations CANNOT already explain:
regress the candidate on the current nine and report 1 - R^2, the residual share. A station
at 0.02 is a copy of what we have. A station at 0.20 is a new direction, and it earns a test
in the walk-forward harness even if its city is small.

The residual is also reported for winter alone, because that is where SE3 load error lives
and a station can be redundant in July and useful in January.

Nothing here touches the live pipeline. Promote a station by adding its row to
data/regional_stations.csv and re-running the usual fetch; this script only tells you which
rows are worth adding.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import regional_obs_hourly
from fetch_weather import MIN_HOURLY_SHARE, candidate_stations, fetch_obs, hourly_share

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Candidates worth testing, with the reason each is here. Coordinates are the town; the
# lookup finds the nearest station that actually reports hourly over the whole period.
CANDIDATES = [
    ("Visby", 57.6348, 18.2948, "Gotland: maritime island, the most likely to be decorrelated"),
    ("Borlänge", 60.4858, 15.4214, "Dalarna: inland and colder, no station in the north-west"),
    ("Norrköping", 58.5877, 16.1924, "second city of Östergötland, but 40 km from Linköping"),
    ("Lidköping", 58.5052, 13.1576, "Vänern plain, near Såtenäs, between Göteborg and Karlstad"),
    ("Borås", 57.7210, 12.9401, "115k people, currently covered only by Göteborg 60 km away"),
    ("Nyköping", 58.7530, 17.0090, "Sörmland coast, between Stockholm and Norrköping"),
]


def residual_share(candidate: pd.Series, existing: pd.DataFrame) -> float:
    """1 - R^2 of the candidate regressed on the existing stations: the share of its
    variation that the stations we already have cannot reproduce. Higher is better."""
    df = pd.concat([candidate.rename("y"), existing], axis=1).dropna()
    if len(df) < 2000:
        return float("nan")
    y = df["y"].to_numpy(float)
    A = np.c_[df.drop(columns="y").to_numpy(float), np.ones(len(df))]
    resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    var = y.var()
    return float(resid.var() / var) if var > 0 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--since", default="2023-01-01")
    p.add_argument("--keep", action="store_true", help="write each fetched series to data/")
    p.add_argument("--max-km", type=float, default=40.0)
    a = p.parse_args()

    existing = regional_obs_hourly()
    print(f"Existing composite: {len(existing.columns)} stations, "
          f"{len(existing.dropna())} complete hours\n")

    rows = []
    for city, lat, lon, why in CANDIDATES:
        print(f"{city} ({why})")
        try:
            near = [s for s in candidate_stations(lat, lon, a.since) if s["km"] <= a.max_km]
        except Exception as e:
            print(f"  station list failed: {e}\n")
            continue
        if not near:
            print(f"  no station reporting since {a.since} within {a.max_km:.0f} km\n")
            continue

        picked = None
        for st in near[:4]:
            try:
                df = fetch_obs(st["id"], a.since)
            except Exception as e:
                print(f"  {st['station']} ({st['km']} km): fetch failed ({e})")
                continue
            share = hourly_share(df)
            if share < MIN_HOURLY_SHARE:
                print(f"  {st['station']} ({st['km']} km): only {share:.0%} hourly, trying next")
                continue
            picked = (st, df["value"].rename(city))
            print(f"  {st['station']} ({st['km']} km, {share:.0%} hourly)")
            break
        if picked is None:
            print("  nothing usable nearby\n")
            continue

        st, series = picked
        series = series.resample("1h").mean()
        if a.keep:
            out = DATA_DIR / f"temp_obs_{st['id']}.csv"
            series.rename("temp_c").to_frame().to_csv(out)
            print(f"  saved {out.name}")

        res_all = residual_share(series, existing)
        winter = series.index.month.isin([12, 1, 2])
        res_win = residual_share(series[winter], existing[existing.index.month.isin([12, 1, 2])])
        worst = min((series.corr(existing[c]) for c in existing.columns), default=float("nan"))
        rows.append({"city": city, "id": st["id"], "station": st["station"], "km": st["km"],
                     "lat": st["lat"], "lon": st["lon"],
                     "new_info": res_all, "new_info_winter": res_win, "min_corr": worst})
        print(f"  new information: {res_all:6.1%} overall, {res_win:6.1%} in winter   "
              f"(lowest correlation with an existing station: {worst:.3f})\n")

    if not rows:
        print("No candidates could be evaluated.")
        return

    res = pd.DataFrame(rows).sort_values("new_info", ascending=False)
    out = DATA_DIR / "candidate_stations.csv"
    res.round(4).to_csv(out, index=False)

    print("=" * 78)
    print("Ranked by new information (share of the candidate the current nine cannot explain):\n")
    print(res[["city", "station", "km", "new_info", "new_info_winter", "min_corr"]]
          .assign(new_info=lambda d: (d.new_info * 100).round(1),
                  new_info_winter=lambda d: (d.new_info_winter * 100).round(1))
          .to_string(index=False))
    print(f"\nFor scale, each existing station's own residual share against the other eight:")
    for c in existing.columns:
        r = residual_share(existing[c], existing.drop(columns=c))
        print(f"  {c:11s} {r:5.1%}")
    print(f"\nSaved {out}")
    print("A candidate worth promoting carries clearly more new information than the existing")
    print("stations do against each other. One that does not is a tenth copy of the same number.")


if __name__ == "__main__":
    sys.exit(main())
