# SE3 day-ahead load forecast

Every morning an unattended job forecasts tomorrow's hourly electricity demand for Swedish bidding zone SE3, commits it before the day happens, and scores it afterwards against what actually occurred and against Svenska kraftnät's own forecast.

**Live page:** https://mindisblank.github.io/SE3_DayAheadLoadForecast/

The commit timestamp on each file in [`forecasts/`](forecasts/) is the proof it was made before the outcome was known. Nothing is edited after the fact, including the days it got badly wrong. A later run may replace a weaker forecast before the day it covers begins, never after; the one it replaced stays in [`forecasts/superseded/`](forecasts/superseded/).

## Results

### Live

Running since 18 September 2026. Per-day numbers are in [`scores/daily.csv`](scores/daily.csv).

| Period | Version | Days | MAE | Baseline | MAPE | Beat baseline | Bias | In 80 % range |
|---|---|---|---|---|---|---|---|---|
| 19–22 Sep | v1 | 4 | 220 MW | 244 MW | 2.66 % | 2 of 4 | −151 MW | – |
| 23 Sep – 13 Oct | v2 | 22 | 249 MW | 441 MW | 2.76 % | 20 of 22 | −189 MW | 83.1 % |
| 14 Oct – 25 Nov | v3 | 39 | 269 MW | 651 MW | 2.55 % | 37 of 39 | −38 MW | 78.0 % |
| fallbacks | baseline | 2 | 685 MW | 685 MW | 6.66 % | 0 of 2 | −233 MW | – |

v3 was built to fix the bias and it did: −189 MW down to −38 MW, with the applied shift swinging between −150 and +117 MW across 40 runs. It tracks the bias in both directions rather than being a constant adder in disguise.

Raw MAE rose from 249 to 269 MW, which looks like a regression and isn't. The naive baseline over the same shift went from 441 to 651 MW, because November load swings much harder week to week. The margin over the baseline widened from 1.8× to 2.4×.

One caveat up front: only 18 of 69 forecasts were issued before the day-ahead market's gate closure. All were published before the day they predict, so the record is real, but most were an hour or two too late to have been bid. See [Incidents](#incidents).

### Against Svenska kraftnät

The naive baseline tells you whether the model does anything at all. It is a floor, not a standard: over the same hours it is 2.6 times the error of the TSO's own forecast. Svenska kraftnät forecast this zone for a living, with metered feeds, outage schedules and commercial weather data that this project has no access to. That is the benchmark worth caring about.

| 18 Sep – 28 Nov 2026, 1,670 published hours | Naive | Svenska kraftnät | This model |
|---|---|---|---|
| MAE | 557.9 MW | 213.5 MW | 270.3 MW |
| MAPE | 5.52 % | 2.17 % | 2.72 % |
| Bias | −399.0 MW | −59.1 MW | −90.8 MW |

**The model is 26.6 % behind the TSO.** That is the number to quote, and three details sit behind it.

Most of these forecasts went out after gate closure while the TSO publishes before it, so on those days the model held fresher SMHI weather. That should tilt things in its favour. It does not. On the 18 days issued before gate closure, where neither side has an edge, the gap is 26.4 % against 26.6 % overall. Those extra hours of weather data are worth almost nothing, which was not what I expected.

| Fair subset: 433 h, 18 days, all pre-gate-closure | Naive | Svenska kraftnät | This model |
|---|---|---|---|
| MAE | 412.3 MW | 193.3 MW | 244.4 MW |
| MAPE | 4.60 % | 2.14 % | 2.71 % |
| Bias | −70.9 MW | −89.1 MW | −35.1 MW |

On that subset the model is also less biased than the TSO, −35.1 MW against −89.1 MW. Svenska kraftnät under-forecast SE3 too, by more. The v3 bias filter is why, and it is the one dimension where this beats the operator.

And v3 narrowed the gap against the TSO, which is harder evidence than narrowing it against my own baseline:

| Version | Days | This model | Svenska kraftnät | Gap |
|---|---|---|---|---|
| v2 | 22 | 248.8 MW | 198.8 MW | +25.2 % |
| v3 | 42 | 266.5 MW | 225.4 MW | +18.2 % |

Their own error rose 13 % between those windows, from 198.8 to 225.4 MW. November is harder for them as well, which independently confirms the seasonal reading above.

The daily job fetches their forecast and scores it automatically. Two rules keep that honest: a day counts only if their forecast covers all 24 of its hours, and the archive keeps the first value seen for an hour and never overwrites it. ENTSO-E revises, and absorbing revisions would quietly improve the benchmark's score after the fact, which is exactly what this project refuses to do with its own forecasts.

### Backtest

Trained on everything before the test year, tested on a held-out year. Two years, as a check against a lucky split.

| Test year | Baseline | v1 (Stockholm temp.) | v2 (9-city temp.) | v3 (+ weather, bias filter) |
|---|---|---|---|---|
| Sep 2025 – Aug 2026 | 639 MW (6.6 %) | 306 MW | 269 MW (2.9 %) | 264 MW (2.8 %) |
| Sep 2024 – Aug 2025 | 716 MW (7.4 %) | 321 MW | 290 MW (3.1 %) | – |

The model earns its keep where the baseline breaks. In January 2026 MAE drops from 1,184 to 350 MW. Holidays and bridge days improve too, from 791 to 401 MW, though they stay the weakest spot.

These numbers are optimistic. The backtest feeds the model *observed* temperature as if it were a perfect forecast, which is why the live MAE sits higher.

### Forecast range (P10–P90)

Every model forecast publishes an 80 % range next to the point value. If it is honest, the actual load lands inside about 8 hours in 10.

| Test year | In range | Below P10 / above P90 | Mean width |
|---|---|---|---|
| Sep 2025 – Aug 2026 | 81.5 % | 7.2 % / 11.3 % | 916 MW |
| Sep 2024 – Aug 2025 | 83.0 % | 7.8 % / 9.2 % | 1,040 MW |

It comes from out-of-sample errors. The history is cut into four time blocks, each predicted by a model that never saw it, and the 10th and 90th percentiles of those errors are added to the point forecast, sized separately by season, time of day and day type.

My first attempt used LightGBM quantile models and held only 52 % of hours. Errors a model makes on its own training data are far smaller than its real future errors, so the band came out much too narrow. It was never published. Live coverage has a different problem, in [Open problems](#open-problems).

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `fetch.py --update` | SE3 actual load from ENTSO-E, re-fetching 3 days for late corrections |
| 2 | `fetch.py --tso` | Svenska kraftnät's own day-ahead forecast, first value seen per hour kept |
| 3 | `fetch_weather.py` | Observed temperature for 9 cities, plus wind, cloud, humidity and rain |
| 4 | `forecast.py` | SMHI point forecasts, retrain LightGBM, apply the morning correction, publish or replace |
| 4b | `significance.py` | Diebold-Mariano on any finished ablation, so a close call is decided rather than eyeballed |
| 5 | `score.py` | Rebuild `scores/` from every published forecast, write the page data |

**Features.** Population-weighted temperature over 9 SE3 cities, its 24-hour mean, heating degree-hours, load 48 and 168 hours earlier, and Swedish calendar features: hour, weekday, day of year, public holidays, eves like Midsommarafton, bridge days, Christmas. v3 adds wind, cloud cover, humidity, rain and a wind-chill interaction. v4 adds the length of the current run of days off and the position within it.

**Why 48 hours is the shortest lag.** The forecast for day D is made on the morning of D−1, when D−1's evening has not happened. A 24-hour lag would leak data that does not exist yet.

**Morning correction, v5.** Errors last. When the model runs low overnight it is usually low the next day too, and v4 cannot know, because its newest load reading is 48 hours old. By the time the job runs, the load since midnight is in. v5 measures how far off v4 was between midnight and 07:00 and moves tomorrow's forecast by a quarter of that.

| Walk-forward against v4 | Days | Effect on MAE | p |
|---|---|---|---|
| Sep 2024 – Aug 2025 | 192 | −5.7 MW | 0.004 |
| Sep 2025 – Aug 2026 | 269 | −4.9 MW | 0.18 |
| **both years pooled** | 461 | **−5.2 MW** | **0.020** |
| Sep – Dec 2026 (held out) | 85 | −11.0 MW | 0.002 |

The fraction was fitted on one year and scored on the other. Handing LightGBM the same load as features was the obvious alternative and it lost, by 2.4 MW with load alone and 6.1 MW with load and temperature. It is not the old bias filter again: that one saw finished days only, so its evidence was two days old.

**Bias correction: switched off in v4.** It shifted each hour by a damped median of the model's recent daily errors. The sweep that chose it cut pooled backtest error by 2.1 %. Live it did the reverse, costing 14.2 MW of MAE over 74 published days (p = 0.0021) and helping on 8 of them, with the damage growing through the season: +4.5 MW in October, +28.7 in November, +25.5 in December.

The filter assumes bias is a slowly-moving level offset. The years it was selected on are barely biased and contain no sustained heating ramp. In a ramp the error flips sign with the day-over-day change in load, so a 3-day median of past errors arrives a step behind and pushes the forecast the wrong way. The code and the sweep are kept; `BIAS_FILTER["enabled"]` turns it back on, and a re-sweep with a ramp inside the selection window is the honest way to try again. The forecast is now about 90 MW biased low, which is a known open problem rather than a solved one.

### When a data source is down

The job never stops because an API is down. It takes the best path available and logs which, in [`forecasts/run_log.csv`](forecasts/run_log.csv):

1. **v5**, if load up to 07:00 today is in and today's own forecast came from v4 or v5.
2. **v4** with fresh SMHI forecasts, or the newest archive that still covers tomorrow. Failed cities drop out and weights renormalise, down to 80 % of total weight.
3. **v2**, temperature only, if the extra weather has a gap. Same model code, fewer columns. Not v3, and not v2 plus the calendar pair: both are combinations nothing has measured, and inventing one live is not something to do at 04:37 in the morning.
4. **v1**, Stockholm temperature only.
5. **baseline**, if no usable weather exists or the load is stale.
6. **skipped**, if even last week's load is missing.

The job runs several times a day, and a later run may do better than an earlier one. It may replace what is published, under rules that leave no room for picking winners:

- Only with a version higher on that list, never with a second try at the same one.
- Only before the day it covers has begun.
- A model forecast issued before gate closure is never replaced by one issued after it. A baseline always may be.

The replaced file moves unchanged to `forecasts/superseded/`, and the new file, the run log and the live page all say what it replaced.

## Model versions

A version only goes live after beating the current one on **both** backtest years.

| Version | Live from | Change |
|---|---|---|
| v1 | 18 Sep 2026 | LightGBM on one Stockholm temperature station |
| v2 | 23 Sep 2026 | Temperature = population-weighted mean over 9 SE3 cities |
| v2 + range | 22 Sep 2026 | 80 % range added, point forecast unchanged |
| v3 | 14 Oct 2026 | Wind, cloud, humidity, rain, and a self-correcting bias filter |
| v4 | 7 Dec 2026 | How long a run of days off this day sits in, and where in it. Bias filter switched off |
| v5 | 29 Dec 2026 | v4 moved by a quarter of its own error since midnight. Later runs may replace a weaker forecast |

Four other ideas were tested and rejected: predicting the change from last week, a recent-level feature, weighting recent data more heavily, and a ratio target. All lost to v1 on both years.

### What v4 changed, and how we know it is real

`is_holiday` is one bit, and it says the same thing about a lone Thursday holiday and about day four of a five-day Christmas break. Those do not look alike. v4 adds the length of the current run of days off and the position within it, both pure calendar, so they are known years ahead and can never arrive late.

| Over 604 test days | Effect on MAE | p |
|---|---|---|
| **break length and position** | **−7.29 MW** | **0.0003** |
| all calendar features together | −4.39 MW | 0.051 |
| which holiday it is | −2.24 MW | 0.142 |
| industrisemester | −1.37 MW | 0.401 |

Error on days off fell from 383 to 309 MW, which is where the feature was aimed, and winter fell from 296 to 282.

The other two are the more useful lesson. Sweden's industrial shutdown is plainly visible in the raw load, with weeks 29 to 31 running 9 % below the surrounding weeks, and knowing which holiday it is ought to matter when Midsommardagen is 14 % down and Kristi himmelsfärd is level. Neither survived measurement. `doy` was evidently already carrying most of it.

Two more were dropped before being built, because the load does not show them at all: sportlov (weeks 7, 8 and 9 came out +3.5, +4.7 and −2.4 %) and höstlov (week 44, −0.3 %). School holidays do not shut down industry or heating.

### What the weather variables are actually worth

Walk-forward test, one variable at a time, change in MAE against v2:

| Added | 2024–25 | 2025–26 |
|---|---|---|
| cloud cover | −5.8 MW | −7.6 MW |
| humidity | −11.6 MW | −1.9 MW |
| rain | −3.4 MW | −1.0 MW |
| wind | +2.1 MW | +5.8 MW |
| all four | −9.7 MW | −4.4 MW |

Cloud cover is the strongest, which fits lighting demand plus behind-the-meter solar. Wind on its own makes the model *worse* in both years. I had predicted wind would be the useful one, so that was a clean miss. All four together still win, because boosted trees route around a weak feature.

The gaps are 1 to 4 % of MAE. Consistent in sign across two years, but not individually significant.

### How the bias filter was chosen

[`filter_sweep.py`](src/filter_sweep.py) tries all 1,320 combinations of half-life, damping, mean or median, cap, and whether to apply on holidays. The walk-forward predictions are computed once and cached, so the sweep itself takes seconds.

The protocol was fixed before looking at any numbers. Settings are chosen on the two historical years; the recent window is held out to check the choice afterwards. Selection is simply the lowest pooled error. There is one kill switch, which discards a setting only when its error sits more than 3 % above no-filter on *both* periods. Two of 1,320 qualified.

| Period | Days | No filter | With filter |
|---|---|---|---|
| Sep 2024 – Aug 2025 (selection) | 257 | 250.9 MW | 249.7 MW (−0.5 %) |
| Sep 2025 – Aug 2026 (selection) | 347 | 257.4 MW | 249.0 MW (−3.3 %) |
| pooled selection | 604 | 254.7 MW | 249.3 MW (−2.1 %) |
| Sep–Oct 2026 (held out) | 41 | 203.5 MW | 184.2 MW (−9.4 %) |

Damping 0.4 is an interior optimum, not the edge of the grid: 0.3 scores 249.6 and 0.5 scores 249.5 against 249.3. The best twelve settings sit within 0.4 MW of each other, so this is a plateau and I make no claim that these exact numbers are special.

Almost all the value is in the held-out window, because that window contains something the historical years do not. In early September 2026 SE3 load stepped up by somewhat over 1 % and stayed there. Weekly mean error went +8, −132, −132, −167, −235, −123 MW: clean for one week, then down and flat. The gap is even across all 24 hours, which is the signature of a level shift rather than a shape error. A model trained on 2023 to 2026 has no way of knowing that, so for now a bias filter is doing the work that a retrained model eventually should.

## Open problems

Two weaknesses the live record exposed that the backtest did not. Both are real and neither is fixed.

### The 80 % range is narrowest when it matters most

Live coverage by week, v3 period:

| Week of | 12 Oct | 19 Oct | 26 Oct | 2 Nov | 9 Nov | 16 Nov | 23 Nov |
|---|---|---|---|---|---|---|---|
| Hours in range | 88.5 % | 83.4 % | 88.3 % | 88.1 % | 54.8 % | 78.5 % | 63.9 % |

The average is 78.0 %, which looks like a well-behaved 80 % band. The average hides the shape. It is comfortably wide on ordinary weeks and falls apart on bad ones, holding 1 or 2 hours out of 24 on the three worst days.

The cause is structural. The band is sized from historical errors bucketed by season, hour and day type, before the forecast is made. It knows how wrong the model usually is on a November evening. It cannot know the model is about to badly misjudge *this* day, because nothing about that day feeds into the width.

### The model lags the heating ramp, and the filter makes it worse there

The four worst v3 days are all steep-ramp days, and the weather forecast was fine on every one:

| Day | Error | Load vs day before | Temp. forecast error |
|---|---|---|---|
| 12 Nov | −580 MW | +702 MW | −0.25 °C |
| 13 Nov | −864 MW | +499 MW | +0.13 °C |
| 24 Nov | −689 MW | +587 MW | +0.54 °C |
| 15 Nov | +411 MW | −395 MW | −0.35 °C |

SMHI was accurate to within 0.55 °C each time, so this is not a weather miss. It is the load lags. `load_lag_48` and `load_lag_168` carry about 64 % of the model's gain, and during a seasonal ramp a two-day-old and a week-old reading are both too low. The last row is the same thing in reverse.

The filter actively hurts here. On 12 and 13 November it applied +117 MW, pushing the forecast *down*, while the model was already 580 to 864 MW short, because it was still reacting to an over-forecast two days earlier. It assumes bias is a slow-moving level offset. In a ramp the error flips sign with the day-over-day change and a 3-day median chases it one step behind. Over 39 days it is a clear net win, but it costs the most on exactly the handful of days that dominate the error.

Both of these come back to the same gap. The model knows what load was 48 and 168 hours ago and has no idea which way it has been moving since.

## What's next

Things I want to get to, in rough order of how interesting they are. No dates.

**The rest of Sweden.** SE3 is one of four bidding zones and the other three are not much like it. SE1 and SE2 are hydro-heavy and thinly populated; SE4 is the import-dependent south. The question I actually want answered is whether the same feature set transfers, or whether each zone turns out to want its own model. It would also force the weather fetching to become properly general, since the station network has to follow the zone rather than being a list I picked once for SE3.

**A model that sees where load is heading.** Both open problems above are the same gap wearing different clothes, so the next version needs some sense of recent trajectory. A sequence model is the obvious thing to try. I am not expecting it to beat LightGBM on a tabular problem this size, and I would rather say that now than quietly discover it later, but it is the right shape for this particular failure and the walk-forward harness will measure it honestly either way.

**Visualisation.** The page is functional and fairly plain. What I would like is per-zone comparison and error broken out by hour and by temperature, so it is possible to see *when* the model goes wrong instead of only how much.

## Data decisions

- All timestamps UTC. Swedish local time only for calendar features.
- ENTSO-E SE3 load is hourly to 2025-12-01 and 15-minute after. Everything is averaged to hourly, and an hour counts only if fully covered.
- The newest 3 hours of load are discarded. ENTSO-E publishes them as preliminary and they can read 28 % low. The daily job re-fetches 3 days, so they return once settled.
- Temperature gaps up to 3 hours are interpolated; longer gaps stay missing.
- Holidays are computed in code, because the `holidays` package counts every Sunday as a Swedish holiday.
- One fixed SMHI station per city, weighted by rough share of SE3 population, listed in `data/regional_stations.csv` so the inputs cannot change silently. A station needs 90 % hourly coverage to qualify, which is how Västerås ended up using Eskilstuna A, 26 km away: the nearest Västerås station reports twice a day.

## Incidents

**12 to 17 Dec 2026: six baseline days in a row, and 2 Dec with nothing at all.** GitHub started the first job of the day anywhere from 23:03 to 01:23 UTC, before ENTSO-E had the previous evening's load. Two to four target hours lacked their 48-hour lag, so the job published the baseline as designed. Later runs that day had the data, saw a file already there, logged "exists" and left it. 3 December went the same way. On 1 December the only run came at 23:03 UTC, already past midnight in Sweden, so it forecast the 3rd and nothing was ever published for the 2nd.

The fallback was right and the refusal to improve on it was not. A later run can now replace a weaker forecast, under the rules [above](#when-a-data-source-is-down). Replayed on the data each run really had, every one of the six days ends on a model forecast, and so would 17 November and 3 December. 27 October would not: its load was still missing in every later run. Two more triggers a day make another 2 December less likely, though GitHub can still be late. The published baselines stay on the record.

**10, 25, 26 and 27 Dec 2026: v4 fell back to v2 over a cloud code.** SMHI reports cloud cover in percent, plus one code: 113, for a sky hidden by fog, heavy precipitation or blowing snow. The weather fetch kept only values from 0 to 100, so it threw those readings away. Göteborg carries 27 % of the cloud weight, so a long spell of 113 there blanked the 24-hour cloud average and the job dropped to v2, three times during the Christmas break that v4 was built for.

An obscured sky now counts as 100 % cloud, and the run log names the feature and hours that were missing. Replayed with the fix, all four runs pick v4. On the 461 backtest days that could be scored both ways the change is neutral (0.09 MW better, p = 0.91). On 75 days that only became scorable with the fix, v4 was 18 MW ahead of v2, but with p = 0.09 that is a hint, not a result. Those 75 days also rest on an inference: SMHI's archive file for the Göteborg station currently stops in 2010, so its older blank hours were taken to be code 113 because 96 % of the recent ones are. The four published forecasts stay as they were.

**25 Oct 2026: no forecast at all.** On the autumn clock change the job ran three times and logged "already published" each time, having decided the target day was 25 October rather than the 26th.

`target_hours()` derived tomorrow as local midnight plus `pd.Timedelta(days=1)`, which on a tz-aware timestamp adds an absolute 24 hours. The autumn changeover day is 25 hours long, so midnight plus 24 h is still the same date. The docstring claimed the function handled 23 and 25-hour days, and two of its three lines did. Spring was unaffected, which is why eight months of runs never caught it. Fixed by stepping the calendar date, and verified against every changeover from 2025 to 2027 plus two years of simulated runs: 730 runs, 730 distinct targets, no gaps. Left alone it would have eaten one forecast every autumn, silently, because publishing nothing and already-published look identical in the log.

**18–22 Sep 2026: forecasts issued after gate closure, and the fix did not work.** GitHub started the job 4 to 7 hours late every day. The attempted fix was three earlier triggers; over the next ten days the first run still landed between 10:01 and 12:22 UTC, a queue delay of 5 h 24 m to 7 h 45 m. GitHub delays scheduled workflows under load on every plan, so a paid account would not help. Firing early enough to beat the worst delay would mean 02:07 UTC, which leaves one hour of margin on the 48-hour lag and risks locking a day into a baseline forecast. That is the worse trade, so the schedule stays. The limitation is stated rather than fixed, and `before_gate_closure` is recorded per forecast so the clean subset can be read off directly.

**5 Oct 2026: a 2.6 GW midday spike.** Load hit 12,008 MW at 11:00 local against a forecast of 9,394, on a mild day with an accurate temperature forecast. The excursion lasted three hours and then load returned to normal. A 25 % midday jump is not a shape any weather-driven model produces, and the value sits in ENTSO-E's settled data. No code change: nothing failed and nothing would have predicted it. It moved the 19-day average by 25 MW on its own.

**27 Oct and 17 Nov 2026: baseline fallbacks on stale load.** ENTSO-E had not published enough recent load for the 48-hour lag, so the job fell back as designed. 17 November is clear-cut, with the series ending 27 hours before the run. 27 October is not, and cannot be reconstructed, because the log recorded only where the series ended and the rolling re-fetch has since backfilled it. That is the finding: the note now names the missing hours, so the next one is diagnosable from the log alone.

## Run it locally

```bash
conda env create -f environment.yml && conda activate se3
# put ENTSOE_API_TOKEN=... in a .env file in the repo root

python src/fetch.py --start 2023-01-01 --end 2026-09-01   # load history
python src/fetch.py --tso --start 2026-09-18              # TSO forecast archive
python src/fetch_weather.py --relookup                    # pick the 9 stations (once)
python src/fetch_weather.py                               # temperature history
python src/fetch_weather.py --extra                       # wind / cloud / humidity / rain (once)

python src/features.py --check                            # alignment checks
python src/model.py --weather                             # backtest v3 vs baseline
python src/experiment_adaptive.py --ablation              # which weather variable earns its place
python src/filter_sweep.py                                # choose the bias filter
python src/compare_tso.py --live                          # score against Svenska kraftnät
python src/forecast.py --dry-run                          # tomorrow's forecast, writes nothing
```

## Repository layout

```
src/                 fetch, features, baseline, model, forecast, score
                     experiment*, filter_sweep: offline studies, never touch forecasts/
forecasts/           one file per day, plus run_log.csv; superseded/ keeps replaced files
scores/              forecast vs actual vs baseline vs TSO, rebuilt daily
data/                load, weather, TSO forecast archive, station lists
docs/                the GitHub Pages site
.github/workflows/   the daily job
```

## Data sources

- Load and TSO forecast: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/), bidding zone SE3
- Weather: [SMHI Open Data](https://opendata.smhi.se/), observations and the SNOW1g point forecast
