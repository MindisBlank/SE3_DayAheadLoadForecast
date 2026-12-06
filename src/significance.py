"""Is one forecast actually better than another, or did it just get luckier?

Every comparison in this project so far has come down to a difference of 1 to 3 MW on a
base of about 250, decided by eye. That is not a decision, it is a coin flip with extra
steps. The Diebold-Mariano test answers it properly: it asks whether the day-by-day
difference in loss between two forecasts is reliably on one side of zero.

The pairing is what gives it power. Two models forecasting the same 302 days share almost
all of their error, because a hard day is hard for both. Comparing their average MAEs
throws that away and leaves a standard error of roughly 9 MW, which would call everything
a tie. Comparing them day by day cancels the shared difficulty, and the standard error of
the DIFFERENCE is far smaller. A 1 MW effect can be real and detectable; it just cannot be
seen in a table of averages.

Two corrections the textbook test needs and a naive implementation skips:

  Autocorrelation. Daily errors are serially correlated, since a cold snap lasts a week.
  Treating days as independent understates the variance and manufactures significance, so
  the variance is Newey-West with a Bartlett kernel.

  Small samples. The plain DM statistic over-rejects on a few hundred observations, so the
  Harvey-Leybourne-Newbold correction is applied and the statistic is read against a t
  distribution rather than a normal.

Reading the result: p is the probability of seeing a difference at least this consistent if
the two models were truly equal. Small p means the winner is real. A large p does NOT mean
they are equal, only that this many days cannot tell them apart, which is itself an answer:
do not ship the extra complexity on the strength of it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_var(d: np.ndarray, lags: int | None = None) -> float:
    """Long-run variance of the mean of `d`, robust to serial correlation."""
    n = len(d)
    if lags is None:
        lags = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))   # standard rule of thumb
    d = d - d.mean()
    gamma0 = float(d @ d) / n
    total = gamma0
    for k in range(1, min(lags, n - 1) + 1):
        gamma_k = float(d[k:] @ d[:-k]) / n
        total += 2 * (1 - k / (lags + 1)) * gamma_k        # Bartlett weight
    return max(total, 1e-12)


def dm_test(loss_a: pd.Series, loss_b: pd.Series, horizon: int = 1,
            lags: int | None = None) -> dict:
    """Diebold-Mariano on two aligned per-period loss series. Negative mean means A wins.

    loss_a, loss_b: per-day loss (mean absolute error, say), indexed by day.
    horizon:        forecast horizon in periods; used by the HLN small-sample correction.
    """
    pair = pd.concat([loss_a.rename("a"), loss_b.rename("b")], axis=1).dropna()
    n = len(pair)
    if n < 20:
        return {"n": n, "mean_diff": float("nan"), "dm": float("nan"), "p": float("nan")}
    d = (pair["a"] - pair["b"]).to_numpy(float)
    mean_d = float(d.mean())
    if np.allclose(d, 0):
        return {"n": n, "mean_diff": 0.0, "dm": 0.0, "p": 1.0}

    var = newey_west_var(d, lags)
    dm = mean_d / np.sqrt(var / n)
    # Harvey, Leybourne and Newbold (1997): shrink the statistic, then use a t distribution
    h = horizon
    adj = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    dm_adj = dm * adj
    p = 2 * stats.t.sf(abs(dm_adj), df=n - 1)
    return {"n": n, "mean_diff": mean_d, "dm": float(dm_adj), "p": float(p)}


def daily_loss(pred: pd.Series, actual: pd.Series, tz: str = "Europe/Stockholm") -> pd.Series:
    """Mean absolute error per local day, which is the unit a daily job is judged in."""
    e = (pred - actual).dropna()
    return e.abs().groupby(e.index.tz_convert(tz).date).mean()


def compare(preds: dict, actual: pd.Series, reference: str, horizon: int = 1) -> pd.DataFrame:
    """DM-test every variant in `preds` against `reference`, on the days they share."""
    losses = {k: daily_loss(v, actual) for k, v in preds.items()}
    if reference not in losses:
        raise KeyError(f"reference {reference!r} not among {list(losses)}")
    rows = []
    for name, loss in losses.items():
        if name == reference:
            continue
        r = dm_test(loss, losses[reference], horizon=horizon)
        rows.append({"variant": name, "days": r["n"],
                     "MAE": loss.reindex(losses[reference].index).mean(),
                     "vs ref (MW)": r["mean_diff"], "DM": r["dm"], "p": r["p"],
                     "verdict": verdict(r["mean_diff"], r["p"])})
    out = pd.DataFrame(rows).sort_values("vs ref (MW)")
    return out.reset_index(drop=True)


def verdict(mean_diff: float, p: float) -> str:
    if not np.isfinite(p):
        return "too few days"
    if p >= 0.10:
        return "no difference detectable"
    side = "better" if mean_diff < 0 else "WORSE"
    strength = "***" if p < 0.01 else "**" if p < 0.05 else "*"
    return f"{side} {strength}"


def report(preds: dict, actual: pd.Series, reference: str, horizon: int = 1) -> None:
    out = compare(preds, actual, reference, horizon)
    print(f"\nDiebold-Mariano against {reference!r}, paired by day "
          f"(Newey-West variance, HLN small-sample correction):\n")
    print(out.round({"MAE": 1, "vs ref (MW)": 2, "DM": 2, "p": 4}).to_string(index=False))
    print("\n  negative 'vs ref' means the variant beats the reference")
    print("  * p<0.10   ** p<0.05   *** p<0.01")
    print("  a large p is not proof of equality, it means these days cannot tell them apart")


def _cli() -> None:
    """Re-run the test on a finished ablation, from backtest/daily_losses.csv.

        python src/significance.py
        python src/significance.py --reference "v3 (live)"

    The harness saves per-day losses for every variant, so the verdict costs a second
    rather than another walk-forward.
    """
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(Path(__file__).resolve().parent.parent
                                          / "backtest" / "daily_losses.csv"))
    ap.add_argument("--reference", default=None, help="variant to compare against")
    ap.add_argument("--horizon", type=int, default=1)
    a = ap.parse_args()

    f = Path(a.file)
    if not f.exists():
        raise SystemExit(f"{f} missing - run an ablation first")
    d = pd.read_csv(f)
    ref = a.reference or ("v3 (live)" if "v3 (live)" in set(d.variant) else sorted(d.variant)[0])
    if ref not in set(d.variant):
        raise SystemExit(f"{ref!r} not in {sorted(set(d.variant))}")

    def table(sub: pd.DataFrame, title: str) -> None:
        wide = sub.pivot_table(index="date", columns="variant", values="daily_mae")
        if ref not in wide.columns or wide.shape[1] < 2:
            return
        rows = []
        for name in wide.columns:
            if name == ref:
                continue
            pair = wide[[name, ref]].dropna()
            r = dm_test(pair[name], pair[ref], horizon=a.horizon)
            rows.append({"variant": name, "days": r["n"], "MAE": pair[name].mean(),
                         "vs ref (MW)": r["mean_diff"], "DM": r["dm"], "p": r["p"],
                         "verdict": verdict(r["mean_diff"], r["p"])})
        out = pd.DataFrame(rows).sort_values("vs ref (MW)")
        print(f"\n=== {title} ===  (reference: {ref})")
        print(out.round({"MAE": 1, "vs ref (MW)": 2, "DM": 2, "p": 4}).to_string(index=False))
        diffs = {n: (wide[n] - wide[ref]).dropna() for n in wide.columns if n != ref}
        sd = sum(v.std() for v in diffs.values()) / max(len(diffs), 1)
        n = len(wide[ref].dropna())
        print(f"  day-to-day sd of the difference {sd:.1f} MW; with {n} days the smallest")
        print(f"  effect confirmable at 80 % power is about {2.8 * sd / n ** 0.5:.1f} MW")

    for yr, sub in d.groupby("test_year"):
        table(sub, f"test year {yr}")
    if d.test_year.nunique() > 1:
        pooled = d.copy()
        pooled["date"] = pooled.test_year.astype(str) + "/" + pooled.date.astype(str)
        table(pooled, "both years pooled")
    print("\n  negative 'vs ref' means the variant beats the reference")
    print("  * p<0.10   ** p<0.05   *** p<0.01")


if __name__ == "__main__":
    _cli()
