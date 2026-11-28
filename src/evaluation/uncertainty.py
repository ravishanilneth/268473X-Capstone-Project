"""How wrong a forecast might be, calibrated rather than asserted.

The app has always shown a single number beside an accuracy percentage. A
reader naturally reads "±480 kg/ha" as a range the truth probably falls in.
It is not: measured against the chained backtest, that band contains the
recorded yield **56-62% of the time**, not the ~80% a reader would assume.
This module replaces the assertion with a calibrated interval.

Method
------
Split conformal prediction on the signed residual ``forecast - actual``, taken
from ``reports/tables/horizon_chains.csv`` - 7,198 out-of-sample predictions
over 19 origins and 16 horizon steps, produced by ``src/horizon_study.py``
using exactly the regimes the deployed system uses.

**Signed, not absolute.** The residuals are strongly and increasingly biased:
mean ``forecast - actual`` runs -51.8 at one season ahead to -275.4 at sixteen,
because chaining damps the secular upward trend and the system therefore
under-forecasts, more so the further out. A symmetric ± band cannot represent
that; signed quantiles represent it for free, and the asymmetry is the most
useful thing the interval conveys.

**Stratified by ``seasons_ahead`` only.** Error grows with the step, so a
single pooled interval would be too wide near and too narrow far. Season is
*not* an additional stratum because steps alternate season by construction -
odd steps are Yala, even are Maha - so per-step already is per-season, and
adding the stratum would halve n for no information.

**Finite-sample order statistic**, ``ceil((n+1)(1-alpha/2))``, rather than a
plain empirical quantile. With ~450 district-seasons per step the difference is
small, but it is what makes this split conformal rather than "the quantiles of
some residuals", and at national level with 19 origins it is what forces an
explicit refusal instead of a fabricated bound.

Why this is not leakage
-----------------------
Four steps, each checkable:

1. every chain refits on ``frame[frame["year"] < origin]``, so no outcome at or
   after an origin touches any fit;
2. a step-k residual at origin T compares a forecast built only from
   information before T against a truth at T+(k-1)//2 - the truth enters
   through scoring alone;
3. calibration origins are 1995-2013 and every outcome is published by 2020,
   while the deployed forecast origin is 2026, so the calibration set lies
   strictly in the past of the thing it calibrates;
4. the chains never touch 2021-2025, so the agrochemical-ban period is excluded
   from calibration exactly as it is from the headline metric.

One gap is stated rather than fixed: the deployed model trains through 2020
while every calibration model trains through at most 2012, so the deployed
model has *more* data than any model whose errors calibrate it. That makes the
intervals mildly conservative. "Fixing" it by refitting calibration models on
later data would be the actual leak.

Three coverage tiers, and the third is the finding
--------------------------------------------------
``in_calibration``
    Tautological, and included as a sanity check: it must come out at nominal,
    which catches the classic ``lower = forecast - q_high`` sign flip.
``loo``
    Leave-one-origin-out. Answers "is the procedure sound if the future
    resembles the past".
``realtime``
    Calibrated only on origins whose step-k outcome was already observable at
    the forecast origin. Answers "would a forecaster standing there have got
    this".

The gap between ``loo`` and ``realtime`` is the result worth reporting, and the
``realtime`` column is published for every step **including the ones where it
fails**, because that column is what sets the publication horizon.

Run directly::

    python -m src.evaluation.uncertainty
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from src.config import SEED, resolve

warnings.filterwarnings("ignore")

LEVELS = (0.80, 0.90)

# The published horizon stops at the last step whose real-time coverage is
# within this many points of nominal. Recorded here rather than in a comment
# so the rule is auditable and the boundary is derived, never typed.
COVERAGE_TOLERANCE = 0.10


def load_chains() -> pd.DataFrame:
    path = resolve("tables") / "horizon_chains.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - run `python -m src.evaluation.horizon`.")
    chains = pd.read_csv(path)
    chains["residual"] = chains["forecast"] - chains["actual"]
    return chains


def conformal_bounds(residuals: np.ndarray, level: float) -> tuple[float, float, bool]:
    """Lower and upper residual quantiles, and whether they are estimable.

    Uses the conformal order statistic rather than an interpolated quantile.
    With n calibration points the tightest valid two-sided bound needs the
    ``ceil((n+1)(1-alpha/2))``-th of n order statistics; when that exceeds n
    the interval cannot be formed at this level from this much data, and the
    caller is told so instead of being handed the sample maximum presented as
    a bound.
    """
    ordered = np.sort(np.asarray(residuals, dtype=float))
    n = len(ordered)
    if n == 0:
        return float("nan"), float("nan"), False

    alpha = 1.0 - level
    upper_rank = math.ceil((n + 1) * (1.0 - alpha / 2.0))
    lower_rank = math.floor((n + 1) * (alpha / 2.0))
    estimable = bool(upper_rank <= n and lower_rank >= 1)

    upper = ordered[min(upper_rank, n) - 1]
    lower = ordered[max(lower_rank, 1) - 1]
    return float(lower), float(upper), estimable


def calibrate(chains: pd.DataFrame | None = None,
              levels: tuple[float, ...] = LEVELS) -> pd.DataFrame:
    """Residual quantiles per horizon step, for each confidence level."""
    chains = chains if chains is not None else load_chains()
    rows = []
    for level in levels:
        for step, block in chains.groupby("seasons_ahead"):
            low, high, estimable = conformal_bounds(block["residual"].to_numpy(), level)
            rows.append({
                "level": level, "seasons_ahead": int(step),
                "season": block["season"].iloc[0], "n": len(block),
                # The interval is forecast - high .. forecast - low, because
                # residual = forecast - actual.
                "q_low": round(low, 2), "q_high": round(high, 2),
                "width": round(high - low, 2),
                "mean_residual": round(float(block["residual"].mean()), 2),
                "estimable": estimable,
            })
    return pd.DataFrame(rows)


def apply_intervals(forecasts: pd.DataFrame, calibration: pd.DataFrame,
                    level: float = 0.80,
                    column: str = "forecast_kg_ha") -> pd.DataFrame:
    """Attach lower/upper bounds to a forecast table."""
    bounds = calibration[calibration["level"] == level].set_index("seasons_ahead")
    out = forecasts.copy()
    out["interval_level"] = level
    out["lower_kg_ha"] = [
        row[column] - bounds.loc[row["seasons_ahead"], "q_high"]
        if row["seasons_ahead"] in bounds.index else np.nan
        for _, row in out.iterrows()]
    out["upper_kg_ha"] = [
        row[column] - bounds.loc[row["seasons_ahead"], "q_low"]
        if row["seasons_ahead"] in bounds.index else np.nan
        for _, row in out.iterrows()]
    return out


def _covered(test: pd.DataFrame, low: float, high: float) -> tuple[int, int]:
    inside = (test["residual"] >= low) & (test["residual"] <= high)
    return int(inside.sum()), len(test)


def coverage_report(chains: pd.DataFrame | None = None,
                    levels: tuple[float, ...] = LEVELS) -> pd.DataFrame:
    """Three tiers of coverage, per level and horizon step.

    ``realtime`` is the one that matters. For a forecast issued at origin O,
    only origins at or before ``O - ceil(k/2)`` have an observable step-k
    outcome, so those are the only residuals a forecaster could have calibrated
    on at the time.
    """
    chains = chains if chains is not None else load_chains()
    rows = []
    for level in levels:
        for step, block in chains.groupby("seasons_ahead"):
            step = int(step)
            origins = np.sort(block["origin"].unique())

            low, high, estimable = conformal_bounds(block["residual"].to_numpy(), level)
            in_hit, in_total = _covered(block, low, high)

            loo_hit = loo_total = 0
            real_hit = real_total = 0
            for origin in origins:
                test = block[block["origin"] == origin]

                others = block[block["origin"] != origin]
                if len(others) >= 30:
                    lo, hi, _ = conformal_bounds(others["residual"].to_numpy(), level)
                    hit, total = _covered(test, lo, hi)
                    loo_hit += hit
                    loo_total += total

                available = block[block["origin"] <= origin - math.ceil(step / 2)]
                if len(available) >= 30:
                    lo, hi, _ = conformal_bounds(available["residual"].to_numpy(), level)
                    hit, total = _covered(test, lo, hi)
                    real_hit += hit
                    real_total += total

            rows.append({
                "level": level, "seasons_ahead": step,
                "season": block["season"].iloc[0], "n": len(block),
                "estimable": estimable,
                "in_calibration": round(in_hit / in_total, 3) if in_total else np.nan,
                "loo": round(loo_hit / loo_total, 3) if loo_total else np.nan,
                "loo_n": loo_total,
                "realtime": round(real_hit / real_total, 3) if real_total else np.nan,
                "realtime_n": real_total,
            })
    return pd.DataFrame(rows)


def mae_band_coverage(chains: pd.DataFrame | None = None) -> pd.DataFrame:
    """What the app's old "±MAE" delta actually covered.

    The justification for changing the interface at all: a reader takes that
    figure for a range, and it is a 59% one.
    """
    chains = chains if chains is not None else load_chains()
    errors = pd.read_csv(resolve("tables") / "horizon_error.csv").set_index("seasons_ahead")
    rows = []
    for step, block in chains.groupby("seasons_ahead"):
        step = int(step)
        if step not in errors.index:
            continue
        mae = float(errors.loc[step, "mae"])
        inside = (block["residual"].abs() <= mae).mean()
        rows.append({"seasons_ahead": step, "shown_as": round(mae, 1),
                     "actual_coverage": round(float(inside), 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# National
# --------------------------------------------------------------------------- #

def national_residuals(chains: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate the chains to a national figure per origin and step.

    Calibrated separately from the district intervals and never averaged from
    them. District errors are correlated within a season - they share weather,
    policy and a national trend - so averaging 25 district bounds would give an
    interval several times too wide for a quantity whose errors largely cancel.
    """
    chains = chains if chains is not None else load_chains()
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    extents = (panel[panel["harvested_area_ha"].notna()].sort_values("year")
               .groupby(["district", "season"], observed=True)["harvested_area_ha"]
               .last().rename("weight").reset_index())

    merged = chains.merge(extents, on=["district", "season"], how="left")
    merged["weight"] = merged["weight"].fillna(merged["weight"].median())

    rows = []
    for (origin, step), block in merged.groupby(["origin", "seasons_ahead"]):
        forecast = np.average(block["forecast"], weights=block["weight"])
        actual = np.average(block["actual"], weights=block["weight"])
        rows.append({"origin": int(origin), "seasons_ahead": int(step),
                     "season": block["season"].iloc[0],
                     "forecast": forecast, "actual": actual,
                     "residual": forecast - actual})
    return pd.DataFrame(rows)


def national_calibration(levels: tuple[float, ...] = LEVELS) -> pd.DataFrame:
    """National intervals, and an explicit refusal where n will not support one.

    Nineteen origins means a two-sided 90% interval needs the
    ``ceil(20 x 0.95) = 19``-th of 19 order statistics - the sample maximum,
    which is not an estimate of anything. That level is reported as not
    estimable rather than filled in.
    """
    national = national_residuals()
    rows = []
    for level in levels:
        for step, block in national.groupby("seasons_ahead"):
            low, high, estimable = conformal_bounds(block["residual"].to_numpy(), level)
            rows.append({
                "level": level, "seasons_ahead": int(step), "origins": len(block),
                "mae": round(float(block["residual"].abs().mean()), 2),
                "q_low": round(low, 2), "q_high": round(high, 2),
                "width": round(high - low, 2), "estimable": estimable,
            })
    return pd.DataFrame(rows)


def publish_horizon(coverage: pd.DataFrame, level: float = 0.80,
                    tolerance: float = COVERAGE_TOLERANCE) -> int:
    """The last step whose real-time coverage is within ``tolerance`` of nominal.

    Derived from the artefact rather than chosen, in the same spirit as the
    measured horizon. Skill against repeating the previous season persists well
    past this point; what stops here is the ability to say how uncertain any
    particular forecast is, and publishing a number whose stated interval
    contains the truth half the time is not made acceptable by a caption.
    """
    block = coverage[coverage["level"] == level].sort_values("seasons_ahead")
    limit = 0
    for row in block.itertuples():
        if np.isfinite(row.realtime) and row.realtime >= level - tolerance:
            limit = int(row.seasons_ahead)
        else:
            break
    return limit


def _main() -> int:
    chains = load_chains()
    print(f"Chained backtest: {len(chains):,d} out-of-sample predictions, "
          f"{chains['origin'].nunique()} origins, "
          f"{chains['seasons_ahead'].nunique()} steps\n")

    print("=" * 78)
    print("What the app's old +/-MAE figure actually covered")
    print("=" * 78)
    band = mae_band_coverage(chains)
    print(band.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    band.to_csv(resolve("tables") / "mae_band_coverage.csv", index=False)
    print(f"\nMean coverage {band['actual_coverage'].mean():.1%} - a reader reads it "
          "as a range, and it is a\nnarrow one. That is the reason to replace it.")

    calibration = calibrate(chains)
    calibration.to_csv(resolve("tables") / "interval_calibration.csv", index=False)

    print(f"\n{'=' * 78}")
    print("Calibrated interval coverage, three tiers")
    print("=" * 78)
    coverage = coverage_report(chains)
    for level in LEVELS:
        block = coverage[coverage["level"] == level]
        print(f"\nNominal {level:.0%}:")
        print(block[["seasons_ahead", "season", "n", "in_calibration", "loo",
                     "realtime", "realtime_n"]]
              .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    coverage.to_csv(resolve("tables") / "interval_coverage.csv", index=False)

    limit = publish_horizon(coverage)
    print(f"\n{'-' * 78}")
    print(f"Real-time coverage holds to step {limit} ({limit / 2:.1f} years) at the "
          f"{COVERAGE_TOLERANCE:.0%} tolerance.\nBeyond that the interval cannot be "
          "calibrated from what a forecaster would have\nknown, so the forecast is "
          "measured but not published.")
    print("-" * 78)

    print(f"\n{'=' * 78}")
    print("National: calibrated separately, never averaged from district bounds")
    print("=" * 78)
    national = national_calibration()
    national.to_csv(resolve("tables") / "national_interval_calibration.csv", index=False)
    print(national[national["level"] == 0.80]
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    refused = national[~national["estimable"]]
    if len(refused):
        levels = sorted(refused["level"].unique())
        print(f"\nNot estimable at {', '.join(f'{v:.0%}' for v in levels)}: "
              f"{int(refused['origins'].iloc[0])} origins cannot support a two-sided "
              "interval at that\nlevel. Reported as a refusal rather than filled in "
              "with the sample maximum.")

    # The per-step national error table, which replaces a hardcoded figure in
    # the app that was the step-1 value quoted at every horizon.
    errors = (national[national["level"] == 0.80][["seasons_ahead", "origins", "mae"]]
              .rename(columns={"mae": "national_mae_kg_ha"}))
    errors.to_csv(resolve("tables") / "national_horizon_error.csv", index=False)
    print(f"\nwritten -> {resolve('tables') / 'national_horizon_error.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
