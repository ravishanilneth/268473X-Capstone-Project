"""Where weather actually earns its place, and where it does not.

D-16 and D-17 measured weather's contribution correctly and then drew a
conclusion the measurement could not support. What was measured: does adding
weather lower *mean* MAE across 1,236 district-seasons? Answer: no, not
significantly. What was concluded: weather does not matter. That does not
follow, and this module exists because the difference is large.

The reason is visible in one table. Grouping district-seasons by how far their
weather sits from that district-season's own normal, absolute error rises by
half in the tails while the pooled correlation stays near zero. A near-zero
linear correlation alongside a large tail effect is the signature of a
**threshold** relationship - which is exactly how heat stress and lodging work
agronomically. Averaging over a sample that is mostly normal seasons dilutes a
threshold effect to nothing.

So this module asks three questions the pooled test could not:

``extremity``
    Does error rise in meteorologically unusual seasons, and by how much?
    Split into what is knowable at the forecast cut-off and what is not, since
    only the former can ever inform a forecast.

``conditional value``
    Does adding weather help *on the rows where the mechanism predicts it
    should* - extreme seasons, rainfed districts, one season at a time? A null
    here would be a far stronger result than the pooled null, because it is the
    test the mechanism actually implies.

``dilution``
    Weather sits in one of four equally weighted ensemble members, so any
    weather effect is divided by four before it reaches the output. Is the
    weather member alone better than the ensemble on extreme rows?

Nothing here changes the deployed model. It measures, and the measurements
decide what changes later.

Run directly::

    python -m src.experiments.weather_value
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import SEED, TARGET, resolve
from src.features.build import ANCHOR
from src.models.search import (
    FIRST_ORIGIN,
    LAST_ORIGIN,
    feature_sets,
    load_frame,
    score,
)

warnings.filterwarnings("ignore")

# How far from a district-season's own normal counts as unusual. 1.5 sigma is
# roughly the outer 13% of seasons - rare enough to be a genuine tail, common
# enough that ~160 district-seasons land there and the estimate is not noise.
EXTREME_Z = 1.5
MILD_Z = 1.0

# Features worth reporting on. The x_ block is knowable at the cut-off; the xs_
# block covers the whole season and is knowable only afterwards. Keeping them
# side by side is the point: it separates "weather explains the error" from
# "weather could have provided advance warning".
KNOWABLE = ["x_rain_total", "x_rain_days", "x_max_dry_spell", "x_heavy_rain_days",
            "x_heat_stress_days", "x_temp_max", "x_rain_max_daily"]
UNKNOWABLE = ["xs_rain_total", "xs_rain_late", "xs_max_dry_spell",
              "xs_heavy_rain_days", "xs_heat_stress_days", "xs_rain_late_share"]


def district_season_z(frame: pd.DataFrame, column: str) -> pd.Series:
    """How far each row sits from its own district-season's normal.

    Standardising *within* district and season is what makes the question
    meaningful. A Wet-zone Yala receiving 900 mm is ordinary; a Dry-zone Yala
    receiving 900 mm is a flood. An absolute threshold would conflate the two
    and would mostly re-discover geography, which is what the raw rainfall
    correlation of -0.46 turned out to be.
    """
    grouped = frame.groupby(["district", "season"], observed=True)[column]
    return (frame[column] - grouped.transform("mean")) / grouped.transform("std").replace(0.0, np.nan)


def error_by_extremity(predictions: pd.DataFrame, frame: pd.DataFrame,
                       columns: list[str] | None = None,
                       seed: int = SEED) -> pd.DataFrame:
    """Absolute error in unusual seasons against error in normal ones.

    ``predictions`` is a backtest frame (origin/district/season/actual/
    predicted); every row is out of sample, so this is not an in-sample fit
    talking about itself.

    The confidence interval resamples **origins**, not rows. District-seasons
    within one origin share a year effect, so resampling rows would treat 49
    correlated observations as 49 independent ones and produce an interval far
    too narrow.
    """
    merged = predictions.rename(columns={"origin": "year"}).merge(
        frame, on=["district", "year", "season"], how="left", suffixes=("", "_frame"))
    merged["absolute_error"] = (merged["predicted"] - merged["actual"]).abs()

    rng = np.random.default_rng(seed)
    rows = []
    for column in (columns or KNOWABLE + UNKNOWABLE):
        if column not in merged.columns:
            continue
        subset = merged.dropna(subset=[column, "absolute_error"]).copy()
        if len(subset) < 200:
            continue
        subset["z"] = district_season_z(subset, column)
        subset = subset.dropna(subset=["z"])

        extreme = subset[subset["z"].abs() > EXTREME_Z]
        normal = subset[subset["z"].abs() <= 0.5]
        if len(extreme) < 30 or len(normal) < 30:
            continue

        # Bootstrap the difference of means, resampling origins independently
        # in each group - the two groups are different rows, so this is a
        # two-sample bootstrap and not a paired one.
        per_origin_extreme = extreme.groupby("year")["absolute_error"].mean().to_numpy()
        per_origin_normal = normal.groupby("year")["absolute_error"].mean().to_numpy()
        draws = (rng.choice(per_origin_extreme, (20_000, len(per_origin_extreme))).mean(axis=1)
                 - rng.choice(per_origin_normal, (20_000, len(per_origin_normal))).mean(axis=1))
        low, high = np.percentile(draws, [2.5, 97.5])

        rows.append({
            "feature": column,
            "knowable_at_cutoff": column.startswith("x_"),
            "n_extreme": len(extreme), "n_normal": len(normal),
            "mae_extreme": round(extreme["absolute_error"].mean(), 1),
            "mae_normal": round(normal["absolute_error"].mean(), 1),
            "pct_worse": round((extreme["absolute_error"].mean()
                                / normal["absolute_error"].mean() - 1) * 100, 1),
            "ci_low": round(float(low), 1), "ci_high": round(float(high), 1),
            "significant": bool((low < 0) == (high < 0)),
            # The pooled linear correlation, for contrast. A small value here
            # next to a large pct_worse is the threshold signature.
            "r_detrended": round(_detrended_correlation(subset, column), 3),
        })
    return pd.DataFrame(rows).sort_values("pct_worse", ascending=False).reset_index(drop=True)


def _detrended_correlation(subset: pd.DataFrame, column: str) -> float:
    """Correlation of the feature with yield, within district-season and detrended.

    Both controls matter. Without the within-district grouping the answer is
    geography; without detrending it is the secular rise in yield. The raw Yala
    rainfall correlation moves -0.461 -> +0.221 -> -0.006 as each is applied.
    """
    block = subset.dropna(subset=[TARGET]).copy()
    if len(block) < 50:
        return float("nan")
    grouped = block.groupby(["district", "season"], observed=True)
    residual_yield = block[TARGET] - grouped[TARGET].transform("mean")
    residual_feature = block[column] - grouped[column].transform("mean")
    trend = np.polyfit(block["year"], residual_yield, 1)
    return float(pd.Series(residual_yield - np.polyval(trend, block["year"]))
                 .corr(residual_feature))


def weather_unusualness(frame: pd.DataFrame, columns: list[str] | None = None,
                        how: str = "mean") -> pd.Series:
    """One scalar for "how meteorologically odd is this district-season".

    Three definitions were tried and all three are reported by
    :func:`composite_extremity`, so the choice is auditable rather than
    convenient:

    ``mean``
        Mean absolute z across the knowable features. Preferred *a priori*:
        each feature is a noisy proxy for one underlying thing, so averaging
        them is the standard way to raise signal-to-noise. This is the only
        definition that separates from zero, but it was also the one to prefer
        before looking.
    ``max``
        Largest absolute z. Rejected on construction, not on result: with seven
        features almost every row is extreme on at least one axis, which left
        only 19 rows in the "normal" group and made the comparison meaningless.
    ``count``
        How many axes exceed 1.5 sigma. Discards magnitude, and a season that
        is 3 sigma on one axis reads the same as one that is 1.6 sigma on one.

    Only the ``x_`` block is used. A composite including ``xs_`` columns would
    be a better predictor and a useless one, because it could not be computed
    when the forecast is issued.
    """
    usable = [c for c in (columns or KNOWABLE) if c in frame.columns]
    if not usable:
        return pd.Series(np.nan, index=frame.index)
    scores = pd.concat([district_season_z(frame, c).rename(c) for c in usable], axis=1).abs()
    if how == "max":
        return scores.max(axis=1)
    if how == "count":
        return (scores > EXTREME_Z).sum(axis=1).astype(float)
    return scores.mean(axis=1)


def composite_extremity(predictions: pd.DataFrame, frame: pd.DataFrame,
                        seed: int = SEED) -> pd.DataFrame:
    """Does *knowable* weather oddness predict error, as a composite?

    Individual features do not clear significance at this sample size - the
    largest, ``x_rain_total``, gives +17% with a CI of [-30, +107]. The question
    is whether averaging them recovers a signal that each one is too noisy to
    show on its own.

    Compares the most unusual 15% of district-seasons against the most ordinary
    50%, bootstrapping origins. The asymmetric split is deliberate: the tail is
    where the effect is expected, and a median split would put mildly-odd
    seasons in the "normal" group and blunt the contrast.
    """
    merged = predictions.rename(columns={"origin": "year"}).merge(
        frame, on=["district", "year", "season"], how="left", suffixes=("", "_frame"))
    merged["absolute_error"] = (merged["predicted"] - merged["actual"]).abs()
    merged = merged.dropna(subset=["absolute_error", "x_rain_total"])

    rng = np.random.default_rng(seed)
    rows = []
    for how in ("mean", "max", "count"):
        subset = merged.copy()
        subset["unusualness"] = weather_unusualness(subset, how=how)
        subset = subset.dropna(subset=["unusualness"])
        extreme = subset[subset["unusualness"] >= subset["unusualness"].quantile(0.85)]
        normal = subset[subset["unusualness"] <= subset["unusualness"].quantile(0.50)]
        if len(extreme) < 30 or len(normal) < 30:
            rows.append({"definition": how, "n_extreme": len(extreme),
                         "n_normal": len(normal), "usable": False,
                         "note": "groups too unbalanced to compare"})
            continue

        left = extreme.groupby("year")["absolute_error"].mean().to_numpy()
        right = normal.groupby("year")["absolute_error"].mean().to_numpy()
        draws = (rng.choice(left, (20_000, len(left))).mean(axis=1)
                 - rng.choice(right, (20_000, len(right))).mean(axis=1))
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append({
            "definition": how, "usable": True,
            "n_extreme": len(extreme), "n_normal": len(normal),
            "origins_extreme": int(extreme["year"].nunique()),
            "mae_extreme": round(extreme["absolute_error"].mean(), 1),
            "mae_normal": round(normal["absolute_error"].mean(), 1),
            "pct_worse": round((extreme["absolute_error"].mean()
                                / normal["absolute_error"].mean() - 1) * 100, 1),
            "ci_low": round(float(low), 1), "ci_high": round(float(high), 1),
            "significant": bool((low < 0) == (high < 0)), "note": "",
        })
    return pd.DataFrame(rows)


def extremity_bins(predictions: pd.DataFrame, frame: pd.DataFrame,
                   column: str = "x_rain_total") -> pd.DataFrame:
    """Error across the full extremity range, not just the tails.

    Reported because the shape matters for interpretation: a U with a heavier
    wet arm says excess rain is worse than deficit, which is the lodging and
    grain-damage mechanism rather than a drought one.
    """
    merged = predictions.rename(columns={"origin": "year"}).merge(
        frame, on=["district", "year", "season"], how="left", suffixes=("", "_frame"))
    merged["absolute_error"] = (merged["predicted"] - merged["actual"]).abs()
    subset = merged.dropna(subset=[column, "absolute_error"]).copy()
    subset["z"] = district_season_z(subset, column)
    subset = subset.dropna(subset=["z"])
    subset["band"] = pd.cut(
        subset["z"], [-np.inf, -EXTREME_Z, -MILD_Z, MILD_Z, EXTREME_Z, np.inf],
        labels=["very low", "low", "normal", "high", "very high"])
    table = (subset.groupby("band", observed=True)
             .agg(n=("absolute_error", "size"),
                  mae=("absolute_error", "mean"),
                  mean_yield=(TARGET, "mean"))
             .round(1).reset_index())
    table.insert(0, "feature", column)
    return table


# --------------------------------------------------------------------------- #
# The dilution question: how many members should carry weather?
# --------------------------------------------------------------------------- #

WEATHER_SET = "base + expanded + weather"

# Promotion order, fixed before running and justified by evidence rather than
# convenience. The ENSO ablation fitted every member on both
# "base + expanded lags" and "base + expanded + weather", which is a direct
# read of how much each one gains from weather in isolation:
#
#   xgboost_mae     314.86 with weather against 315.91 without   -1.05  helps
#   bayesian_ridge  314.60 against 312.50                        +2.10  hurts
#   huber           319.20 against 314.97                        +4.23  hurts
#
# So members are promoted best-first. Any other order would make a 2-member
# variant look worse than it needs to and would stack the comparison.
PROMOTION_ORDER = ["xgboost_mae", "bayesian_ridge", "huber"]


def ensemble_variants():
    """Deployed ensemble, then the same one with more members given weather.

    Yields (label, members) where members is the (label, set name, mode,
    estimator) tuple list ``EnsembleYieldModel`` expects. Only the feature-set
    name changes between variants; the estimators and target modes are
    untouched, so any difference measured is attributable to weather access
    alone.
    """
    from src.models.ensemble import _members

    base = _members()
    carriers = [label for label, set_name, _, _ in base if set_name == WEATHER_SET]

    variants = [(f"deployed ({len(carriers)} of 4 carry weather)", base)]
    promoted = list(carriers)
    for candidate in PROMOTION_ORDER:
        promoted.append(candidate)
        members = [(label, WEATHER_SET if label in promoted else set_name, mode, est)
                   for label, set_name, mode, est in base]
        variants.append((f"{len(promoted)} of 4 carry weather", members))

    # The floor: no member receives weather. Answers "is the one weather member
    # earning its place at all?", which is the other half of the question.
    stripped = [(label, "base + expanded lags" if set_name == WEATHER_SET else set_name,
                 mode, est) for label, set_name, mode, est in base]
    variants.insert(0, ("0 of 4 carry weather", stripped))
    return variants


def _backtest_ensemble(frame, sets, members):
    """Rolling-origin backtest of one ensemble variant, refitting per origin."""
    from src.models.ensemble import EnsembleYieldModel

    rows = []
    for origin in range(FIRST_ORIGIN, LAST_ORIGIN + 1):
        history = frame[frame["year"] < origin]
        current = frame[frame["year"] == origin]
        if len(history) < 200 or current.empty:
            continue
        model = EnsembleYieldModel(sets)
        model.fitted_ = []
        anchor = history[ANCHOR].to_numpy(dtype=float)
        actual = history[TARGET].to_numpy(dtype=float)
        for label, set_name, mode, estimator in members:
            from sklearn.base import clone
            from sklearn.pipeline import Pipeline

            from src.models.estimators import build_preprocessor

            columns = sets[set_name]
            pipeline = Pipeline([("preprocess", build_preprocessor(columns)),
                                 ("model", clone(estimator))])
            target = actual - anchor if mode == "change" else actual / anchor
            pipeline.fit(history[columns], target)
            model.fitted_.append((label, columns, mode, pipeline))

        rows.append(pd.DataFrame({
            "origin": origin, "district": current["district"].to_numpy(),
            "season": current["season"].to_numpy(),
            "actual": current[TARGET].to_numpy(),
            "predicted": model.predict(current)}))
    return pd.concat(rows, ignore_index=True)


def dilution_study(frame: pd.DataFrame | None = None, seed: int = SEED):
    """Does giving more ensemble members weather improve the forecast?

    Scored two ways, because the two answer different questions and D-26
    established that only the second is where weather has any claim:

    ``all rows``
        The headline. This is what the deployed system's accuracy would become.

    ``unusual seasons``
        The most meteorologically unusual 15% by the mean-|z| composite, which
        is the only knowable weather measure that separates from zero
        (+23.9%, CI [+24.9, +188.0]). If weather access helps anywhere, the
        mechanism says it is here.

    Primary comparison, declared before running: each variant against the
    deployed one-carrier ensemble, pooled, paired by origin, 20,000-sample
    bootstrap. The unusual-season split is reported alongside and is
    exploratory, since sub-setting after the fact is how false positives are
    manufactured.
    """
    frame = frame if frame is not None else load_frame()
    sets = feature_sets(frame)

    unusual = weather_unusualness(frame, how="mean")
    threshold = unusual.quantile(0.85)
    flagged = frame.loc[unusual >= threshold, ["district", "year", "season"]]
    flagged = set(map(tuple, flagged.to_numpy()))

    predictions, rows = {}, []
    for label, members in ensemble_variants():
        predicted = _backtest_ensemble(frame, sets, members)
        predictions[label] = predicted
        keys = [(d, y, s) for d, y, s in zip(predicted["district"],
                                             predicted["origin"], predicted["season"])]
        predicted = predicted.assign(unusual=[k in flagged for k in keys])
        rows.append({
            "variant": label,
            "carriers": sum(1 for _, set_name, _, _ in members if set_name == WEATHER_SET),
            "mae_all": round(score(predicted)["mae"], 2),
            "mae_unusual": round(score(predicted[predicted["unusual"]])["mae"], 2),
            "n_unusual": int(predicted["unusual"].sum()),
        })
    table = pd.DataFrame(rows)

    deployed = next(label for label in predictions if label.startswith("deployed"))
    rng = np.random.default_rng(seed)
    tests = []
    for label, predicted in predictions.items():
        if label == deployed:
            continue
        for subset, name in ((None, "all rows"), (flagged, "unusual seasons")):
            left, right = predicted, predictions[deployed]
            if subset is not None:
                def keep(f):
                    keys = zip(f["district"], f["origin"], f["season"])
                    return f[[k in subset for k in keys]]
                left, right = keep(left), keep(right)
            a = left.assign(e=(left.actual - left.predicted).abs()).groupby("origin").e.mean()
            b = right.assign(e=(right.actual - right.predicted).abs()).groupby("origin").e.mean()
            common = a.index.intersection(b.index)
            difference = (a.loc[common] - b.loc[common]).to_numpy()
            if len(difference) < 5:
                continue
            index = rng.integers(0, len(difference), (20_000, len(difference)))
            means = difference[index].mean(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            tests.append({
                "variant": label, "scored_on": name, "n": len(left),
                "delta_mae": round(float(difference.mean()), 2),
                "ci_low": round(float(low), 2), "ci_high": round(float(high), 2),
                "significant": bool((low < 0) == (high < 0)),
                "win_rate": round(float((difference < 0).mean()), 2),
            })
    return table, pd.DataFrame(tests)


def _main() -> int:
    frame = load_frame()
    predictions = pd.read_csv(resolve("tables") / "final_ensemble_backtest.csv")

    print("=" * 78)
    print("Does error rise in meteorologically unusual seasons?")
    print("=" * 78)
    print(f"Extremity is measured within each district-season, so 'unusual' means "
          f"unusual\nfor that district in that season - not merely wet or dry. "
          f"Threshold {EXTREME_Z} sigma.\n")

    table = error_by_extremity(predictions, frame)
    show = table[["feature", "knowable_at_cutoff", "n_extreme", "mae_extreme",
                  "mae_normal", "pct_worse", "ci_low", "ci_high", "significant",
                  "r_detrended"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    output = resolve("tables") / "weather_error_by_extremity.csv"
    table.to_csv(output, index=False)

    print("\nRead the last two columns together. A small detrended correlation "
          "beside a\nlarge percentage says the relationship is a threshold, not "
          "a slope - which is\nwhy a test on mean error found nothing.")

    print(f"\n{'=' * 78}")
    print("The shape of it, across the whole range")
    print("=" * 78)
    bins = pd.concat([extremity_bins(predictions, frame, c)
                      for c in ("x_rain_total", "xs_rain_late")
                      if c in frame.columns], ignore_index=True)
    print(bins.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    bins.to_csv(resolve("tables") / "weather_error_bins.csv", index=False)

    print(f"\n{'=' * 78}")
    print("The same question as a composite: is this season odd on the knowable axes?")
    print("=" * 78)
    print("Individual features are too noisy to separate from zero at 26 origins.\n"
          "All three composite definitions are reported so the choice is auditable.\n")
    composite = composite_extremity(predictions, frame)
    print(composite.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    composite.to_csv(resolve("tables") / "weather_composite_extremity.csv", index=False)

    separating = composite[composite["significant"].fillna(False).astype(bool)]
    if len(separating):
        row = separating.iloc[0]
        print(f"\nThe '{row['definition']}' composite separates: error "
              f"{row['pct_worse']:+.1f}% in the most unusual 15% of district-seasons, "
              f"CI [{row['ci_low']:+.0f}, {row['ci_high']:+.0f}] kg/ha, on "
              f"{row['origins_extreme']} origins - and knowable at the cut-off.")
    else:
        print("\nNo composite definition separates from zero. Weather extremity is "
              "not a usable risk signal at this sample size, and the interval work "
              "must not lean on it.")

    knowable = table[table["knowable_at_cutoff"] & table["significant"]]
    print(f"\nSignificant and knowable at the cut-off: {len(knowable)} of "
          f"{int(table['knowable_at_cutoff'].sum())} features.")
    if len(knowable):
        best = knowable.iloc[0]
        print(f"Strongest: {best['feature']} - error {best['pct_worse']:+.0f}% in "
              f"unusual seasons, CI [{best['ci_low']:+.0f}, {best['ci_high']:+.0f}] kg/ha.")
        print("That is a risk signal available when the forecast is issued, which is "
              "what\nmakes it usable rather than merely true.")

    print(f"\n{'=' * 78}")
    print("How many ensemble members should carry weather?")
    print("=" * 78)
    print("Only one of four does today, so any weather effect is averaged down to a\n"
          "quarter before it reaches the output. Members are promoted best-first,\n"
          "ordered by how much each gained from weather in isolation.\n")

    variants, comparisons = dilution_study(frame)
    print(variants.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    variants.to_csv(resolve("tables") / "weather_dilution.csv", index=False)

    print(f"\n{'-' * 78}")
    print("Each variant against the deployed ensemble, paired by origin")
    print("-" * 78)
    print("Negative delta_mae favours the variant.\n")
    print(comparisons.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    comparisons.to_csv(resolve("tables") / "weather_dilution_tests.csv", index=False)

    headline = comparisons[comparisons["scored_on"] == "all rows"]
    wins = headline[headline["significant"] & (headline["delta_mae"] < 0)]
    print(f"\n{'-' * 78}")
    if len(wins):
        best = wins.sort_values("delta_mae").iloc[0]
        print(f"VERDICT: {best['variant']} improves on the deployed ensemble by "
              f"{abs(best['delta_mae']):.2f} kg/ha,\nCI [{best['ci_low']:.2f}, "
              f"{best['ci_high']:.2f}]. Changing the deployed ensemble is justified, "
              "and must be\nrecorded as its own decision rather than folded in "
              "silently.")
    else:
        print("VERDICT: no variant significantly improves on the deployed ensemble.\n"
              "One weather-carrying member costs nothing measurable, and adding more\n"
              "does not help. The deployed ensemble stands.")
    print("-" * 78)

    print(f"\nwritten -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
