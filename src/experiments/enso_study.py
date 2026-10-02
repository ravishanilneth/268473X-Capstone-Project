"""Does ENSO see the weather the forecast cannot? The pre-registered test.

The hypothesis, the primary comparison, the threshold and the meaning of each
outcome were all fixed in ``docs/DECISIONS.md`` D-29 **before** the data was
fetched. This module runs what was registered and nothing else. Secondary
windows are reported but are explicitly barred from substituting for the
primary one, because choosing whichever window passed would be selection on
the outcome.

The chain under test has three links:

1. ENSO state at the cut-off predicts ripening-quarter rainfall.
2. Ripening-quarter rainfall affects yield. *Already established* - D-17
   measured r = -0.161 for Maha, and D-26 found +61% tail error.
3. A model given ENSO at the cut-off forecasts better than one without.

Link 1 is :func:`gate`, and it is the gate precisely because it is cheap and
decisive: if ENSO cannot see the quarter, link 3 cannot hold for any reason
this hypothesis proposes, and a significant link-3 result would more likely be
a multiple-comparison artefact than a finding.

:func:`analogue_years` runs regardless of the gate, because it answers a
different and simpler question that was asked directly: how has this system
actually performed in past El Nino and La Nina years?

Run directly::

    python -m src.experiments.enso_study
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import SEED, TARGET, resolve
from src.models.search import (
    FIRST_ORIGIN,
    LAST_ORIGIN,
    backtest_model,
    feature_sets,
    load_frame,
    score,
)

warnings.filterwarnings("ignore")

# Fixed in D-29 before any result was seen. D-17 measured the rain-to-yield
# link itself at r = -0.161; correlations multiply along a chain, so a proxy
# weaker than this implies an effective path under 0.025, which 26 origins
# cannot detect and which would not matter if they could.
GATE_THRESHOLD = 0.15
GATE_PRIMARY_SEASON = "Maha"
GATE_PRIMARY_FEATURE = "x_enso_cut3"
GATE_TARGET = "xs_rain_late"

# Reported alongside, never eligible to replace the primary test.
SECONDARY_FEATURES = ["x_enso_cut1", "x_enso_cut6", "x_enso_lag1",
                      "x_enso_pre3", "x_enso_prev_djf", "x_enso_trend"]


def enriched() -> pd.DataFrame:
    """Modelling frame with the national ENSO windows attached.

    Since the gate passed, ``weather_features.build()`` folds ENSO into
    ``weather_features.csv``, so the ordinary frame already carries it and no
    merge is needed. The fallback below exists for the case where the gate is
    being re-run against a frame built before that change - merging twice would
    otherwise produce ``_x``/``_y`` suffixed duplicates and silently break every
    column lookup in this module.
    """
    frame = load_frame()
    if GATE_PRIMARY_FEATURE in frame.columns:
        return frame

    path = resolve("interim") / "enso_seasonal.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - run `python -m src.data.enso` first.")
    enso = pd.read_csv(path)
    numeric = ["year", "season"] + [c for c in enso.columns
                                    if c.startswith(("x_enso", "xs_enso"))]
    return frame.merge(enso[numeric], on=["year", "season"], how="left",
                       validate="many_to_one")


def _residualise(block: pd.DataFrame, left: str, right: str):
    """Strip the district level and the time trend from both columns.

    Both controls are necessary and the reason is on record: the raw Yala
    rainfall-yield correlation moves -0.461 -> +0.221 -> -0.006 as the district
    level and then the time trend are removed. Without the first, the answer is
    geography; without the second, it is the secular rise in yield.

    Returns the two residual arrays plus the year of each row, so a cluster
    bootstrap can resample years without recomputing any of this.
    """
    usable = block.dropna(subset=[left, right, "year"])
    if len(usable) < 40:
        return None

    grouped = usable.groupby(["district", "season"], observed=True)
    years = usable["year"].to_numpy(dtype=float)
    residuals = []
    for column in (left, right):
        centred = (usable[column] - grouped[column].transform("mean")).to_numpy(dtype=float)
        centred = centred - np.polyval(np.polyfit(years, centred, 1), years)
        residuals.append(centred)
    return residuals[0], residuals[1], years


def _within_detrended(block: pd.DataFrame, left: str, right: str) -> tuple[float, int]:
    """Correlation of two columns, within district-season and detrended."""
    prepared = _residualise(block, left, right)
    if prepared is None:
        return float("nan"), len(block.dropna(subset=[left, right]))
    residual_left, residual_right, _ = prepared
    if residual_left.std() == 0 or residual_right.std() == 0:
        return float("nan"), len(residual_left)
    return float(np.corrcoef(residual_left, residual_right)[0, 1]), len(residual_left)


def _bootstrap_correlation(block: pd.DataFrame, left: str, right: str,
                           seed: int = SEED, draws: int = 5_000) -> tuple[float, float]:
    """CI on the correlation, resampling **years** rather than rows.

    A national index is constant across districts by construction, so within
    any one year all 25 rows carry the same predictor value. Resampling rows
    would treat 25 copies of one observation as 25 independent ones and give an
    interval far too narrow; the effective sample size is the number of years,
    and the interval has to say so.

    The residualisation is computed once on the full sample and the bootstrap
    then resamples year clusters of those residuals. Re-residualising inside
    every draw is the textbook-purer choice and was the first implementation,
    but it rebuilt a DataFrame per draw and took longer than the rest of this
    module combined. The practical cost is that the interval is very slightly
    optimistic, which matters little for a threshold comparison and is noted
    rather than hidden.
    """
    prepared = _residualise(block, left, right)
    if prepared is None:
        return float("nan"), float("nan")
    residual_left, residual_right, years = prepared

    unique_years = np.unique(years)
    if len(unique_years) < 8:
        return float("nan"), float("nan")
    # Row indices grouped by year, so a draw is a concatenation of whole years.
    by_year = [np.flatnonzero(years == year) for year in unique_years]

    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    for index in range(draws):
        chosen = rng.integers(0, len(by_year), len(by_year))
        rows = np.concatenate([by_year[pick] for pick in chosen])
        left_draw, right_draw = residual_left[rows], residual_right[rows]
        if left_draw.std() == 0 or right_draw.std() == 0:
            estimates[index] = np.nan
            continue
        estimates[index] = np.corrcoef(left_draw, right_draw)[0, 1]

    estimates = estimates[np.isfinite(estimates)]
    if len(estimates) < 100:
        return float("nan"), float("nan")
    return tuple(np.percentile(estimates, [2.5, 97.5]))


def gate(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Link 1: does ENSO at the cut-off predict the ripening quarter?

    Returns one row per (season, ENSO window), with the primary comparison
    flagged so it cannot be confused with the secondary ones afterwards.
    """
    frame = frame if frame is not None else enriched()
    features = [GATE_PRIMARY_FEATURE] + SECONDARY_FEATURES

    rows = []
    for season in ("Maha", "Yala"):
        block = frame[frame["season"] == season]
        for feature in features:
            if feature not in block.columns or GATE_TARGET not in block.columns:
                continue
            value, n = _within_detrended(block, feature, GATE_TARGET)
            is_primary = (season == GATE_PRIMARY_SEASON
                          and feature == GATE_PRIMARY_FEATURE)
            low, high = (_bootstrap_correlation(block, feature, GATE_TARGET)
                         if is_primary or feature == GATE_PRIMARY_FEATURE
                         else (float("nan"), float("nan")))
            rows.append({
                "season": season, "enso_window": feature,
                "predicts": GATE_TARGET, "n": n,
                "r": round(value, 3) if np.isfinite(value) else np.nan,
                "ci_low": round(low, 3) if np.isfinite(low) else np.nan,
                "ci_high": round(high, 3) if np.isfinite(high) else np.nan,
                "meets_threshold": bool(np.isfinite(value)
                                        and abs(value) >= GATE_THRESHOLD),
                "role": "PRIMARY (pre-registered)" if is_primary else "secondary",
            })
    return pd.DataFrame(rows)


def zubair_replication(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """ENSO against yield directly, per season - the published sign reversal.

    Zubair (2002) reports El Nino raising Maha production and depressing Yala.
    If that mechanism operates here, the two seasons must carry **opposite
    signs**. A pooled correlation would average them toward zero, which is one
    of the two reasons D-29 requires the seasons be reported separately.
    """
    frame = frame if frame is not None else enriched()
    rows = []
    for season in ("Maha", "Yala"):
        block = frame[frame["season"] == season]
        value, n = _within_detrended(block, GATE_PRIMARY_FEATURE, TARGET)
        low, high = _bootstrap_correlation(block, GATE_PRIMARY_FEATURE, TARGET)
        rows.append({
            "season": season, "n": n,
            "r_enso_vs_yield": round(value, 3) if np.isfinite(value) else np.nan,
            "ci_low": round(low, 3) if np.isfinite(low) else np.nan,
            "ci_high": round(high, 3) if np.isfinite(high) else np.nan,
            "expected_sign": "+" if season == "Maha" else "-",
        })
    table = pd.DataFrame(rows)
    signs = table["r_enso_vs_yield"].dropna()
    table.attrs["signs_oppose"] = bool(len(signs) == 2 and signs.iloc[0] * signs.iloc[1] < 0)
    return table


def analogue_years(frame: pd.DataFrame | None = None,  # noqa: ARG001
                   seed: int = SEED) -> pd.DataFrame:
    """How the deployed system actually performed in past ENSO years.

    Independent of the gate, and the direct answer to the question that started
    this: will the forecast fail in an El Nino?

    Scored on the rolling-origin backtest, so every prediction is out of
    sample. The comparison is **two-sample** rather than paired: El Nino years
    and neutral years are different years, so ``search.paired_test`` does not
    apply and using it would be a silent error.

    Mean signed bias matters more than absolute error here. If ENSO shifts the
    forecast in a consistent direction, that is a correctable bias; if it only
    inflates the spread, it is not.
    """
    predictions = pd.read_csv(resolve("tables") / "final_ensemble_backtest.csv")
    # The phase labels are read from the seasonal table rather than the
    # modelling frame on purpose: they are strings, and anything string-valued
    # is deliberately kept out of the frame so it can never reach
    # models.build_preprocessor's median imputer.
    labels = pd.read_csv(resolve("interim") / "enso_seasonal.csv")[
        ["year", "season", "enso_state", "enso_peak_state", GATE_PRIMARY_FEATURE]]
    merged = predictions.rename(columns={"origin": "year"}).merge(
        labels, on=["year", "season"], how="left", validate="many_to_one")
    merged["absolute_error"] = (merged["predicted"] - merged["actual"]).abs()
    # Repo convention (metrics_by_aggregation bias_kg_ha): positive means the
    # model under-forecast.
    merged["bias"] = merged["actual"] - merged["predicted"]

    rng = np.random.default_rng(seed)
    rows = []
    for classification in ("enso_state", "enso_peak_state"):
        block = merged.dropna(subset=[classification])
        for season in ("Maha", "Yala"):
            seasonal = block[block["season"] == season]
            neutral = seasonal[seasonal[classification] == "Neutral"]
            for phase in ("El Nino", "La Nina", "Neutral"):
                group = seasonal[seasonal[classification] == phase]
                if group.empty:
                    continue
                low = high = float("nan")
                if phase != "Neutral" and not neutral.empty:
                    left = group.groupby("year")["absolute_error"].mean().to_numpy()
                    right = neutral.groupby("year")["absolute_error"].mean().to_numpy()
                    if len(left) >= 3 and len(right) >= 3:
                        draws = (rng.choice(left, (20_000, len(left))).mean(axis=1)
                                 - rng.choice(right, (20_000, len(right))).mean(axis=1))
                        low, high = np.percentile(draws, [2.5, 97.5])
                rows.append({
                    "classified_by": classification, "season": season, "phase": phase,
                    "origins": int(group["year"].nunique()), "n": len(group),
                    "mae": round(group["absolute_error"].mean(), 1),
                    "bias_under_forecast": round(group["bias"].mean(), 1),
                    "vs_neutral_ci_low": round(low, 1) if np.isfinite(low) else np.nan,
                    "vs_neutral_ci_high": round(high, 1) if np.isfinite(high) else np.nan,
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Link 3 - the confirmatory ablation
# --------------------------------------------------------------------------- #

# The four arms. A1 is the control: it is exactly the feature set the deployed
# ensemble's weather member uses today, which is why feature_sets() keeps
# x_enso out of it.
ARMS = {
    "A0 agriculture only": "base + expanded lags",
    "A1 + weather (CONTROL)": "base + expanded + weather",
    "A2 + enso, no weather": "base + expanded + enso",
    "A3 + weather + enso": "base + expanded + weather + enso",
}

# Fixed in D-29. Everything else in the output is labelled exploratory.
PRIMARY_ARMS = ("A3 + weather + enso", "A1 + weather (CONTROL)")


def _members():
    """The four estimators that actually constitute the deployed ensemble.

    Deliberately not the sixteen-model zoo. D-23 records a comparison that went
    wrong for exactly that reason: four arms times sixteen models times three
    season views is 192 tests, of which roughly ten clear 5% by chance.
    """
    import lightgbm as lgb
    from sklearn.linear_model import BayesianRidge, HuberRegressor
    from xgboost import XGBRegressor

    return [
        ("huber", "change", HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=1000)),
        ("bayesian_ridge", "change", BayesianRidge()),
        ("xgboost_mae", "change",
         XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=3,
                      objective="reg:absoluteerror", subsample=0.8,
                      colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
                      tree_method="hist")),
        ("lightgbm_mae", "ratio",
         lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                           min_child_samples=15, objective="mae",
                           random_state=SEED, n_jobs=-1, verbose=-1)),
    ]


def paired_test_by_season(left: pd.DataFrame, right: pd.DataFrame,
                          season: str | None = None, seed: int = SEED) -> dict:
    """Paired bootstrap on the MAE difference, optionally within one season.

    The per-season split is not a nicety. ``search.paired_test`` averages
    absolute error over every row in an origin before differencing, so an
    effect that helps Maha by 15 kg/ha and hurts Yala by 15 nets to zero and
    reports as "no effect". Given that the gate found ENSO predicts Maha's
    ripening quarter three times as strongly as Yala's, a pooled-only reading
    is the single most likely way for this experiment to reach a false null.
    """
    if season is not None:
        left = left[left["season"] == season]
        right = right[right["season"] == season]
    if left.empty or right.empty:
        return {"n": 0}

    rng = np.random.default_rng(seed)
    a = left.assign(e=(left.actual - left.predicted).abs()).groupby("origin").e.mean()
    b = right.assign(e=(right.actual - right.predicted).abs()).groupby("origin").e.mean()
    common = a.index.intersection(b.index)
    difference = (a.loc[common] - b.loc[common]).to_numpy()
    if len(difference) < 5:
        return {"n": len(left)}

    index = rng.integers(0, len(difference), (20_000, len(difference)))
    means = difference[index].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "n": len(left), "origins": len(common),
        "delta_mae": round(float(difference.mean()), 2),
        "ci_low": round(float(low), 2), "ci_high": round(float(high), 2),
        "significant": bool((low < 0) == (high < 0)),
        "win_rate": round(float((difference < 0).mean()), 2),
    }


def ablation(frame: pd.DataFrame | None = None) -> tuple:
    """Does a model given ENSO forecast better than one without?

    Returns (per-arm scores, per-comparison tests). Every arm is backtested on
    the same rolling origins, so the arms are paired by construction.
    """
    from src.models.ensemble import EnsembleYieldModel

    frame = frame if frame is not None else enriched()
    sets = feature_sets(frame)

    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    rows = []
    for arm, set_name in ARMS.items():
        columns = sets[set_name]
        for label, mode, estimator in _members():
            from sklearn.base import clone

            predicted = backtest_model(frame, columns, clone(estimator), mode)
            predictions[(arm, label)] = predicted
            rows.append({"arm": arm, "model": label, "features": len(columns),
                         **score(predicted)})

        # The ensemble itself, fitted per origin exactly as the deployed one is.
        #
        # Each member asks for its own feature set *by name*, so an arm is
        # applied by rebinding the name the weather-carrying member uses rather
        # than by handing over a single column list. The other three members
        # keep their own sets untouched, which is the point: the arms differ
        # only in what the one weather member sees.
        #
        # That also means any ENSO effect reaches the ensemble diluted to about
        # a quarter, since the four members are averaged with equal weight. The
        # member-level rows above are therefore the sharper test, and the
        # ensemble row is what the deployed system would actually do.
        arm_sets = {**sets, "base + expanded + weather": columns}
        ensemble_rows = []
        for origin in range(FIRST_ORIGIN, LAST_ORIGIN + 1):
            history = frame[frame["year"] < origin]
            current = frame[frame["year"] == origin]
            if len(history) < 200 or current.empty:
                continue
            model = EnsembleYieldModel(arm_sets).fit(history)
            ensemble_rows.append(pd.DataFrame({
                "origin": origin, "district": current["district"].to_numpy(),
                "season": current["season"].to_numpy(),
                "actual": current[TARGET].to_numpy(),
                "predicted": model.predict(current)}))
        if ensemble_rows:
            combined = pd.concat(ensemble_rows, ignore_index=True)
            predictions[(arm, "ENSEMBLE")] = combined
            rows.append({"arm": arm, "model": "ENSEMBLE", "features": len(columns),
                         **score(combined)})

    scores = pd.DataFrame(rows)

    treatment, control = PRIMARY_ARMS
    tests = []
    for label in [m[0] for m in _members()] + ["ENSEMBLE"]:
        if (treatment, label) not in predictions or (control, label) not in predictions:
            continue
        for season in (None, "Maha", "Yala"):
            result = paired_test_by_season(
                predictions[(treatment, label)], predictions[(control, label)], season)
            is_primary = label in ("lightgbm_mae", "ENSEMBLE") and season is None
            tests.append({
                "model": label, "season": season or "pooled",
                "comparison": f"{treatment} vs {control}",
                "role": "PRIMARY (pre-registered)" if is_primary else "exploratory",
                **result,
            })
    return scores, pd.DataFrame(tests), predictions


def _main() -> int:
    frame = enriched()
    print(f"Modelling frame joined to ENSO: {len(frame):,d} rows, "
          f"{frame[GATE_PRIMARY_FEATURE].notna().sum():,d} with a cut-off window\n")

    print("=" * 78)
    print("THE GATE (pre-registered in D-29)")
    print("=" * 78)
    print(f"Does {GATE_PRIMARY_FEATURE}, known at the cut-off, predict "
          f"{GATE_TARGET} - the\nripening-quarter rain that D-17 identified as "
          f"the weather that matters?\n")
    print(f"Threshold fixed in advance: |r| >= {GATE_THRESHOLD} for "
          f"{GATE_PRIMARY_SEASON}.\n")

    table = gate(frame)
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    table.to_csv(resolve("tables") / "enso_gate.csv", index=False)

    primary = table[table["role"].str.startswith("PRIMARY")]
    print(f"\n{'-' * 78}")
    if primary.empty:
        print("VERDICT: the primary comparison could not be computed.")
        verdict = "uncomputable"
    else:
        row = primary.iloc[0]
        r, low, high = row["r"], row["ci_low"], row["ci_high"]
        excludes_zero = np.isfinite(low) and np.isfinite(high) and (low < 0) == (high < 0)
        print(f"PRIMARY: r = {r:+.3f}, CI [{low:+.3f}, {high:+.3f}], n = {int(row['n'])}")
        if row["meets_threshold"] and excludes_zero:
            verdict = "PASS"
            print("VERDICT: PASS - the chain is intact. Proceed to the ablation as "
                  "the\nconfirmatory test, with the per-season interactions D-29 requires.")
        elif row["meets_threshold"]:
            verdict = "SUGGESTIVE"
            print("VERDICT: SUGGESTIVE - meets the threshold but the interval covers "
                  "zero.\nRun the ablation as exploratory; do not change the deployed "
                  "ensemble on it.")
        else:
            verdict = "FAIL"
            print(f"VERDICT: FAIL - |r| < {GATE_THRESHOLD}. The chain is broken at its "
                  "first link.\nPer D-29 the ablation becomes a recorded confirmation "
                  "only, and the deployed\nmodel does not change whatever it shows.")
    print(f"{'-' * 78}")

    print("\nSecondary windows are shown above for completeness. D-29 bars them from "
          "\nsubstituting for the primary test: picking whichever passed would be "
          "selection\non the outcome.")

    print(f"\n{'=' * 78}")
    print("Zubair (2002) replication - the seasons should carry opposite signs")
    print("=" * 78)
    replication = zubair_replication(frame)
    print(replication.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    replication.to_csv(resolve("tables") / "enso_zubair_replication.csv", index=False)
    print(f"\nSigns oppose as the literature predicts: "
          f"{replication.attrs['signs_oppose']}")

    print(f"\n{'=' * 78}")
    print("Analogue years - how this system has actually done in ENSO years")
    print("=" * 78)
    print("Independent of the gate. Two-sample comparison against neutral years,\n"
          "since these are different years rather than paired observations.\n")
    analogues = analogue_years(frame)
    print(analogues.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    analogues.to_csv(resolve("tables") / "enso_analogue_years.csv", index=False)

    if verdict not in {"PASS", "SUGGESTIVE"}:
        print("\nThe gate did not pass, so per D-29 the ablation below is a recorded "
              "confirmation\nonly and cannot change the deployed model whatever it shows.")

    print(f"\n{'=' * 78}")
    print("LINK 3 - the confirmatory ablation")
    print("=" * 78)
    print("Four arms on identical rolling origins. A1 is the control: exactly the\n"
          "feature set the deployed ensemble uses today.\n")

    scores, tests, _ = ablation(frame)
    print(scores.pivot_table(index="model", columns="arm", values="mae")
          .round(2).to_string())
    scores.to_csv(resolve("tables") / "enso_ablation.csv", index=False)

    print(f"\n{'-' * 78}")
    print("A3 (weather + enso) against A1 (weather only), paired by origin")
    print("-" * 78)
    print("Negative delta_mae favours ENSO. Maha and Yala are reported separately\n"
          "because a pooled test would cancel an effect that reverses by season.\n")
    columns = ["model", "season", "role", "n", "origins", "delta_mae",
               "ci_low", "ci_high", "significant", "win_rate"]
    print(tests[[c for c in columns if c in tests.columns]]
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    tests.to_csv(resolve("tables") / "enso_ablation_by_season.csv", index=False)

    primary = tests[tests["role"].str.startswith("PRIMARY")]
    wins = primary[primary["significant"].fillna(False).astype(bool)
                   & (primary["delta_mae"] < 0)]
    print(f"\n{'-' * 78}")
    if len(wins):
        print(f"VERDICT: {len(wins)} of {len(primary)} pre-registered comparisons "
              "favour ENSO significantly.\nPer D-29 the deployed ensemble may now be "
              "changed, and that change must be\nrecorded as its own decision rather "
              "than folded in silently.")
    else:
        print(f"VERDICT: no pre-registered comparison favours ENSO significantly "
              f"(0 of {len(primary)}).\nPer D-29 the deployed ensemble does NOT change. "
              "The gate result stands as a\nfinding about the climate system; it did "
              "not convert into forecast skill at\nthis sample size.")
    print("-" * 78)

    print(f"\nverdict={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
