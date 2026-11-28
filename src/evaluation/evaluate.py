"""Turns the results grid into answers to RQ1-RQ3, plus error and shock analysis.

RQ1  How accurately can district-season paddy yield be predicted?
RQ2  Does adding seasonal weather improve on a historical-yield baseline?
RQ3  Which features contribute most?

Also produces the error analysis the report needs - per district, per season,
per zone - and the 2021+ agrochemical-ban stress results, which are reported
separately and were never used to select anything.

Run directly::

    python -m src.evaluation.evaluate
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import CFG, SEED, TARGET, resolve
from src.features.build import FEATURE_VARIANTS, SCENARIOS, feature_columns
from src.models.estimators import baseline_predictions
from src.models.train import load_splits, metrics
from src.visualization.style import BLUE, ORANGE, AQUA, INK_MUTED, INK_SECONDARY, ZONE_COLORS, ZONE_ORDER, apply_style, save, tidy

import matplotlib.pyplot as plt

PRIMARY_TARGET_MODE = "change"
PRIMARY_SCENARIO = "A"
PRIMARY_VARIANT = "agriculture_weather"


def load_estimator(target_mode: str, scenario: str, variant: str, model: str):
    artefact = resolve("models") / f"{target_mode}_{scenario}_{variant}_{model}.joblib"
    return joblib.load(artefact)


def results() -> pd.DataFrame:
    return pd.read_csv(resolve("tables") / "model_results.csv")


# --------------------------------------------------------------------------- #
# RQ1 - headline accuracy
# --------------------------------------------------------------------------- #

def rq1_table(grid: pd.DataFrame) -> pd.DataFrame:
    """Headline comparison on the test period, primary configuration only."""
    test = grid[grid["split"] == "test"]
    baselines = test[test["model"].str.startswith("baseline")]
    models = test[
        (test["target_mode"] == PRIMARY_TARGET_MODE)
        & (test["scenario"] == PRIMARY_SCENARIO)
        & (test["variant"] == PRIMARY_VARIANT)
    ]

    table = pd.concat([baselines, models], ignore_index=True)[
        ["model", "n", "mae", "rmse", "r2", "mape"]
    ].sort_values("mae")

    best_baseline = baselines["mae"].min()
    table["skill_vs_baseline"] = 1 - table["mae"] / best_baseline
    table.to_csv(resolve("tables") / "rq1_headline.csv", index=False)
    return table


# --------------------------------------------------------------------------- #
# RQ2 - does weather help?
# --------------------------------------------------------------------------- #

def rq2_table(grid: pd.DataFrame) -> pd.DataFrame:
    """Agriculture-only vs agriculture+weather, every model and scenario."""
    test = grid[(grid["split"] == "test") & (grid["target_mode"] == PRIMARY_TARGET_MODE)]
    pivot = test.pivot_table(
        index=["scenario", "model"], columns="variant", values="mae"
    ).dropna().reset_index()

    pivot["mae_change"] = pivot["agriculture_weather"] - pivot["agriculture_only"]
    pivot["pct_improvement"] = -100 * pivot["mae_change"] / pivot["agriculture_only"]
    pivot["weather_helps"] = pivot["mae_change"] < 0
    pivot.to_csv(resolve("tables") / "rq2_weather_ablation.csv", index=False)
    return pivot


def scenario_cost(grid: pd.DataFrame) -> pd.DataFrame:
    """What forecasting early (A) costs relative to estimating after the fact (B)."""
    test = grid[
        (grid["split"] == "test")
        & (grid["target_mode"] == PRIMARY_TARGET_MODE)
        & (grid["variant"] == PRIMARY_VARIANT)
    ]
    pivot = test.pivot_table(index="model", columns="scenario", values="mae").dropna().reset_index()
    pivot["cost_of_forecasting_early"] = pivot["A"] - pivot["B"]
    pivot["pct_cost"] = 100 * pivot["cost_of_forecasting_early"] / pivot["B"]
    pivot.to_csv(resolve("tables") / "scenario_a_vs_b.csv", index=False)
    return pivot


def target_mode_effect(grid: pd.DataFrame) -> pd.DataFrame:
    """What modelling the change rather than the level bought, per model."""
    test = grid[
        (grid["split"] == "test")
        & (grid["scenario"] == PRIMARY_SCENARIO)
        & (grid["variant"] == PRIMARY_VARIANT)
    ]
    pivot = test.pivot_table(index="model", columns="target_mode", values="mae").dropna().reset_index()
    pivot["improvement"] = pivot["level"] - pivot["change"]
    pivot["pct_improvement"] = 100 * pivot["improvement"] / pivot["level"]
    pivot.to_csv(resolve("tables") / "target_mode_effect.csv", index=False)
    return pivot


# --------------------------------------------------------------------------- #
# RQ3 - what drives the predictions
# --------------------------------------------------------------------------- #

def rq3_permutation_importance(model: str = "xgboost") -> pd.DataFrame:
    """Permutation importance on the test split.

    Preferred over a tree's built-in impurity importance, which is biased
    toward high-cardinality and continuous features - with 25 one-hot district
    columns in play that bias would be material.
    """
    splits = load_splits()
    bundle = load_estimator(PRIMARY_TARGET_MODE, PRIMARY_SCENARIO, PRIMARY_VARIANT, model)
    estimator, columns = bundle["estimator"], bundle["columns"]
    test = splits["test"]

    result = permutation_importance(
        estimator, test[columns], test[TARGET],
        n_repeats=30, random_state=SEED, scoring="neg_mean_absolute_error",
    )
    table = (
        pd.DataFrame(
            {"feature": columns, "importance": result.importances_mean, "std": result.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    table.to_csv(resolve("tables") / f"rq3_permutation_importance_{model}.csv", index=False)
    return table


def rq3_shap(model: str = "xgboost") -> pd.DataFrame | None:
    """SHAP values for the final model, on the test split.

    Explains the *change* from last season's yield, since that is what the
    primary models predict - arguably the more useful question in any case ("why is
    this season expected to differ from the last one?").
    """
    try:
        import shap
    except ImportError:
        print("  shap not installed - skipping")
        return None

    splits = load_splits()
    bundle = load_estimator(PRIMARY_TARGET_MODE, PRIMARY_SCENARIO, PRIMARY_VARIANT, model)
    estimator, columns = bundle["estimator"], bundle["columns"]

    pipeline = estimator.estimator_ if hasattr(estimator, "estimator_") else estimator
    preprocessor, regressor = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]

    test = splits["test"]
    matrix = preprocessor.transform(test[columns])
    names = list(preprocessor.get_feature_names_out())

    explainer = shap.TreeExplainer(regressor)
    values = explainer.shap_values(matrix)

    table = (
        pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    table.to_csv(resolve("tables") / f"rq3_shap_{model}.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    top = table.head(15).iloc[::-1]
    ax.barh(top["feature"], top["mean_abs_shap"], color=BLUE, height=0.72)
    ax.set_title(f"SHAP feature importance ({model}, Scenario {PRIMARY_SCENARIO})\n"
                 f"mean |SHAP| on the predicted change in yield")
    ax.set_xlabel("mean |SHAP| (kg/ha)")
    ax.tick_params(axis="y", labelsize=7.5)
    tidy(ax)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    save(fig, "fig09_shap_importance.png")
    return table


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #

def error_analysis(model: str = "linear_regression") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test-period error broken down by district and by season/zone."""
    splits = load_splits()
    bundle = load_estimator(PRIMARY_TARGET_MODE, PRIMARY_SCENARIO, PRIMARY_VARIANT, model)
    test = splits["test"].copy()
    test["predicted"] = bundle["estimator"].predict(test[bundle["columns"]])
    test["abs_error"] = (test[TARGET] - test["predicted"]).abs()
    test["baseline_abs_error"] = (test[TARGET] - test["yield_ma3"].fillna(test["prev_yield"])).abs()

    by_district = (
        test.groupby("district", observed=True)
        .agg(
            n=("abs_error", "size"),
            climate_zone=("climate_zone", "first"),
            mae=("abs_error", "mean"),
            baseline_mae=("baseline_abs_error", "mean"),
            mean_yield=(TARGET, "mean"),
        )
        .reset_index()
    )
    by_district["skill"] = 1 - by_district["mae"] / by_district["baseline_mae"]
    by_district = by_district.sort_values("mae", ascending=False)
    by_district.to_csv(resolve("tables") / "error_by_district.csv", index=False)

    by_group = (
        test.groupby(["climate_zone", "season"], observed=True)
        .agg(n=("abs_error", "size"), mae=("abs_error", "mean"), baseline_mae=("baseline_abs_error", "mean"))
        .reset_index()
    )
    by_group["skill"] = 1 - by_group["mae"] / by_group["baseline_mae"]
    by_group.to_csv(resolve("tables") / "error_by_zone_season.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    order = by_district.sort_values("mae")
    ax.barh(order["district"], order["mae"],
            color=[ZONE_COLORS.get(z, INK_MUTED) for z in order["climate_zone"]], height=0.72)
    ax.set_title(f"Test-period error by district ({model}, Scenario {PRIMARY_SCENARIO})")
    ax.set_xlabel("MAE (kg/ha)")
    ax.tick_params(axis="y", labelsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=ZONE_COLORS[z]) for z in ZONE_ORDER]
    ax.legend(handles, ZONE_ORDER, title="Climatic zone", loc="lower right")
    tidy(ax)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    save(fig, "fig10_error_by_district.png")

    return by_district, by_group


def significance(n_bootstrap: int = 20_000) -> pd.DataFrame:
    """Paired bootstrap confidence intervals on MAE differences.

    With only 196 test observations, a raw MAE ordering is not evidence that
    one model is better than another - the differences have to be shown to
    exceed sampling noise. Errors are paired by observation (the same 196
    district-seasons for every model), so the bootstrap resamples observations
    and recomputes the *difference* in MAE, which removes the variance shared
    between models.

    A 95% interval that excludes zero is reported as significant; one that
    straddles zero means the models are indistinguishable on this test set,
    however different their point estimates look.
    """
    rng = np.random.default_rng(SEED)
    splits = load_splits()
    test = splits["test"]
    columns = feature_columns(PRIMARY_SCENARIO, PRIMARY_VARIANT)

    predictions = {}
    for model in ("linear_regression", "xgboost", "random_forest"):
        bundle = load_estimator(PRIMARY_TARGET_MODE, PRIMARY_SCENARIO, PRIMARY_VARIANT, model)
        predictions[model] = bundle["estimator"].predict(test[columns])
    for name, values in baseline_predictions(test).items():
        predictions[f"baseline: {name}"] = values

    actual = test[TARGET].to_numpy(dtype=float)
    errors = {name: np.abs(actual - np.asarray(values, dtype=float)) for name, values in predictions.items()}

    best_baseline = min(
        (k for k in errors if k.startswith("baseline")), key=lambda k: errors[k].mean()
    )
    comparisons = [(m, best_baseline) for m in ("linear_regression", "xgboost", "random_forest")]
    comparisons.append(("linear_regression", "xgboost"))

    rows = []
    for left, right in comparisons:
        difference = errors[left] - errors[right]
        index = rng.integers(0, len(difference), (n_bootstrap, len(difference)))
        means = difference[index].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        rows.append(
            {
                "model": left,
                "compared_with": right,
                "mae_difference": round(float(difference.mean()), 1),
                "ci_low": round(float(low), 1),
                "ci_high": round(float(high), 1),
                "significant": bool((low < 0) == (high < 0)),
                "better": left if difference.mean() < 0 else right,
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(resolve("tables") / "significance_tests.csv", index=False)
    return table


def stress_results(grid: pd.DataFrame) -> pd.DataFrame:
    """Performance on the 2021+ agrochemical-ban years, reported separately."""
    stress = grid[grid["split"] == "stress_test"]
    keep = stress[
        stress["model"].str.startswith("baseline")
        | (
            (stress["target_mode"] == PRIMARY_TARGET_MODE)
            & (stress["scenario"] == PRIMARY_SCENARIO)
            & (stress["variant"] == PRIMARY_VARIANT)
        )
    ]
    table = keep[["model", "n", "mae", "rmse", "r2"]].sort_values("mae").reset_index(drop=True)
    table.to_csv(resolve("tables") / "stress_test_results.csv", index=False)
    return table


def _main() -> int:
    apply_style()
    grid = results()

    print("=" * 84)
    print(f"RQ1  Accuracy on the held-out test period "
          f"{CFG['split']['test']['start']}-{CFG['split']['test']['end']}")
    print(f"     (Scenario {PRIMARY_SCENARIO}, {PRIMARY_VARIANT}, {PRIMARY_TARGET_MODE} target)")
    print("=" * 84)
    print(rq1_table(grid).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    print("\n" + "=" * 84)
    print("     Is the difference real? Paired bootstrap, 95% CI on MAE difference")
    print("=" * 84)
    sig = significance()
    for _, row in sig.iterrows():
        verdict = "SIGNIFICANT" if row["significant"] else "not significant"
        print(f"  {row['model']:<18} vs {row['compared_with']:<26} "
              f"{row['mae_difference']:>+7.1f} kg/ha  "
              f"95% CI [{row['ci_low']:+.1f}, {row['ci_high']:+.1f}]  {verdict}")

    print("\n" + "=" * 84)
    print("RQ2  Does adding seasonal weather improve prediction?")
    print("=" * 84)
    rq2 = rq2_table(grid)
    print(rq2.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    helped = int(rq2["weather_helps"].sum())
    print(f"\n     Weather reduced MAE in {helped} of {len(rq2)} model-scenario combinations; "
          f"median change {rq2['pct_improvement'].median():+.2f}%")

    print("\n" + "=" * 84)
    print("Cost of forecasting early: Scenario A (mid-season) vs B (end-of-season)")
    print("=" * 84)
    print(scenario_cost(grid).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    print("\n" + "=" * 84)
    print("Effect of modelling the change rather than the level")
    print("=" * 84)
    print(target_mode_effect(grid).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    print("\n" + "=" * 84)
    print("RQ3  Feature contributions (permutation importance, test split)")
    print("=" * 84)
    for model in ("xgboost", "linear_regression"):
        table = rq3_permutation_importance(model)
        print(f"\n  {model} - top 10:")
        print(table.head(10).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    print("\n  SHAP:")
    shap_table = rq3_shap("xgboost")
    if shap_table is not None:
        print(shap_table.head(10).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    print("\n" + "=" * 84)
    print("Error analysis")
    print("=" * 84)
    by_district, by_group = error_analysis()
    print(by_district.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print()
    print(by_group.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    print("\n" + "=" * 84)
    print(f"Stress test: {CFG['split']['stress_test']['start']}-{CFG['split']['stress_test']['end']} "
          f"agrochemical-ban years (never used for selection)")
    print("=" * 84)
    print(stress_results(grid).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
