"""Report-ready metrics, in absolute and normalised form.

Every figure quoted in the report should come from here rather than be
transcribed by hand, so the report and the code cannot drift apart.

Absolute vs normalised
----------------------
MAE and RMSE are *defined* in the units of the target - there is no
dimensionless version of them. What is usually meant by "dimensionless error"
is one of two different things:

* A genuinely normalised metric - MAPE, nRMSE, R2, NSE, Willmott's d. These are
  scale-free by construction and are what allow comparison across studies.
* Scaling the target to 0-1 before fitting, so MAE and RMSE come out as small
  numbers. That is not a different metric; it is the same error divided by the
  target's range. It makes results look better without making them better, and
  any reader can multiply it back. ``mae_minmax`` and ``rmse_minmax`` are
  provided only so this project's figures can be compared with papers that
  report in that convention - notably Munasinghe et al. (2024), whose hybrid
  MAE of 0.0006 corresponds to about 3.3 kg/ha on this target's range.

The convention this project reports in is absolute units with the normalised
value alongside: *RMSE 421.5 kg/ha (nRMSE 11.2%)*. That is standard in the
crop-yield literature, and nRMSE carries an established interpretation scale
(Jamieson et al., 1991): <10% excellent, 10-20% good, 20-30% fair, >30% poor.

Run directly::

    python -m src.evaluation.metrics
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TARGET, resolve

# Jamieson et al. (1991), widely used for crop-model nRMSE.
NRMSE_BANDS = ((10.0, "excellent"), (20.0, "good"), (30.0, "fair"), (np.inf, "poor"))


def nrmse_band(nrmse_pct: float) -> str:
    """Interpretation band for a normalised RMSE percentage."""
    for threshold, label in NRMSE_BANDS:
        if nrmse_pct < threshold:
            return label
    return "poor"


def full_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray | None = None,
) -> dict[str, float | str]:
    """Every metric this project reports, from one aligned pair of arrays.

    ``baseline`` must be predictions for the *same rows*, so the skill score is
    a like-for-like comparison. Computing skill against a baseline averaged over
    a different set of rows inflates it - averaging the moving-average baseline
    over all 31 origins rather than the 26 normal-period ones turns a true 7.4%
    into an apparent 18.5%, because the baseline collapses during the
    agrochemical-ban years.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    keep = ~(np.isnan(actual) | np.isnan(predicted))
    actual, predicted = actual[keep], predicted[keep]

    error = actual - predicted
    mean, spread = actual.mean(), actual.max() - actual.min()
    sd = actual.std(ddof=1)

    mae = float(np.abs(error).mean())
    rmse = float(np.sqrt((error ** 2).mean()))
    residual_ss = float((error ** 2).sum())
    total_ss = float(((actual - mean) ** 2).sum())

    results: dict[str, float | str] = {
        "n": int(len(actual)),
        "observed_mean": round(float(mean), 1),
        "observed_sd": round(float(sd), 1),
        # Absolute - carry the target's units
        "mae_kg_ha": round(mae, 2),
        "rmse_kg_ha": round(rmse, 2),
        "bias_kg_ha": round(float(error.mean()), 2),
        # Normalised - dimensionless
        "mape_pct": round(float((np.abs(error) / actual).mean() * 100), 2),
        "nmae_pct": round(mae / mean * 100, 2),
        "nrmse_mean_pct": round(rmse / mean * 100, 2),
        "nrmse_range_pct": round(rmse / spread * 100, 2),
        "rsr": round(rmse / sd, 3),
        "r2": round(1 - residual_ss / total_ss, 3),
        "nse": round(1 - residual_ss / total_ss, 3),
        "willmott_d": round(
            1 - residual_ss / float(((np.abs(predicted - mean) + np.abs(actual - mean)) ** 2).sum()), 3
        ),
        # Accuracy-style framings. Regression has no right/wrong answers to
        # count, so "accuracy" here means one of three defensible things:
        #   accuracy_pct        100 - MAPE, the usual forecasting convention.
        #                       Note it can go negative for a very poor model,
        #                       so it is not a true accuracy in the classification
        #                       sense - it is a readable restatement of MAPE.
        #   variance_explained  R2 expressed as a percentage.
        #   within_N_pct        share of forecasts landing within N% of actual.
        #                       The one a planner can act on: "how often is this
        #                       close enough to be useful?"
        "accuracy_pct": round(100 - float((np.abs(error) / actual).mean() * 100), 2),
        "variance_explained_pct": round((1 - residual_ss / total_ss) * 100, 1),
        "within_5pct": round(float((np.abs(error) / actual <= 0.05).mean() * 100), 1),
        "within_10pct": round(float((np.abs(error) / actual <= 0.10).mean() * 100), 1),
        "within_15pct": round(float((np.abs(error) / actual <= 0.15).mean() * 100), 1),
        "within_20pct": round(float((np.abs(error) / actual <= 0.20).mean() * 100), 1),
        # Same errors expressed on a 0-1 scaled target, for cross-paper comparison only
        "mae_minmax": round(mae / spread, 4),
        "rmse_minmax": round(rmse / spread, 4),
    }
    results["nrmse_band"] = nrmse_band(float(results["nrmse_mean_pct"]))

    if baseline is not None:
        baseline = np.asarray(baseline, dtype=float)[keep]
        baseline_mae = float(np.abs(actual - baseline).mean())
        results["baseline_mae_kg_ha"] = round(baseline_mae, 2)
        results["skill_vs_baseline_pct"] = round((1 - mae / baseline_mae) * 100, 2)

    return results


def _baseline_for(frame: pd.DataFrame) -> np.ndarray:
    """Moving-average baseline aligned to the given prediction rows."""
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    from src.features.build import build_modelling_frame

    modelling = build_modelling_frame(panel)
    modelling["baseline"] = modelling["yield_ma3"].fillna(modelling["prev_yield"])
    merged = frame.merge(
        modelling[["district", "season", "year", "baseline"]],
        left_on=["district", "season", "origin"],
        right_on=["district", "season", "year"],
        how="left",
    )
    return merged["baseline"].to_numpy()


def report_metrics(predictions: pd.DataFrame, label: str = "model") -> pd.Series:
    """Full metric set for one predictions frame (columns: actual, predicted)."""
    baseline = _baseline_for(predictions) if "origin" in predictions.columns else None
    values = full_metrics(predictions["actual"], predictions["predicted"], baseline)
    return pd.Series(values, name=label)


def aggregation_levels() -> pd.DataFrame:
    """The same forecasts scored at district, zone and national granularity.

    Nothing is re-fitted. The district-level predictions are simply summed to a
    coarser level, area-weighted by harvested extent, and scored there.

    This matters because roughly two-thirds of year-on-year yield movement is
    *idiosyncratic* - specific to one district-season and uncorrelated with the
    rest of the country. Idiosyncratic errors are as often positive as negative,
    so they cancel when districts are combined. Accuracy rises from 91.5% at
    district-season level to 96.8% for a national annual figure using the very
    same model, which is direct confirmation that the district-level error is
    noise rather than bias.

    It also matters for how the system is used. A national or zonal production
    estimate is the more policy-relevant output for agricultural planning, and
    this is the level at which the model is genuinely accurate.
    """
    from src.models.search import load_frame

    backtest = pd.read_csv(resolve("tables") / "final_ensemble_backtest.csv")
    frame = load_frame()
    merged = backtest.merge(
        frame[["district", "season", "year", "climate_zone", "harvested_area_ha"]],
        left_on=["origin", "district", "season"],
        right_on=["year", "district", "season"], how="left",
    )
    merged["weight"] = merged["harvested_area_ha"].fillna(merged["harvested_area_ha"].median())

    def aggregate(keys: list[str]) -> pd.DataFrame:
        return merged.groupby(keys).apply(
            lambda d: pd.Series({
                "actual": float(np.average(d["actual"], weights=d["weight"])),
                "predicted": float(np.average(d["predicted"], weights=d["weight"])),
            }),
            include_groups=False,
        ).reset_index()

    levels = {
        "district x season": merged[["actual", "predicted"]],
        "climate zone x season": aggregate(["origin", "season", "climate_zone"]),
        "national x season": aggregate(["origin", "season"]),
        "national, both seasons": aggregate(["origin"]),
    }

    rows = {name: pd.Series(full_metrics(d["actual"], d["predicted"]), name=name)
            for name, d in levels.items()}
    return pd.DataFrame(rows).T


def comparison_table() -> pd.DataFrame:
    """Every model this project reports, scored on identical rows."""
    from src.models.search import backtest_model, feature_sets, load_frame, model_zoo

    frame = load_frame()
    sets = feature_sets(frame)
    base = sets["base"]

    rows = {}
    final = pd.read_csv(resolve("tables") / "final_ensemble_backtest.csv")
    rows["Final ensemble (4 models)"] = report_metrics(final, "Final ensemble (4 models)")

    zoo = model_zoo()
    for label, key in [("Linear Regression", "ols"),
                       ("Random Forest", "random_forest"),
                       ("XGBoost", "xgboost")]:
        result = backtest_model(frame, base, zoo[key], "change")
        rows[label] = report_metrics(result, label)

    baseline_frame = final[["origin", "district", "season", "actual"]].copy()
    baseline_frame["predicted"] = _baseline_for(baseline_frame)
    rows["Baseline: 3-season moving average"] = report_metrics(
        baseline_frame, "Baseline: 3-season moving average")

    table = pd.DataFrame(rows).T
    return table.sort_values("mae_kg_ha")


def _main() -> int:
    table = comparison_table()
    output = resolve("tables") / "metrics_report.csv"
    table.to_csv(output)

    headline = ["n", "accuracy_pct", "within_10pct", "mae_kg_ha", "rmse_kg_ha", "r2",
                "nrmse_mean_pct", "nrmse_band", "skill_vs_baseline_pct"]
    print("=" * 96)
    print("REPORT-READY METRICS - rolling-origin backtest, 26 origins (1995-2020)")
    print("=" * 96)
    print(table[headline].to_string())

    best = table.index[0]
    print("\n" + "=" * 96)
    print(f"FULL METRIC SET - {best}")
    print("=" * 96)
    row = table.loc[best]
    print(f"  Absolute (units of the target)")
    print(f"    MAE                          {row['mae_kg_ha']:>10} kg/ha")
    print(f"    RMSE                         {row['rmse_kg_ha']:>10} kg/ha")
    print(f"    bias                         {row['bias_kg_ha']:>10} kg/ha")
    print(f"  Normalised (dimensionless)")
    print(f"    MAPE                         {row['mape_pct']:>10} %")
    print(f"    nMAE  (/mean)                {row['nmae_pct']:>10} %")
    print(f"    nRMSE (/mean)                {row['nrmse_mean_pct']:>10} %   -> {row['nrmse_band']}")
    print(f"    nRMSE (/range)               {row['nrmse_range_pct']:>10} %")
    print(f"    RSR   (RMSE/sd)              {row['rsr']:>10}")
    print(f"    R2 / NSE                     {row['r2']:>10}")
    print(f"    Willmott's d                 {row['willmott_d']:>10}")
    print(f"    skill vs baseline            {row['skill_vs_baseline_pct']:>10} %")
    print(f"  Accuracy-style")
    print(f"    accuracy (100 - MAPE)        {row['accuracy_pct']:>10} %")
    print(f"    variance explained (R2)      {row['variance_explained_pct']:>10} %")
    print(f"    within  5% of actual         {row['within_5pct']:>10} % of forecasts")
    print(f"    within 10% of actual         {row['within_10pct']:>10} % of forecasts")
    print(f"    within 15% of actual         {row['within_15pct']:>10} % of forecasts")
    print(f"    within 20% of actual         {row['within_20pct']:>10} % of forecasts")
    print(f"  Paper-comparison convention (0-1 scaled target)")
    print(f"    MAE  scaled                  {row['mae_minmax']:>10}")
    print(f"    RMSE scaled                  {row['rmse_minmax']:>10}")

    print(f"\n  Suggested wording for the report:")
    print(f"    \"The final ensemble achieves {row['accuracy_pct']:.1f}% accuracy "
          f"(MAPE {row['mape_pct']:.1f}%) with RMSE {row['rmse_kg_ha']:,.1f} kg/ha")
    print(f"     (nRMSE {row['nrmse_mean_pct']:.1f}%), MAE {row['mae_kg_ha']:,.1f} kg/ha and "
          f"R2 {row['r2']:.3f}. {row['within_10pct']:.0f}% of district-season")
    print(f"     forecasts fall within 10% of the observed yield.\"")
    print(f"\n  nRMSE bands (Jamieson et al., 1991): <10% excellent, 10-20% good, "
          f"20-30% fair, >30% poor")

    print("\n" + "=" * 96)
    print("SAME FORECASTS, SCORED AT COARSER GRANULARITY (nothing re-fitted)")
    print("=" * 96)
    levels = aggregation_levels()
    columns = ["n", "accuracy_pct", "within_10pct", "mae_kg_ha", "rmse_kg_ha", "r2", "nrmse_mean_pct"]
    print(levels[columns].to_string())
    levels.to_csv(resolve("tables") / "metrics_by_aggregation.csv")
    print("\n  District errors are idiosyncratic, so they cancel when districts are combined.")
    print("  That they cancel is itself evidence the district-level error is noise, not bias.")

    print(f"\n  written -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
