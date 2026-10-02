"""Rolling-origin backtesting: many test windows instead of one.

The single 2017-2020 test split gives one number per model, and with 196
observations the paired bootstrap showed XGBoost's apparent advantage over the
baseline was indistinguishable from noise. A single window also cannot reveal
whether a ranking is stable or an accident of which four years were held out.

This module retrains at every origin year: train on everything strictly before
year *t*, predict year *t*, advance, repeat. Each origin is an independent
out-of-sample test, so a model's score becomes a distribution across ~25 years
rather than a point estimate, and "model A beats baseline B" becomes a claim
with a win rate and a confidence interval behind it.

Design notes
------------
Expanding, not sliding, window
    Training uses all history before the origin rather than a fixed-length
    tail. Yield trends strongly upward, and discarding early history would
    shrink the training set to the point where the tree models cannot fit.

Shock years are backtested separately
    Origins from 2021 onward sit inside the agrochemical-ban period (D-09) and
    are reported as their own block, never pooled with the normal-period
    origins.

Hyperparameters are held fixed
    The values selected once on the 2013-2016 validation split are reused at
    every origin rather than re-tuned per origin. This is disclosed as a
    limitation: for origins before 2017 those three numbers were chosen with
    knowledge of later years. The effect is small - it is three hyperparameters,
    not training data - but it is not nothing, and re-tuning at every origin
    would multiply runtime by the size of the grid.

Run directly::

    python -m src.evaluation.backtest
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, SEED, TARGET, resolve
from src.features.build import FEATURE_VARIANTS, build_modelling_frame, feature_columns
from src.models.estimators import attach_baseline_references, baseline_predictions, build_model
from src.models.train import metrics
from src.models.tune import load_hyperparameters
from src.visualization.style import AQUA, BLUE, INK_MUTED, INK_SECONDARY, ORANGE, apply_style, save, tidy

import matplotlib.pyplot as plt

SCENARIO = "A"
TARGET_MODE = "change"
MODELS = ("linear_regression", "random_forest", "xgboost")
MODEL_COLORS = {"linear_regression": BLUE, "random_forest": ORANGE, "xgboost": AQUA}

# The first origin needs enough history behind it to fit a tree model.
FIRST_ORIGIN = 1995
SHOCK_START = CFG["split"]["stress_test"]["start"]


def run_backtest(verbose: bool = True) -> pd.DataFrame:
    """One train/predict cycle per origin year; returns per-origin metrics."""
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    frame = build_modelling_frame(panel)
    params = load_hyperparameters()

    origins = [y for y in range(FIRST_ORIGIN, int(frame["year"].max()) + 1)
               if (frame["year"] == y).sum() >= 20]

    records: list[dict] = []
    predictions: list[pd.DataFrame] = []

    def keep(origin, model, variant, frame_, actual, predicted):
        records.append(
            {"origin": origin, "variant": variant, "model": model,
             "n_train": len(frame_), **metrics(actual, predicted)}
        )

    for origin in origins:
        history = frame[frame["year"] < origin]
        current = frame[frame["year"] == origin]
        if len(history) < 200 or current.empty:
            continue

        # Baseline reference means come from history only, never the origin year.
        referenced = attach_baseline_references({"origin": current}, history)["origin"]

        for name, predicted in baseline_predictions(referenced).items():
            keep(origin, f"baseline: {name}", "-", history, referenced[TARGET], predicted)
            predictions.append(
                pd.DataFrame(
                    {"origin": origin, "model": f"baseline: {name}", "variant": "-",
                     "district": referenced["district"].to_numpy(),
                     "season": referenced["season"].to_numpy(),
                     "actual": referenced[TARGET].to_numpy(), "predicted": predicted}
                )
            )

        for variant in FEATURE_VARIANTS:
            columns = feature_columns(SCENARIO, variant)
            for model_name in MODELS:
                estimator = build_model(
                    model_name, columns, target_mode=TARGET_MODE, seed=SEED, params=params
                )
                estimator.fit(history[columns], history[TARGET])
                predicted = estimator.predict(current[columns])
                keep(origin, model_name, variant, history, current[TARGET], predicted)
                predictions.append(
                    pd.DataFrame(
                        {"origin": origin, "model": model_name, "variant": variant,
                         "district": current["district"].to_numpy(),
                         "season": current["season"].to_numpy(),
                         "actual": current[TARGET].to_numpy(), "predicted": predicted}
                    )
                )

        if verbose:
            print(f"  origin {origin}  train {len(history):>5,d} rows  test {len(current):>3,d} rows")

    results = pd.DataFrame(records)
    results["shock_period"] = results["origin"] >= SHOCK_START
    results.to_csv(resolve("tables") / "backtest_by_origin.csv", index=False)

    frame_predictions = pd.concat(predictions, ignore_index=True)
    frame_predictions["shock_period"] = frame_predictions["origin"] >= SHOCK_START
    frame_predictions.to_csv(resolve("tables") / "backtest_predictions.csv", index=False)
    return results


def pooled_metrics(shock: bool = False) -> pd.DataFrame:
    """MAE / RMSE / R2 / MAPE over every backtested prediction, pooled.

    Pooling across origins is what makes these comparable with the single-split
    headline numbers: the same metric definitions over a much larger and more
    representative out-of-sample set. The per-origin means reported by
    :func:`aggregate` answer a different question - typical performance in a
    given year - and R^2 in particular differs between the two, because within
    one year the variance being explained is cross-district only.
    """
    predictions = pd.read_csv(resolve("tables") / "backtest_predictions.csv")
    subset = predictions[predictions["shock_period"] == shock]

    rows = []
    for (model, variant), group in subset.groupby(["model", "variant"], observed=True):
        scored = metrics(group["actual"].to_numpy(), group["predicted"].to_numpy())
        rows.append({"model": model, "variant": variant,
                     "origins": group["origin"].nunique(), **scored})

    table = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    table.to_csv(resolve("tables") / f"backtest_pooled{'_shock' if shock else ''}.csv", index=False)
    return table


def aggregate(results: pd.DataFrame, shock: bool = False) -> pd.DataFrame:
    """Mean MAE across origins, with a bootstrap interval over origins."""
    rng = np.random.default_rng(SEED)
    subset = results[results["shock_period"] == shock]

    rows = []
    for (model, variant), group in subset.groupby(["model", "variant"], observed=True):
        values = group["mae"].to_numpy()
        index = rng.integers(0, len(values), (10_000, len(values)))
        means = values[index].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        rows.append(
            {
                "model": model,
                "variant": variant,
                "origins": len(values),
                "mean_mae": round(float(values.mean()), 1),
                "median_mae": round(float(np.median(values)), 1),
                "ci_low": round(float(low), 1),
                "ci_high": round(float(high), 1),
                "worst_origin_mae": round(float(values.max()), 1),
            }
        )
    table = pd.DataFrame(rows).sort_values("mean_mae").reset_index(drop=True)
    table.to_csv(resolve("tables") / f"backtest_aggregate{'_shock' if shock else ''}.csv", index=False)
    return table


def versus_baseline(results: pd.DataFrame, shock: bool = False) -> pd.DataFrame:
    """Paired comparison against the best baseline, at the origin level.

    Pairing by origin removes the year-to-year difficulty that every model
    shares, so what is left is the model's own contribution. The win rate says
    how often it helps; the interval says whether the average gain is real.
    """
    rng = np.random.default_rng(SEED)
    subset = results[results["shock_period"] == shock]

    baselines = subset[subset["model"].str.startswith("baseline")]
    best_name = baselines.groupby("model")["mae"].mean().idxmin()
    reference = baselines[baselines["model"] == best_name].set_index("origin")["mae"]

    rows = []
    for (model, variant), group in subset[~subset["model"].str.startswith("baseline")].groupby(
        ["model", "variant"], observed=True
    ):
        paired = group.set_index("origin")["mae"]
        common = paired.index.intersection(reference.index)
        difference = (paired.loc[common] - reference.loc[common]).to_numpy()

        index = rng.integers(0, len(difference), (10_000, len(difference)))
        means = difference[index].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])

        rows.append(
            {
                "model": model,
                "variant": variant,
                "vs": best_name,
                "origins": len(difference),
                "mean_mae_difference": round(float(difference.mean()), 1),
                "ci_low": round(float(low), 1),
                "ci_high": round(float(high), 1),
                "significant": bool((low < 0) == (high < 0)),
                "win_rate": round(float((difference < 0).mean()), 3),
            }
        )
    table = pd.DataFrame(rows).sort_values("mean_mae_difference").reset_index(drop=True)
    table.to_csv(resolve("tables") / f"backtest_vs_baseline{'_shock' if shock else ''}.csv", index=False)
    return table


def rq2_across_origins(results: pd.DataFrame) -> pd.DataFrame:
    """Does weather help, judged over every origin rather than one window?"""
    rng = np.random.default_rng(SEED)
    subset = results[(~results["shock_period"]) & (results["variant"] != "-")]
    pivot = subset.pivot_table(index=["model", "origin"], columns="variant", values="mae").dropna()

    rows = []
    for model, group in pivot.groupby(level="model"):
        difference = (group["agriculture_weather"] - group["agriculture_only"]).to_numpy()
        index = rng.integers(0, len(difference), (10_000, len(difference)))
        means = difference[index].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        rows.append(
            {
                "model": model,
                "origins": len(difference),
                "mean_mae_change": round(float(difference.mean()), 1),
                "ci_low": round(float(low), 1),
                "ci_high": round(float(high), 1),
                "significant": bool((low < 0) == (high < 0)),
                "win_rate": round(float((difference < 0).mean()), 3),
            }
        )
    table = pd.DataFrame(rows).sort_values("mean_mae_change").reset_index(drop=True)
    table.to_csv(resolve("tables") / "backtest_rq2.csv", index=False)
    return table


def figure(results: pd.DataFrame) -> None:
    """MAE per origin year, models against the strongest baseline."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.6))

    baselines = results[results["model"].str.startswith("baseline")]
    best_name = baselines[~baselines["shock_period"]].groupby("model")["mae"].mean().idxmin()
    reference = baselines[baselines["model"] == best_name].sort_values("origin")
    ax.plot(reference["origin"], reference["mae"], color=INK_MUTED, linewidth=1.8,
            linestyle="--", label=f"{best_name} (strongest baseline)")

    for model in MODELS:
        series = results[
            (results["model"] == model) & (results["variant"] == "agriculture_weather")
        ].sort_values("origin")
        ax.plot(series["origin"], series["mae"], color=MODEL_COLORS[model], label=model)

    ax.axvspan(SHOCK_START - 0.5, results["origin"].max() + 0.5, color="#f0efec", zorder=0)
    ax.annotate("agrochemical ban", xy=(SHOCK_START + 0.2, ax.get_ylim()[1] * 0.96),
                fontsize=7.5, color=INK_SECONDARY, va="top")

    ax.set_title("Rolling-origin backtest: one out-of-sample test per year")
    ax.set_xlabel("Origin year (trained on everything before it)")
    ax.set_ylabel("MAE (kg/ha)")
    ax.legend(loc="upper left", ncol=2)
    tidy(ax)
    save(fig, "fig11_backtest_by_origin.png")


def _main() -> int:
    print("Rolling-origin backtest (expanding window)")
    results = run_backtest()

    print("\n" + "=" * 92)
    print("NORMAL PERIOD - pooled over every backtested prediction (1995-2020)")
    print("=" * 92)
    print(pooled_metrics().to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    print("\n" + "=" * 92)
    print("NORMAL PERIOD - mean MAE across origins, 95% CI over origins")
    print("=" * 92)
    print(aggregate(results).to_string(index=False))

    print("\n" + "=" * 92)
    print("NORMAL PERIOD - paired against the strongest baseline, by origin")
    print("=" * 92)
    print(versus_baseline(results).to_string(index=False))

    print("\n" + "=" * 92)
    print("RQ2 across origins - does weather help?")
    print("=" * 92)
    print(rq2_across_origins(results).to_string(index=False))

    print("\n" + "=" * 92)
    print(f"SHOCK PERIOD ({SHOCK_START}+) - reported separately, pooled")
    print("=" * 92)
    print(pooled_metrics(shock=True).to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    figure(results)
    print(f"\nFigure -> {resolve('figures') / 'fig11_backtest_by_origin.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
