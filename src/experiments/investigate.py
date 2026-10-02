"""Backtest experiments answering three open questions.

1. Do agronomically-informed weather features recover the signal that season
   totals missed? (``src/weather_features.py`` established that the signal is
   there: residuals from the agriculture-only model still correlate with
   weather at r = -0.155 for rainfall, p < 0.0001.)
2. Does restricting training to recent years help? Yield levels, varieties and
   irrigation infrastructure have all changed since the 1980s, so old seasons
   may describe a different system.
3. Does dropping the pre-2009 civil-war period improve matters?

Every question is answered by rolling-origin backtest, not by a single split,
because the single split already gave a wrong answer once (D-11).

Run directly::

    python -m src.experiments.investigate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, SEED, TARGET, resolve
from src.features.build import (
    CATEGORICAL,
    LAGGED_AGRICULTURE,
    STATIC_CONTEXT,
    WEATHER_CUTOFF,
    build_modelling_frame,
)
from src.models.estimators import attach_baseline_references, baseline_predictions, build_model
from src.models.train import metrics
from src.models.tune import load_hyperparameters
from src.features.weather import add_nonlinear_and_interaction_terms

MODELS = ("linear_regression", "xgboost", "random_forest")
FIRST_ORIGIN = 1995
SHOCK_START = CFG["split"]["stress_test"]["start"]


def enriched_panel() -> pd.DataFrame:
    """Modelling frame with the enriched weather features merged in."""
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    weather = pd.read_csv(resolve("interim") / "weather_features.csv")
    merged = panel.merge(weather, on=["district", "year", "season"], how="left")
    merged = add_nonlinear_and_interaction_terms(merged)
    return build_modelling_frame(merged)


def feature_sets(frame: pd.DataFrame) -> dict[str, list[str]]:
    """The three weather treatments, all sharing the same agricultural core."""
    base = list(LAGGED_AGRICULTURE) + list(STATIC_CONTEXT)

    basic = [c for c in WEATHER_CUTOFF if c in frame.columns]

    # Enriched: everything observable by the cut-off, plus the non-linear and
    # interaction terms. Excludes full-season columns, which would leak.
    enriched = [
        c for c in frame.columns
        if c.startswith("x_") or c in ("x_rain_sq", "x_rain_x_irrigation", "x_dryspell_x_irrigation")
    ]
    enriched = sorted(set(enriched))

    return {
        "agriculture only": base,
        "+ basic weather (season totals)": base + basic,
        "+ enriched weather (stages, extremes, interactions)": base + enriched,
    }


def backtest(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
    train_window: int | None = None,
    min_year: int | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Rolling-origin backtest for one feature set and one training policy.

    ``train_window`` limits training to the most recent N years before the
    origin; ``None`` uses all available history. ``min_year`` drops everything
    before a given year from the study entirely.
    """
    params = load_hyperparameters()
    working = frame if min_year is None else frame[frame["year"] >= min_year]

    first_origin = FIRST_ORIGIN if min_year is None else max(FIRST_ORIGIN, min_year + 5)
    origins = [y for y in range(first_origin, int(working["year"].max()) + 1)
               if (working["year"] == y).sum() >= 20]

    records = []
    for origin in origins:
        history = working[working["year"] < origin]
        if train_window is not None:
            history = history[history["year"] >= origin - train_window]
        current = working[working["year"] == origin]
        if len(history) < 150 or current.empty:
            continue

        referenced = attach_baseline_references({"o": current}, history)["o"]
        for name, predicted in baseline_predictions(referenced).items():
            records.append({"config": label, "origin": origin, "model": f"baseline: {name}",
                            "n_train": len(history), **metrics(referenced[TARGET], predicted)})

        for model_name in MODELS:
            estimator = build_model(model_name, columns, target_mode="change", seed=SEED, params=params)
            estimator.fit(history[columns], history[TARGET])
            records.append({"config": label, "origin": origin, "model": model_name,
                            "n_train": len(history),
                            **metrics(current[TARGET], estimator.predict(current[columns]))})

    results = pd.DataFrame(records)
    results["shock_period"] = results["origin"] >= SHOCK_START
    return results


def summarise(results: pd.DataFrame, shock: bool = False) -> pd.DataFrame:
    """Mean MAE per config and model, with a bootstrap interval over origins."""
    rng = np.random.default_rng(SEED)
    subset = results[results["shock_period"] == shock]
    rows = []
    for (config, model), group in subset.groupby(["config", "model"], observed=True):
        values = group["mae"].to_numpy()
        if len(values) == 0:
            continue
        index = rng.integers(0, len(values), (10_000, len(values)))
        means = values[index].mean(axis=1)
        rows.append({"config": config, "model": model, "origins": len(values),
                     "mean_mae": round(float(values.mean()), 1),
                     "ci_low": round(float(np.percentile(means, 2.5)), 1),
                     "ci_high": round(float(np.percentile(means, 97.5)), 1)})
    return pd.DataFrame(rows)


def paired_against(results: pd.DataFrame, reference_config: str) -> pd.DataFrame:
    """Paired by origin against a reference configuration, per model."""
    rng = np.random.default_rng(SEED)
    subset = results[~results["shock_period"]]
    rows = []
    for model, group in subset[~subset["model"].str.startswith("baseline")].groupby("model"):
        pivot = group.pivot_table(index="origin", columns="config", values="mae").dropna()
        if reference_config not in pivot.columns:
            continue
        for config in pivot.columns:
            if config == reference_config:
                continue
            difference = (pivot[config] - pivot[reference_config]).to_numpy()
            index = rng.integers(0, len(difference), (10_000, len(difference)))
            means = difference[index].mean(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            rows.append({"model": model, "config": config, "vs": reference_config,
                         "origins": len(difference),
                         "mean_mae_change": round(float(difference.mean()), 1),
                         "ci_low": round(float(low), 1), "ci_high": round(float(high), 1),
                         "significant": bool((low < 0) == (high < 0)),
                         "win_rate": round(float((difference < 0).mean()), 3)})
    return pd.DataFrame(rows).sort_values(["model", "mean_mae_change"]).reset_index(drop=True)


def experiment_weather(frame: pd.DataFrame) -> pd.DataFrame:
    print("\nEXPERIMENT 1 - weather feature richness")
    sets = feature_sets(frame)
    for name, columns in sets.items():
        print(f"  {name}: {len(columns)} features")

    results = pd.concat(
        [backtest(frame, columns, name) for name, columns in sets.items()], ignore_index=True
    )
    results.to_csv(resolve("tables") / "investigate_weather.csv", index=False)
    return results


def experiment_history(frame: pd.DataFrame) -> pd.DataFrame:
    print("\nEXPERIMENT 2 - how much history to train on")
    columns = feature_sets(frame)["+ enriched weather (stages, extremes, interactions)"]

    configs = [
        ("all history", dict(train_window=None, min_year=None)),
        ("last 20 years", dict(train_window=20, min_year=None)),
        ("last 15 years", dict(train_window=15, min_year=None)),
        ("last 10 years", dict(train_window=10, min_year=None)),
        ("post-war only (2009+)", dict(train_window=None, min_year=2009)),
    ]
    frames = []
    for label, kwargs in configs:
        result = backtest(frame, columns, label, **kwargs)
        frames.append(result)
        normal = result[~result.shock_period]
        print(f"  {label:<24} {normal['origin'].nunique():>2} origins, "
              f"median train rows {normal['n_train'].median():,.0f}")

    results = pd.concat(frames, ignore_index=True)
    results.to_csv(resolve("tables") / "investigate_history.csv", index=False)
    return results


def _main() -> int:
    frame = enriched_panel()
    print(f"Panel with enriched weather: {len(frame):,d} rows, {frame.shape[1]} columns")

    weather = experiment_weather(frame)
    print("\n" + "=" * 96)
    print("EXPERIMENT 1 RESULTS - mean MAE across origins (normal period)")
    print("=" * 96)
    table = summarise(weather).pivot_table(index="config", columns="model", values="mean_mae")
    print(table.round(1).to_string())
    print("\nPaired against agriculture-only, by origin:")
    print(paired_against(weather, "agriculture only").to_string(index=False))

    history = experiment_history(frame)
    print("\n" + "=" * 96)
    print("EXPERIMENT 2 RESULTS - mean MAE across origins (normal period)")
    print("=" * 96)
    table = summarise(history).pivot_table(index="config", columns="model", values="mean_mae")
    print(table.round(1).to_string())
    print("\nPaired against all-history, by origin:")
    print(paired_against(history, "all history").to_string(index=False))

    print("\n" + "=" * 96)
    print("SHOCK PERIOD (2021+), mean MAE")
    print("=" * 96)
    print(summarise(history, shock=True).pivot_table(
        index="config", columns="model", values="mean_mae").round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
