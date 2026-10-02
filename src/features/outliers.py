"""Outlier analysis, and an experiment on whether removing them helps.

Two rules govern this module.

**Outliers are investigated before they are touched.** The Student Guide asks
for exactly this, and the investigation here shows that almost none of the
statistical outliers in this dataset are data errors:

- Extreme *levels* are dominated by Hambantota and Polonnaruwa in recent years,
  which are genuinely the most productive irrigated districts in the country -
  persistently ~6,000 kg/ha across 25,000-37,000 ha. Deleting them removes the
  legitimate top of the distribution.
- Extreme *year-on-year changes* are 64% conflict-affected districts against a
  24% base rate - Mannar, Mullaitivu and Jaffna recovering from wartime lows.
  Real recovery dynamics.
- The one genuine data-error class, yields recorded as zero, was already
  identified and converted to NaN (``docs/DECISIONS.md`` D-07).

**Cleaning applies to training data only.** Removing outliers from the test set
would delete the hard cases and inflate every metric while meaning nothing. The
test and stress splits are passed through untouched in every treatment below,
so the numbers stay comparable with the headline results.

Run directly::

    python -m src.features.outliers
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SEED, TARGET, resolve
from src.features.build import feature_columns
from src.models.estimators import build_model
from src.models.train import load_splits, metrics
from src.models.tune import load_hyperparameters

SCENARIO = "A"
VARIANT = "agriculture_weather"
TARGET_MODE = "change"
MODELS = ("linear_regression", "random_forest", "xgboost")


def _iqr_fence(series: pd.Series, multiplier: float = 1.5) -> tuple[float, float]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    spread = q3 - q1
    return q1 - multiplier * spread, q3 + multiplier * spread


def describe_outliers(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag each candidate outlier class and summarise what it contains."""
    working = frame.copy()
    working["pct_change"] = 100 * (working[TARGET] - working["prev_yield"]) / working["prev_yield"]

    level_low, level_high = _iqr_fence(working[TARGET])
    change_low, change_high = _iqr_fence(working["pct_change"])

    flags = {
        "extreme_level": (working[TARGET] < level_low) | (working[TARGET] > level_high),
        "extreme_change": (working["pct_change"] < change_low) | (working["pct_change"] > change_high),
        "conflict_district": working["conflict_affected_district"].astype(bool),
    }

    rows = []
    for name, mask in flags.items():
        subset = working[mask]
        rows.append(
            {
                "class": name,
                "n": int(mask.sum()),
                "share": round(float(mask.mean()), 4),
                "mean_yield": round(subset[TARGET].mean(), 1) if len(subset) else None,
                "conflict_share": round(float(subset["conflict_affected_district"].mean()), 3) if len(subset) else None,
                "top_districts": ", ".join(subset["district"].value_counts().head(3).index) if len(subset) else "",
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Treatments - each returns a modified TRAINING frame only
# --------------------------------------------------------------------------- #

def treat_none(train: pd.DataFrame) -> pd.DataFrame:
    return train


def treat_drop_extreme_level(train: pd.DataFrame) -> pd.DataFrame:
    low, high = _iqr_fence(train[TARGET])
    return train[train[TARGET].between(low, high)]


def treat_drop_extreme_change(train: pd.DataFrame) -> pd.DataFrame:
    change = 100 * (train[TARGET] - train["prev_yield"]) / train["prev_yield"]
    low, high = _iqr_fence(change)
    return train[change.between(low, high)]


def treat_drop_both(train: pd.DataFrame) -> pd.DataFrame:
    return treat_drop_extreme_change(treat_drop_extreme_level(train))


def treat_winsorise_change(train: pd.DataFrame) -> pd.DataFrame:
    """Clip the modelling target to its 1st-99th percentile rather than dropping rows.

    Keeps every observation and its features, but limits how far a single
    extreme season can drag the fit.
    """
    working = train.copy()
    change = working[TARGET] - working["prev_yield"]
    low, high = change.quantile(0.01), change.quantile(0.99)
    working[TARGET] = working["prev_yield"] + change.clip(low, high)
    return working


def treat_drop_conflict_districts(train: pd.DataFrame) -> pd.DataFrame:
    return train[~train["conflict_affected_district"].astype(bool)]


TREATMENTS = {
    "none (current)": treat_none,
    "drop extreme level": treat_drop_extreme_level,
    "drop extreme change": treat_drop_extreme_change,
    "drop both": treat_drop_both,
    "winsorise change 1-99%": treat_winsorise_change,
    "drop conflict districts": treat_drop_conflict_districts,
}


def run_experiment(verbose: bool = True) -> pd.DataFrame:
    """Train each model under each treatment; score the UNCHANGED test splits."""
    splits = load_splits()
    params = load_hyperparameters()
    columns = feature_columns(SCENARIO, VARIANT)
    base_fit = pd.concat([splits["train"], splits["validation"]], ignore_index=True)

    records = []
    for treatment_name, treatment in TREATMENTS.items():
        fit_frame = treatment(base_fit)
        removed = len(base_fit) - len(fit_frame)

        for model_name in MODELS:
            estimator = build_model(
                model_name, columns, target_mode=TARGET_MODE, seed=SEED, params=params
            )
            estimator.fit(fit_frame[columns], fit_frame[TARGET])

            for split_name in ("test", "stress_test"):
                frame = splits[split_name]          # deliberately untouched
                scored = metrics(frame[TARGET], estimator.predict(frame[columns]))
                records.append(
                    {
                        "treatment": treatment_name,
                        "model": model_name,
                        "split": split_name,
                        "fit_rows": len(fit_frame),
                        "rows_removed": removed,
                        **scored,
                    }
                )

        if verbose:
            print(f"  {treatment_name:<24} fit rows {len(fit_frame):>5,d} "
                  f"({removed:>4,d} removed, {removed/len(base_fit):>5.1%})")

    results = pd.DataFrame(records)
    results.to_csv(resolve("tables") / "outlier_experiment.csv", index=False)
    return results


def _main() -> int:
    splits = load_splits()
    base_fit = pd.concat([splits["train"], splits["validation"]], ignore_index=True)

    print("=" * 88)
    print("OUTLIER CLASSES (training period)")
    print("=" * 88)
    print(describe_outliers(base_fit).to_string(index=False))

    print("\n" + "=" * 88)
    print("EXPERIMENT - training data treated, test and stress splits left untouched")
    print("=" * 88)
    results = run_experiment()

    for split_name, label in (("test", "TEST 2017-2020"), ("stress_test", "STRESS 2021-2025")):
        subset = results[results["split"] == split_name]
        table = subset.pivot_table(index="treatment", columns="model", values="mae")
        table = table.reindex(TREATMENTS.keys())

        baseline_row = table.loc["none (current)"]
        delta = (table - baseline_row).round(1)

        print(f"\n{label} - MAE by treatment (lower is better)")
        print(table.round(1).to_string())
        print(f"\n{label} - change vs no treatment (negative = improvement)")
        print(delta.to_string())

    print("\n" + "=" * 88)
    print("VERDICT")
    print("=" * 88)
    test = results[results["split"] == "test"].pivot_table(index="treatment", columns="model", values="mae")
    test = test.reindex(TREATMENTS.keys())
    improvements = (test - test.loc["none (current)"]) < 0
    for treatment in test.index:
        if treatment == "none (current)":
            continue
        helped = int(improvements.loc[treatment].sum())
        mean_delta = float((test.loc[treatment] - test.loc["none (current)"]).mean())
        verdict = "improves" if mean_delta < 0 else "worsens"
        print(f"  {treatment:<24} {verdict} MAE by {abs(mean_delta):>5.1f} kg/ha on average "
              f"({helped}/{len(MODELS)} models improved)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
