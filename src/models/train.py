"""Train every model across both scenarios and both feature variants, and score them.

Produces the full results grid - 2 scenarios x 2 feature variants x (4 baselines
+ 3 models) - evaluated on the held-out test period and, separately, on the
2021+ agrochemical-ban stress period.

The test split is scored once, at the end. Model and hyperparameter choices are
made on the validation split only.

Run directly::

    python -m src.models.train
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import CFG, SEED, TARGET, resolve
from src.features.build import (
    FEATURE_VARIANTS,
    SCENARIOS,
    build_modelling_frame,
    feature_columns,
    split_by_year,
    split_summary,
)
from src.models.estimators import attach_baseline_references, baseline_predictions, build_model, model_zoo
from src.models.tune import load_hyperparameters

EVALUATION_SPLITS = ("validation", "test", "stress_test")

# 'change' is primary - yield is strongly non-stationary, so models predict the
# difference from last season. 'level' is kept as an ablation so the report can
# show what the non-stationarity costs rather than assert it.
TARGET_MODES = ("change", "level")


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, R^2 and MAPE, on rows where both values exist."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    keep = ~(np.isnan(actual) | np.isnan(predicted))
    actual, predicted = actual[keep], predicted[keep]

    if len(actual) == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "mape": np.nan}

    return {
        "n": int(len(actual)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "mape": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
    }


def load_splits() -> dict[str, pd.DataFrame]:
    """The modelling frame, split chronologically, with baseline references attached."""
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    frame = build_modelling_frame(panel)
    splits = split_by_year(frame)
    reference = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    return attach_baseline_references(splits, reference)


def run(verbose: bool = True, params: dict[str, dict] | None = None) -> pd.DataFrame:
    splits = load_splits()
    params = params if params is not None else load_hyperparameters()

    # Hyperparameters were selected against validation, so validation has done
    # its job; refitting on train+validation before scoring the test period uses
    # all data up to the test boundary and narrows the gap between the training
    # level and the test level. Validation scores below are therefore in-sample
    # for the final fits and are reported for reference only.
    fit_frame = pd.concat([splits["train"], splits["validation"]], ignore_index=True)

    if verbose:
        print(split_summary(splits).to_string(index=False))
        print(f"\nFinal models fit on train+validation: {len(fit_frame):,d} rows "
              f"({splits['train']['year'].min()}-{splits['validation']['year'].max()})")
        print(f"Hyperparameters: {params or 'defaults (tuning not run)'}\n")

    records: list[dict] = []

    # Baselines do not depend on the feature set, so they are scored once.
    for split_name in EVALUATION_SPLITS:
        frame = splits[split_name]
        for baseline_name, predicted in baseline_predictions(frame).items():
            records.append(
                {
                    "target_mode": "-",
                    "scenario": "-",
                    "variant": "-",
                    "model": f"baseline: {baseline_name}",
                    "split": split_name,
                    **metrics(frame[TARGET], predicted),
                }
            )

    for target_mode in TARGET_MODES:
        for scenario in SCENARIOS:
            for variant in FEATURE_VARIANTS:
                columns = feature_columns(scenario, variant)
                for model_name in model_zoo():
                    estimator = build_model(
                        model_name, columns, target_mode=target_mode, seed=SEED, params=params
                    )
                    estimator.fit(fit_frame[columns], fit_frame[TARGET])

                    scored = {}
                    for split_name in EVALUATION_SPLITS:
                        frame = splits[split_name]
                        predicted = estimator.predict(frame[columns])
                        scored[split_name] = metrics(frame[TARGET], predicted)
                        records.append(
                            {
                                "target_mode": target_mode,
                                "scenario": scenario,
                                "variant": variant,
                                "model": model_name,
                                "split": split_name,
                                **scored[split_name],
                            }
                        )

                    artefact = resolve("models") / f"{target_mode}_{scenario}_{variant}_{model_name}.joblib"
                    joblib.dump(
                        {
                            "estimator": estimator,
                            "columns": columns,
                            "target_mode": target_mode,
                            "scenario": scenario,
                            "variant": variant,
                            "seed": SEED,
                        },
                        artefact,
                    )

                    if verbose:
                        row = scored["test"]
                        print(f"  {target_mode:<6} {scenario} / {variant:<19} / {model_name:<18} "
                              f"test MAE {row['mae']:>7,.1f}  R2 {row['r2']:>6.3f}")

    results = pd.DataFrame(records)
    results.to_csv(resolve("tables") / "model_results.csv", index=False)

    metadata = {
        "seed": SEED,
        "split": CFG["split"],
        "period": CFG["period"],
        "n_fit_rows": len(fit_frame),
        "fit_on": "train + validation",
        "hyperparameters": params,
        "target_modes": list(TARGET_MODES),
        "models": list(model_zoo()),
    }
    with open(resolve("models") / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return results


def _main() -> int:
    results = run()

    test = results[results["split"] == "test"].copy()
    best_baseline = test[test["model"].str.startswith("baseline")].sort_values("mae").iloc[0]
    test["skill_vs_best_baseline"] = 1 - test["mae"] / best_baseline["mae"]

    print("\n" + "=" * 92)
    print(f"TEST PERIOD {CFG['split']['test']['start']}-{CFG['split']['test']['end']}"
          f"   (best baseline: {best_baseline['model']}, MAE {best_baseline['mae']:,.1f})")
    print("=" * 92)
    display = test.sort_values("mae")[
        ["target_mode", "scenario", "variant", "model", "n", "mae", "rmse", "r2", "skill_vs_best_baseline"]
    ]
    print(display.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    test.to_csv(resolve("tables") / "model_results_test.csv", index=False)
    print(f"\nFull grid -> {resolve('tables') / 'model_results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
