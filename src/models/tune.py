"""Hyperparameter selection on the validation split.

Selection uses the validation period (2013-2016) only. The test period
(2017-2020) is never consulted while choosing anything - not the model, not its
hyperparameters, not the target parameterisation. That is the whole point of
holding it back, and it is the difference between a reported test score and a
number that has quietly been optimised against.

The search is a small explicit grid rather than a randomised search over a wide
space: with ~1,400 training rows, a large grid would simply overfit the
four-year validation window, and a reader can check a small grid by eye.

Run directly::

    python -m src.models.tune
"""

from __future__ import annotations

import itertools
import json

import pandas as pd

from src.config import SEED, TARGET, resolve
from src.features.build import feature_columns
from src.models.estimators import SEARCH_SPACE, build_model

# Tuning is done once, on the primary configuration, and the chosen values are
# reused across scenarios and variants. Re-tuning per cell would multiply the
# number of validation comparisons and start selecting noise.
TUNING_SCENARIO = "A"
TUNING_VARIANT = "agriculture_weather"
TUNING_TARGET_MODE = "change"


def _grid(space: dict[str, list]) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def tune_model(
    model_name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    columns: list[str],
    target_mode: str = TUNING_TARGET_MODE,
    verbose: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """Grid-search one model against validation MAE. Returns (best params, trace)."""
    rows = []
    for candidate in _grid(SEARCH_SPACE[model_name]):
        estimator = build_model(
            model_name, columns, target_mode=target_mode, seed=SEED, params={model_name: candidate}
        )
        estimator.fit(train[columns], train[TARGET])
        predicted = estimator.predict(validation[columns])
        mae = float((validation[TARGET] - predicted).abs().mean())
        rows.append({**candidate, "validation_mae": mae})

    trace = pd.DataFrame(rows).sort_values("validation_mae").reset_index(drop=True)
    best = {k: v for k, v in trace.iloc[0].items() if k != "validation_mae"}

    # Grid values come back from the frame as numpy scalars, and a column that
    # mixes ints with None (max_depth) is promoted to float. scikit-learn
    # rejects a float where it wants an int, so whole floats are cast back.
    integer_params = {"max_depth", "min_samples_leaf", "min_child_weight", "n_estimators"}
    cleaned = {}
    for key, value in best.items():
        if value is None or (isinstance(value, float) and pd.isna(value)):
            cleaned[key] = None
            continue
        if hasattr(value, "item") and not isinstance(value, str):
            value = value.item()
        if key in integer_params and isinstance(value, float) and value.is_integer():
            value = int(value)
        cleaned[key] = value

    if verbose:
        print(f"  {model_name}: best validation MAE {trace.iloc[0]['validation_mae']:,.1f}  {cleaned}")
        print(f"     (worst in grid {trace.iloc[-1]['validation_mae']:,.1f}, {len(trace)} combinations)")
    return cleaned, trace


def tune_all(splits: dict[str, pd.DataFrame], verbose: bool = True) -> dict[str, dict]:
    """Tune every tree model and persist the result to ``models/hyperparameters.json``."""
    columns = feature_columns(TUNING_SCENARIO, TUNING_VARIANT)
    chosen: dict[str, dict] = {}
    traces = []

    if verbose:
        print(f"Tuning on validation split, scenario {TUNING_SCENARIO} / {TUNING_VARIANT} / "
              f"{TUNING_TARGET_MODE} target:")

    for model_name in SEARCH_SPACE:
        best, trace = tune_model(model_name, splits["train"], splits["validation"], columns, verbose=verbose)
        chosen[model_name] = best
        traces.append(trace.assign(model=model_name))

    path = resolve("models") / "hyperparameters.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "selected_on": "validation split only",
                "scenario": TUNING_SCENARIO,
                "variant": TUNING_VARIANT,
                "target_mode": TUNING_TARGET_MODE,
                "seed": SEED,
                "params": chosen,
            },
            fh,
            indent=2,
        )
    pd.concat(traces, ignore_index=True).to_csv(resolve("tables") / "tuning_trace.csv", index=False)

    if verbose:
        print(f"  -> {path}")
    return chosen


def load_hyperparameters() -> dict[str, dict]:
    """Chosen hyperparameters, or empty defaults if tuning has not been run."""
    path = resolve("models") / "hyperparameters.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["params"]


def _main() -> int:
    from src.models.train import load_splits

    tune_all(load_splits())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
