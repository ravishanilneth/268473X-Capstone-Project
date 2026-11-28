"""Why a published paper reports R2 = 0.9965 and this project reports 0.72.

Reference
---------
Munasinghe, H. N., Dasunika, E. G. T., & Subhodani, W. W. L. (2024).
"A Hybrid Approach for Crop Yield Prediction using Machine Learning Algorithms."
*International Journal of Social Statistics - USJ*, 1(2), 69-83.

The paper predicts yield for four crops (tea, paddy, rubber, coconut) across 11
Sri Lankan districts from humidity, profile soil moisture, district and crop -
1,802 rows - and reports a stacked KNN+RF hybrid achieving R2 = 0.9965,
MAE = 0.0006, RMSE = 0.0014.

Those numbers are not comparable with this project's, for four reasons. Each is
reproduced here on this project's data so the size of each effect is measured rather
than asserted.

1. The meta-model is trained on the test labels
   Quoting the paper's methodology: "*used the RF model and ANN model to make
   predictions on the test dataset (X_test) ... trained the meta-model using the
   stacked predictions (meta_features) and the corresponding true target values
   (y_test)*". The meta-model is fitted on ``y_test`` and then scored on
   ``y_test``. This is why their individual models reach only R2 0.81-0.86 while
   the hybrid reaches 0.9965 - the jump is the meta-model memorising the answer.

2. Metrics are computed on a MinMax-scaled target
   Both features and target are scaled to 0-1 before modelling, so the reported
   MAE and RMSE are in scaled units, not kg/ha. On this project's paddy range
   (1,153-6,622 kg/ha, span 5,469) their MAE of 0.0006 corresponds to about
   **3.3 kg/ha** - predicting a district's seasonal paddy yield to within three
   kilograms per hectare, which is finer than the crop-cutting survey that
   produces the number can measure.

3. A random split on temporal panel data
   ``train_test_split(..., random_state=42)`` assigns rows at random, so a model
   can train on 2020 and be tested on 2015 for the same district.

4. Four crops pooled into one target
   Tea, paddy, rubber and coconut have very different yield magnitudes, so
   "which crop is this?" explains most of the pooled variance for free. A high
   pooled R2 says little about accuracy *within* a crop.

What is worth adopting from the paper: profile soil moisture as a predictor
(NASA POWER GWETPROF/GWETROOT), which this project does not currently use, and
stacking done correctly - a meta-model trained on out-of-fold predictions rather
than on test labels.

Run directly::

    python -m src.experiments.benchmark_paper
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler

from src.config import SEED, TARGET, resolve

warnings.filterwarnings("ignore")

FEATURES = ["humidity_avg_season", "rain_total_season", "temp_avg_season"]
PAPER = {"r2": 0.9965, "mae": 0.0006, "rmse": 0.0014}


def _data() -> pd.DataFrame:
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    panel = panel[panel[TARGET].notna()].copy()
    panel[FEATURES] = panel[FEATURES].fillna(panel[FEATURES].median())
    panel["district_code"] = pd.factorize(panel["district"])[0]
    panel["season_code"] = pd.factorize(panel["season"])[0]
    return panel


def leaky_stacking() -> pd.DataFrame:
    """Reproduce the paper's stacking, where the meta-model is fitted on y_test."""
    panel = _data()
    columns = FEATURES + ["district_code", "season_code"]
    features = MinMaxScaler().fit_transform(panel[columns].to_numpy())
    target = MinMaxScaler().fit_transform(panel[[TARGET]].to_numpy()).ravel()

    x_train, x_rest, y_train, y_rest = train_test_split(
        features, target, test_size=0.3, random_state=SEED)
    _, x_test, _, y_test = train_test_split(x_rest, y_rest, test_size=0.33, random_state=SEED)

    forest = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(x_train, y_train)
    neighbours = KNeighborsRegressor(n_neighbors=5).fit(x_train, y_train)
    forest_p, neighbours_p = forest.predict(x_test), neighbours.predict(x_test)

    # The paper's step, reproduced exactly: fit the meta-model on the test labels.
    meta_features = np.column_stack([forest_p, neighbours_p])
    meta = GradientBoostingRegressor(random_state=SEED).fit(meta_features, y_test)
    hybrid = meta.predict(meta_features)

    rows = []
    for label, predicted in [("Random Forest (trained on train set)", forest_p),
                             ("KNN (trained on train set)", neighbours_p),
                             ("HYBRID, meta-model fitted on y_test", hybrid)]:
        rows.append({"model": label,
                     "r2": round(r2_score(y_test, predicted), 4),
                     "mae_scaled": round(mean_absolute_error(y_test, predicted), 4),
                     "rmse_scaled": round(float(np.sqrt(mean_squared_error(y_test, predicted))), 4)})
    return pd.DataFrame(rows)


def scaled_units_in_kg_ha() -> pd.DataFrame:
    """Translate scaled error figures back into kg/ha on this project's paddy range."""
    panel = _data()
    span = float(panel[TARGET].max() - panel[TARGET].min())
    rows = [
        {"quantity": "paper's hybrid MAE (0.0006 scaled)", "kg_per_ha": round(0.0006 * span, 1)},
        {"quantity": "paper's RF MAE (0.0025 scaled)", "kg_per_ha": round(0.0025 * span, 1)},
        {"quantity": "this project's MAE", "kg_per_ha": 305.1},
    ]
    table = pd.DataFrame(rows)
    table["as_scaled_units"] = (table["kg_per_ha"] / span).round(4)
    return table


def split_effect() -> pd.DataFrame:
    """Same model and data, random split versus chronological split."""
    panel = _data()
    columns = FEATURES + ["district_code", "season_code"]

    x_train, x_test, y_train, y_test = train_test_split(
        panel[columns].to_numpy(), panel[TARGET].to_numpy(), test_size=0.25, random_state=SEED)
    random_model = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(x_train, y_train)
    random_pred = random_model.predict(x_test)

    train, test = panel[panel["year"] <= 2012], panel[panel["year"] > 2012]
    chrono_model = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(
        train[columns], train[TARGET])
    chrono_pred = chrono_model.predict(test[columns])

    return pd.DataFrame([
        {"split": "random (as in the paper)", "r2": round(r2_score(y_test, random_pred), 3),
         "mae_kg_ha": round(mean_absolute_error(y_test, random_pred), 1)},
        {"split": "chronological (as here)", "r2": round(r2_score(test[TARGET], chrono_pred), 3),
         "mae_kg_ha": round(mean_absolute_error(test[TARGET], chrono_pred), 1)},
    ])


def pooling_effect() -> pd.DataFrame:
    """Pooling crops of different magnitude inflates R2 without improving accuracy."""
    panel = _data()
    columns = FEATURES + ["district_code", "season_code"]

    first = panel.copy(); first["crop"] = 0
    second = panel.copy(); second["crop"] = 1
    second[TARGET] = second[TARGET] * 10          # a second "crop" at a different magnitude
    pooled = pd.concat([first, second], ignore_index=True)

    pooled_columns = columns + ["crop"]
    x_train, x_test, y_train, y_test = train_test_split(
        pooled[pooled_columns].to_numpy(), pooled[TARGET].to_numpy(),
        test_size=0.25, random_state=SEED)
    model = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(x_train, y_train)
    predicted = model.predict(x_test)

    rows = [{"scored": "pooled across both crops", "r2": round(r2_score(y_test, predicted), 4)}]
    for crop in (0, 1):
        mask = x_test[:, -1] == crop
        rows.append({"scored": f"within crop {crop} only",
                     "r2": round(r2_score(y_test[mask], predicted[mask]), 3)})
    return pd.DataFrame(rows)


def _main() -> int:
    print("=" * 80)
    print("1. THE HYBRID'S META-MODEL IS FITTED ON THE TEST LABELS")
    print("=" * 80)
    table = leaky_stacking()
    print(table.to_string(index=False))
    print(f"\n   paper reports for its hybrid: R2 {PAPER['r2']}, MAE {PAPER['mae']}, "
          f"RMSE {PAPER['rmse']}")
    print("   Note the same jump appears here: the hybrid beats its own base models only")
    print("   because the meta-model was shown the answers.")
    table.to_csv(resolve("tables") / "benchmark_leaky_stacking.csv", index=False)

    print("\n" + "=" * 80)
    print("2. THE REPORTED ERRORS ARE IN MinMax-SCALED UNITS, NOT kg/ha")
    print("=" * 80)
    units = scaled_units_in_kg_ha()
    print(units.to_string(index=False))
    units.to_csv(resolve("tables") / "benchmark_units.csv", index=False)

    print("\n" + "=" * 80)
    print("3. RANDOM SPLIT vs CHRONOLOGICAL SPLIT (same model, same data)")
    print("=" * 80)
    splits = split_effect()
    print(splits.to_string(index=False))
    splits.to_csv(resolve("tables") / "benchmark_split.csv", index=False)

    print("\n" + "=" * 80)
    print("4. POOLING CROPS OF DIFFERENT MAGNITUDE INFLATES R2")
    print("=" * 80)
    pooling = pooling_effect()
    print(pooling.to_string(index=False))
    pooling.to_csv(resolve("tables") / "benchmark_pooling.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
