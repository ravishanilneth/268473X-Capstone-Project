"""Baselines and the three machine-learning models, with a shared preprocessor.

Four naive baselines, not one. The project brief proposed persistence
(previous same-season yield) as *the* baseline, but EDA showed a 3-season
moving average beats it - 354 vs 396 kg/ha MAE - so persistence alone would
have set an artificially low bar. All four are reported, and the honest
comparison is against the strongest of them.

Every ML model sees exactly the same columns through the same preprocessor, so
differences between them are attributable to the model rather than to
incidental differences in encoding or imputation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.config import SEED, TARGET
from src.features.build import ANCHOR, CATEGORICAL


# --------------------------------------------------------------------------- #
# Baselines - no fitting, just a rule
# --------------------------------------------------------------------------- #

def baseline_predictions(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """The naive rules any model has to beat to be worth building.

    ``persistence``      last season's yield, repeated
    ``moving_average``   mean of the previous three same-season yields
    ``district_mean``    that district-season's mean over the training period
    ``global_mean``      one number for everything - the floor
    """
    return {
        "persistence": frame["prev_yield"].to_numpy(),
        "moving_average": frame["yield_ma3"].fillna(frame["prev_yield"]).to_numpy(),
        "district_mean": frame["district_season_train_mean"].to_numpy(),
        "global_mean": np.full(len(frame), frame["global_train_mean"].iloc[0]),
    }


def attach_baseline_references(
    splits: dict[str, pd.DataFrame], train: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Attach training-set means used by the mean-based baselines.

    Computed on the training split only and mapped onto the others, so no
    baseline sees a statistic derived from the period it is evaluated on.
    """
    district_means = train.groupby(["district", "season"], observed=True)[TARGET].mean()
    global_mean = train[TARGET].mean()

    updated = {}
    for name, frame in splits.items():
        frame = frame.copy()
        keys = pd.MultiIndex.from_arrays([frame["district"], frame["season"]])
        frame["district_season_train_mean"] = district_means.reindex(keys).to_numpy()
        frame["district_season_train_mean"] = frame["district_season_train_mean"].fillna(global_mean)
        frame["global_train_mean"] = global_mean
        updated[name] = frame
    return updated


# --------------------------------------------------------------------------- #
# Machine-learning models
# --------------------------------------------------------------------------- #

def build_preprocessor(columns: list[str]) -> ColumnTransformer:
    """One-hot the categoricals, median-impute and scale the numerics.

    Scaling matters only for Linear Regression; the tree models are invariant
    to it. Applying it uniformly keeps a single preprocessor across all models
    so that comparisons stay clean.

    ``major_irrigation_share`` is missing for roughly a fifth of rows (the
    irrigation split is not published for every year), so imputation is not
    optional here.
    """
    categorical = [c for c in columns if c in CATEGORICAL]
    numeric = [c for c in columns if c not in CATEGORICAL]

    return ColumnTransformer(
        [
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_zoo(seed: int = SEED, params: dict[str, dict] | None = None) -> dict[str, object]:
    """The three models, in increasing order of flexibility.

    These are the *starting* configurations. The tree models' hyperparameters
    are selected on the validation split by :func:`src.tune.tune_all`, which
    writes the chosen values to ``models/hyperparameters.json``; pass them back
    in through ``params``. Nothing here is tuned against the test split.

    The defaults are deliberately conservative: with roughly 1,400 training
    rows and ~40 encoded columns, deep unregularised trees memorise the
    training period.
    """
    params = params or {}
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            **{
                "n_estimators": 500,
                "max_depth": 12,
                "min_samples_leaf": 3,
                "max_features": "sqrt",
                "random_state": seed,
                "n_jobs": -1,
                **params.get("random_forest", {}),
            }
        ),
        "xgboost": XGBRegressor(
            **{
                "n_estimators": 600,
                "learning_rate": 0.03,
                "max_depth": 4,
                "min_child_weight": 5,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
                "random_state": seed,
                "n_jobs": -1,
                "tree_method": "hist",
                **params.get("xgboost", {}),
            }
        ),
    }


# Searched on the validation split only. Kept small deliberately: the training
# set is ~1,400 rows, so a large grid would overfit the validation period.
SEARCH_SPACE: dict[str, dict[str, list]] = {
    "random_forest": {
        "max_depth": [6, 10, 16, None],
        "min_samples_leaf": [1, 3, 8],
        "max_features": ["sqrt", 0.5],
    },
    "xgboost": {
        "max_depth": [2, 3, 5],
        "learning_rate": [0.02, 0.05, 0.1],
        "min_child_weight": [1, 5, 10],
    },
}


def build_pipeline(name: str, columns: list[str], seed: int = SEED,
                   params: dict[str, dict] | None = None) -> Pipeline:
    """Preprocessor + estimator as one fitted object, so scoring cannot skip a step."""
    return Pipeline(
        [("preprocess", build_preprocessor(columns)), ("model", model_zoo(seed, params)[name])]
    )


class ChangeTargetRegressor(BaseEstimator, RegressorMixin):
    """Fits on the change from an anchor column and predicts back in kg/ha.

    The estimator sees ``y - X[anchor]`` during training and its prediction is
    returned as ``X[anchor] + predicted_change``. Predictions therefore come
    back on the original scale, so metrics stay directly comparable with the
    baselines and with level-target models.

    This exists because yield is strongly non-stationary over the study period
    - see :func:`src.features.change_target` for why that breaks a level-target
    comparison.
    """

    def __init__(self, estimator, anchor: str = "prev_yield"):
        self.estimator = estimator
        self.anchor = anchor

    def fit(self, X: pd.DataFrame, y):
        if self.anchor not in X.columns:
            raise KeyError(f"anchor column {self.anchor!r} must be among the features")
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.asarray(y, dtype=float) - X[self.anchor].to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.anchor].to_numpy(dtype=float) + self.estimator_.predict(X)


def build_model(name: str, columns: list[str], *, target_mode: str = "change", seed: int = SEED,
                params: dict[str, dict] | None = None):
    """A fitted-shaped estimator for one model and one target parameterisation.

    ``target_mode='change'`` is primary; ``'level'`` is retained so the report
    can show what the non-stationarity actually costs rather than assert it.
    """
    pipeline = build_pipeline(name, columns, seed=seed, params=params)
    if target_mode == "level":
        return pipeline
    if target_mode == "change":
        return ChangeTargetRegressor(pipeline, anchor=ANCHOR)
    raise ValueError(f"unknown target_mode {target_mode!r}; expected 'change' or 'level'")
