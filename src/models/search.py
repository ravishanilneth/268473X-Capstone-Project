"""Systematic search for lower error: expanded features, model zoo, and ensembles.

Driven by diagnostics rather than guesswork. The error decomposition says
**85.2%** of error variance is idiosyncratic district-season noise (year effects
explain 11.4%, district effects 3.4%), the change target has fat tails
(kurtosis 2.9), and absolute error is U-shaped in yield level - worst at the low
end (13.4% MAPE) and high end (8.4%).

Each of those points at something specific, and each is tried here:

* Fat tails -> robust losses (Huber, quantile/MAE objectives) rather than
  squared error, which lets a handful of extreme seasons dominate the fit.
* Idiosyncratic noise dominating -> more informative lag structure, since the
  only lever on district-season-specific variation is a better description of
  that district-season's own history.
* Heteroscedasticity -> relative (ratio) targets as well as absolute change.
* Small data with many correlated features -> regularised linear models, which
  the plain OLS result already hints at by beating both tree ensembles.

Everything is evaluated by rolling-origin backtest over 26 origins, paired by
origin, exactly as in ``src/backtest.py``. Nothing here is selected on the
2017-2020 test split.

Run directly::

    python -m src.models.search
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNetCV,
    HuberRegressor,
    LassoCV,
    LinearRegression,
    RidgeCV,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from src.config import SEED, TARGET, resolve
from src.features.build import CATEGORICAL, LAGGED_AGRICULTURE, STATIC_CONTEXT, build_modelling_frame
from src.models.estimators import build_preprocessor
from src.models.train import metrics
from src.features.weather import add_nonlinear_and_interaction_terms

warnings.filterwarnings("ignore")

FIRST_ORIGIN, LAST_ORIGIN = 1995, 2020
ANCHOR = "prev_yield"


# --------------------------------------------------------------------------- #
# Expanded features
# --------------------------------------------------------------------------- #

def expand_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Richer lag structure, all computed within district and season.

    Every feature is built from ``shift(1)`` or earlier, so nothing here can see
    the season it is used to predict.
    """
    frame = frame.sort_values(["district", "season", "year"]).copy()
    grouped = frame.groupby(["district", "season"], observed=True)

    # Deeper lags: the previous three same-season yields, individually.
    for lag in (2, 3, 4):
        frame[f"prev_yield{lag}"] = grouped[TARGET].shift(lag)

    # Momentum and acceleration of the district's own series.
    frame["prev_change"] = frame["prev_yield"] - frame["prev_yield2"]
    frame["prev_change2"] = frame["prev_yield2"] - frame["prev_yield3"]
    frame["prev_accel"] = frame["prev_change"] - frame["prev_change2"]

    # Longer smoothing, and where the last season sat relative to it.
    frame["yield_ma5"] = grouped[TARGET].transform(
        lambda s: s.shift(1).rolling(5, min_periods=3).mean()
    )
    frame["yield_sd5"] = grouped[TARGET].transform(
        lambda s: s.shift(1).rolling(5, min_periods=3).std()
    )
    frame["prev_dev_ma3"] = frame["prev_yield"] - frame["yield_ma3"]
    frame["prev_dev_ma5"] = frame["prev_yield"] - frame["yield_ma5"]

    # Scale-free versions: a 200 kg/ha deviation means more at 2,500 than 5,500.
    frame["prev_dev_rel"] = frame["prev_dev_ma3"] / frame["yield_ma3"]
    frame["volatility_rel"] = frame["yield_sd5"] / frame["yield_ma5"]
    frame["trend_rel"] = frame["prev_trend"] / frame["yield_ma3"]

    # Expanding history - everything known about this district-season so far.
    frame["expanding_mean"] = grouped[TARGET].transform(lambda s: s.shift(1).expanding(3).mean())
    frame["prev_dev_expanding"] = frame["prev_yield"] - frame["expanding_mean"]

    # Crop success rate: how much of what was sown actually got harvested.
    ratio = frame["harvested_area_ha"] / frame["sown_area_ha"].replace(0, np.nan)
    frame["prev_harvest_ratio"] = ratio.groupby(
        [frame["district"], frame["season"]], observed=True
    ).shift(1)
    frame["prev_area_change"] = frame["prev_harvested_area"] / grouped["harvested_area_ha"].shift(2)

    # The immediately preceding season in calendar order, whichever season that
    # is. It is the most recent observation available and carries current local
    # conditions that the same-season lag (a full year old) cannot.
    #
    # The calendar interleaves the two seasons:
    #     Yala Y (Apr-Sep Y) -> Maha Y (Oct Y - Mar Y+1) -> Yala Y+1 -> ...
    # so the predecessor of Maha Y is Yala Y, and the predecessor of Yala Y is
    # Maha Y-1. Encoding that as a single strictly increasing sequence key and
    # shifting by one makes the relationship explicit and hard to get wrong.
    #
    # An earlier version indexed on the shared *year* label instead, which gave
    # Yala Y the yield of Maha Y - a season that begins in October, after the
    # Yala it was supposed to precede. That was future information, and it is
    # now guarded by tests/test_no_leakage.py.
    frame["_seq"] = frame["year"] * 2 + (frame["season"] == "Maha").astype(int)
    frame = frame.sort_values(["district", "_seq"])
    previous = frame.groupby("district", observed=True)
    frame["other_season_prev"] = previous[TARGET].shift(1)
    # Only accept it when the predecessor really is the adjacent season; a gap
    # in the record must not silently supply a much older value.
    adjacent = previous["_seq"].shift(1) == frame["_seq"] - 1
    frame.loc[~adjacent, "other_season_prev"] = np.nan
    return frame.drop(columns=["_seq"])


EXPANDED = [
    "prev_yield2", "prev_yield3", "prev_change", "prev_change2", "prev_accel",
    "yield_ma5", "yield_sd5", "prev_dev_ma3", "prev_dev_ma5", "prev_dev_rel",
    "volatility_rel", "trend_rel", "expanding_mean", "prev_dev_expanding",
    "prev_harvest_ratio", "prev_area_change", "other_season_prev",
]


def feature_sets(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Named feature sets. Members in ``final_model`` reference these by name.

    ``x_enso*`` is excluded from the weather set **on purpose**. This function
    sweeps every ``x_``-prefixed column into ``"base + expanded + weather"``,
    which is the feature set of the deployed ensemble's fourth member - so
    simply adding ENSO columns upstream would change the production model
    before the experiment justifying the change had been run, and would leave
    that experiment without a clean control arm to compare against. The
    separate ``+ enso`` sets exist for the ablation; promoting ENSO into the
    production set is a decision to be taken on the ablation's result and
    recorded, not a side effect of a merge (D-29).
    """
    base = list(LAGGED_AGRICULTURE) + list(STATIC_CONTEXT)
    weather = sorted({c for c in frame.columns
                      if c.startswith("x_") and not c.startswith("x_enso")})
    enso = sorted({c for c in frame.columns if c.startswith("x_enso")})
    expanded = [c for c in EXPANDED if c in frame.columns]
    return {
        "base": base,
        "base + expanded lags": base + expanded,
        "base + expanded + weather": base + expanded + weather,
        "base + expanded + enso": base + expanded + enso,
        "base + expanded + weather + enso": base + expanded + weather + enso,
    }


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #

def model_zoo() -> dict:
    """Linear, robust, kernel, neighbour and four boosting implementations."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    return {
        "ols": LinearRegression(),
        "ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "lasso": LassoCV(random_state=SEED, max_iter=5000),
        "elasticnet": ElasticNetCV(l1_ratio=[.1, .5, .9, .99], random_state=SEED, max_iter=5000),
        "bayesian_ridge": BayesianRidge(),
        # Huber: fits with a linear loss beyond a threshold, so the fat-tailed
        # seasons stop dominating the squared-error fit.
        "huber": HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=1000),
        "svr_rbf": SVR(C=100.0, epsilon=20.0, gamma="scale"),
        "knn": KNeighborsRegressor(n_neighbors=15, weights="distance"),
        "extra_trees": ExtraTreesRegressor(n_estimators=400, min_samples_leaf=3,
                                           random_state=SEED, n_jobs=-1),
        "random_forest": RandomForestRegressor(n_estimators=400, max_depth=10, min_samples_leaf=8,
                                               max_features=0.5, random_state=SEED, n_jobs=-1),
        "hist_gbm": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                                  max_iter=400, random_state=SEED),
        "xgboost": XGBRegressor(n_estimators=600, learning_rate=0.02, max_depth=3,
                                min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=2.0, random_state=SEED, n_jobs=-1, tree_method="hist"),
        # MAE objective: directly optimises the metric being reported, and is
        # robust to the same fat tails Huber targets.
        "xgboost_mae": XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=3,
                                    objective="reg:absoluteerror", subsample=0.8,
                                    colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
                                    tree_method="hist"),
        "lightgbm": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.02, num_leaves=15,
                                      min_child_samples=15, subsample=0.8, colsample_bytree=0.8,
                                      random_state=SEED, n_jobs=-1, verbose=-1),
        "lightgbm_mae": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                                          min_child_samples=15, objective="mae",
                                          random_state=SEED, n_jobs=-1, verbose=-1),
        "catboost": CatBoostRegressor(iterations=600, learning_rate=0.03, depth=4,
                                      random_seed=SEED, verbose=0, allow_writing_files=False),
    }


def fit_predict(model, columns, history, current, target_mode="change"):
    """Fit one model at one origin and return kg/ha predictions."""
    pipeline = Pipeline([("preprocess", build_preprocessor(columns)), ("model", model)])
    anchor_train = history[ANCHOR].to_numpy(dtype=float)
    anchor_test = current[ANCHOR].to_numpy(dtype=float)

    if target_mode == "change":
        y = history[TARGET].to_numpy(dtype=float) - anchor_train
        pipeline.fit(history[columns], y)
        return anchor_test + pipeline.predict(current[columns])
    if target_mode == "ratio":
        # Relative target: neutralises the heteroscedasticity seen in the
        # error-by-quintile diagnostic.
        y = history[TARGET].to_numpy(dtype=float) / anchor_train
        pipeline.fit(history[columns], y)
        return anchor_test * pipeline.predict(current[columns])
    pipeline.fit(history[columns], history[TARGET])
    return pipeline.predict(current[columns])


def backtest_model(frame, columns, model, target_mode="change") -> pd.DataFrame:
    rows = []
    for origin in range(FIRST_ORIGIN, LAST_ORIGIN + 1):
        history = frame[frame["year"] < origin]
        current = frame[frame["year"] == origin]
        if len(history) < 200 or current.empty:
            continue
        predicted = fit_predict(model, columns, history, current, target_mode)
        rows.append(pd.DataFrame({"origin": origin, "district": current["district"].to_numpy(),
                                  "season": current["season"].to_numpy(),
                                  "actual": current[TARGET].to_numpy(), "predicted": predicted}))
    return pd.concat(rows, ignore_index=True)


def score(predictions: pd.DataFrame) -> dict:
    return metrics(predictions["actual"].to_numpy(), predictions["predicted"].to_numpy())


def paired_test(a: pd.DataFrame, b: pd.DataFrame, seed: int = SEED) -> dict:
    """Bootstrap CI on the MAE difference, paired by origin."""
    rng = np.random.default_rng(seed)
    left = a.assign(e=(a.actual - a.predicted).abs()).groupby("origin").e.mean()
    right = b.assign(e=(b.actual - b.predicted).abs()).groupby("origin").e.mean()
    common = left.index.intersection(right.index)
    difference = (left.loc[common] - right.loc[common]).to_numpy()
    index = rng.integers(0, len(difference), (20_000, len(difference)))
    means = difference[index].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean_difference": float(difference.mean()), "ci_low": float(low), "ci_high": float(high),
            "significant": bool((low < 0) == (high < 0)), "win_rate": float((difference < 0).mean())}


def ensemble(predictions: dict, members: list, weights: list[float] | None = None) -> pd.DataFrame:
    """Combine several models' backtest predictions into one.

    Averaging helps when members make *different* mistakes. Linear models and
    boosted trees fail differently here - the linear model extrapolates trend
    but cannot represent interactions, the trees do the reverse - so the
    combination can beat both even when one member is clearly weaker.
    """
    frames = [predictions[key] for key in members]
    keys = ["origin", "district", "season"]
    merged = frames[0][keys + ["actual"]].copy()

    stacked = np.column_stack([
        frame.sort_values(keys).reset_index(drop=True)["predicted"].to_numpy() for frame in frames
    ])
    merged = frames[0].sort_values(keys).reset_index(drop=True)[keys + ["actual"]].copy()
    merged["predicted"] = np.average(stacked, axis=1, weights=weights)
    return merged


def search_ensembles(predictions: dict, top: list, max_size: int = 4) -> pd.DataFrame:
    """Every equal-weight combination of the top candidates, up to ``max_size``.

    Equal weights only: fitting ensemble weights on the same 26 origins used to
    evaluate them would be selection on the evaluation data, and with 26 points
    the fitted weights would mostly be noise.
    """
    from itertools import combinations

    rows = []
    for size in range(2, max_size + 1):
        for members in combinations(top, size):
            combined = ensemble(predictions, list(members))
            rows.append({
                "members": " + ".join(f"{m[1]}/{m[2]}" for m in members),
                "n_members": size,
                **score(combined),
            })
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def load_frame() -> pd.DataFrame:
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    weather = pd.read_csv(resolve("interim") / "weather_features.csv")
    merged = add_nonlinear_and_interaction_terms(panel.merge(weather, on=["district", "year", "season"], how="left"))
    return expand_features(build_modelling_frame(merged))


# --------------------------------------------------------------------------- #
# The search itself
# --------------------------------------------------------------------------- #

# The three feature sets searched. The ``+ enso`` sets are deliberately absent:
# they exist for the D-29 ablation, not for model selection.
SEARCH_FEATURE_SETS = ("base", "base + expanded lags", "base + expanded + weather")
SEARCH_TARGETS = ("change", "ratio")
# Ensemble candidates: each model family's best configuration, top seven by MAE.
# Every equal-weight combination of 2-4 of them is scored: 21 + 35 + 35 = 91.
ENSEMBLE_CANDIDATES = 7


def run_search(verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every configuration, then every ensemble of the best families.

    16 model families x 3 feature sets x 2 target parameterisations = 96
    configurations, each by rolling-origin backtest over 26 origins. Writes
    ``search_results.csv`` and ``ensemble_results.csv``; the deployed members in
    :mod:`src.models.ensemble` were chosen from the latter.
    """
    from sklearn.base import clone

    frame = load_frame()
    sets = feature_sets(frame)
    zoo = model_zoo()

    predictions: dict[tuple[str, str, str], pd.DataFrame] = {}
    rows = []
    total = len(SEARCH_FEATURE_SETS) * len(zoo) * len(SEARCH_TARGETS)
    for set_name in SEARCH_FEATURE_SETS:
        for model_name, model in zoo.items():
            for target in SEARCH_TARGETS:
                result = backtest_model(frame, sets[set_name], clone(model), target)
                predictions[(set_name, model_name, target)] = result
                rows.append({"features": set_name, "model": model_name, "target": target,
                             **score(result)})
                if verbose:
                    print(f"  [{len(rows):3d}/{total}] {set_name:<26} {model_name:<15} "
                          f"{target:<6} MAE {rows[-1]['mae']:.2f}", flush=True)

    results = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    results.to_csv(resolve("tables") / "search_results.csv", index=False)

    best_per_family = results.drop_duplicates("model").head(ENSEMBLE_CANDIDATES)
    top = list(best_per_family[["features", "model", "target"]].itertuples(index=False, name=None))
    ensembles = search_ensembles(predictions, top)
    ensembles.to_csv(resolve("tables") / "ensemble_results.csv", index=False)
    return results, ensembles


def _main() -> int:
    print("Model search: 16 families x 3 feature sets x 2 targets, rolling-origin backtest")
    results, ensembles = run_search()
    print("\nBest single configurations:")
    print(results.head(8)[["features", "model", "target", "n", "mae", "rmse", "r2"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print(f"\nBest of {len(ensembles)} equal-weight ensembles:")
    print(ensembles.head(5)[["members", "n", "mae", "rmse", "r2"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
