"""Model families not yet tried, evaluated on the identical backtest protocol.

``src/search.py`` already covers sixteen estimators: the regularised linear
family, robust regression, SVR, k-nearest neighbours, two forests and four
boosting implementations. This module asks whether anything *outside* that set
does better, and it deliberately reaches beyond the supervised-tabular framing
that the rest of the project assumes.

Four families, each included because it answers a question the existing zoo
cannot:

``sklearn extras``
    Estimators absent from the zoo. The important one is median (quantile)
    regression: pinball loss at tau = 0.5 **is** mean absolute error, so this
    is the only linear model that optimises the headline metric directly
    rather than optimising squared error and being judged on MAE.

``panel econometrics``
    A mixed-effects model with a random intercept per district. This is the
    textbook specification for panel data and is what an agricultural
    economist would fit first. Machine-learning papers on yield almost never
    try it, which makes it important to establish whether the pooled ML models are
    beating a properly specified panel regression or merely an unspecified
    one.

``classical time series``
    ARIMA and Holt's linear trend, fitted per district-season series. A
    genuinely different paradigm: no cross-district pooling, no features, only
    each series' own history. Much of the crop-forecasting literature is built
    this way, so a like-for-like comparison is owed.

``ensemble weighting``
    The deployed model averages four members equally. Fitted weights are
    tested here in a strictly nested way - weights for origin T are estimated
    only from origins before T - because fitting weights on the same origins
    used to score them is precisely the error identified in the benchmark
    paper (D-12).

Everything is scored by rolling-origin backtest over origins 1995-2020, paired
by origin, identical to ``src/search.py``. Nothing is selected on the test
split.

Run directly::

    python -m src.experiments.alt_models
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import SEED, TARGET
from src.features.build import ANCHOR
from src.models.search import (
    FIRST_ORIGIN,
    LAST_ORIGIN,
    backtest_model,
    feature_sets,
    load_frame,
    paired_test,
    score,
)

warnings.filterwarnings("ignore")

# Weights for origin T are fitted on the WINDOW origins immediately before it.
# Six is a compromise: long enough that four weights are not fitted on noise,
# short enough that the fit reflects recent member behaviour.
STACK_WINDOW = 6


# --------------------------------------------------------------------------- #
# Family 1 - estimators absent from the existing zoo
# --------------------------------------------------------------------------- #

def extra_zoo() -> dict:
    """Model types ``src/search.py`` does not cover, one per distinct idea."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import (
        ARDRegression,
        QuantileRegressor,
        RANSACRegressor,
        Ridge,
        TheilSenRegressor,
    )
    from sklearn.neural_network import MLPRegressor

    return {
        # Median regression: the pinball loss at tau=0.5 is exactly MAE, so
        # this optimises the reported metric instead of a proxy for it.
        "quantile_median": QuantileRegressor(quantile=0.5, alpha=1e-3, solver="highs"),
        # sklearn's own boosting with an absolute-error loss - a third
        # implementation alongside XGBoost and LightGBM, useful because the
        # three differ in split-finding and regularisation defaults.
        "gbm_absolute": GradientBoostingRegressor(loss="absolute_error", n_estimators=500,
                                                  learning_rate=0.03, max_depth=3,
                                                  subsample=0.8, random_state=SEED),
        "adaboost_linear": AdaBoostRegressor(n_estimators=300, learning_rate=0.05,
                                             loss="linear", random_state=SEED),
        # High-breakdown robust estimators. Huber downweights outliers; these
        # two exclude them, which is a stronger response to the fat tails.
        "theil_sen": TheilSenRegressor(random_state=SEED, max_subpopulation=2000,
                                       n_jobs=-1),
        "ransac": RANSACRegressor(estimator=Ridge(alpha=1.0), random_state=SEED,
                                  min_samples=0.6, max_trials=200),
        # Latent-variable regression, standard in agronomy and remote sensing
        # where predictors are numerous and collinear - exactly this design.
        "pls": PLSRegression(n_components=8, scale=False),
        # Sparse Bayesian linear model; prunes irrelevant predictors through
        # the prior rather than a penalty path.
        "ard": ARDRegression(),
        "kernel_ridge_rbf": KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01),
        # Small-data nonparametric method, common in the yield literature.
        # The white-noise term matters here: 85% of error variance is
        # idiosyncratic, so a kernel without a noise floor will overfit it.
        "gaussian_process": GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=10.0) + WhiteKernel(1.0),
            alpha=1e-6, normalize_y=True, random_state=SEED),
        # Re-run for the comparison table: the literature search found Sri
        # Lankan work favouring neural networks, so the number belongs here.
        "mlp_16_8": MLPRegressor(hidden_layer_sizes=(16, 8), max_iter=2000,
                                 early_stopping=True, random_state=SEED),
    }


def run_extra_zoo(frame: pd.DataFrame, sets: dict) -> tuple[pd.DataFrame, dict]:
    """Backtest every extra estimator across feature sets and target modes."""
    rows, predictions = [], {}
    for name, model in extra_zoo().items():
        for set_name, columns in sets.items():
            for mode in ("change", "ratio"):
                key = (name, set_name, mode)
                try:
                    from sklearn.base import clone

                    predicted = backtest_model(frame, columns, clone(model), mode)
                except Exception as error:                      # noqa: BLE001
                    rows.append({"model": name, "features": set_name, "target": mode,
                                 "mae": np.nan, "note": type(error).__name__})
                    continue
                predictions[key] = predicted
                rows.append({"model": name, "features": set_name, "target": mode,
                             **score(predicted), "note": ""})
    table = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    return table, predictions


# --------------------------------------------------------------------------- #
# Family 2 - panel econometrics
# --------------------------------------------------------------------------- #

def backtest_mixed_effects(frame: pd.DataFrame, columns: list[str],
                           target_mode: str = "change") -> pd.DataFrame:
    """Linear mixed model: pooled slopes, a random intercept per district.

    The pooled linear models in the zoo give every district the same intercept,
    and the tree models must spend splits re-learning district identity. A
    random intercept states the structure directly: districts differ in level,
    and that difference is drawn from a distribution rather than estimated
    freely, which shrinks the estimate for districts with few observations.
    Given the sparse conflict-period records in the north, that shrinkage is
    the specification's main argument.

    Both target modes are worth running. On the level target the random
    intercept has obvious work to do, because district mean yields differ by a
    factor of two. On the change target it may have none, and a variance
    estimated at zero is a finding rather than a failure - it says that once
    each district is differenced against its own previous season, no district
    level remains to absorb.
    """
    import statsmodels.api as sm

    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(frame[c])]
    rows, singular = [], 0
    for origin in range(FIRST_ORIGIN, LAST_ORIGIN + 1):
        history = frame[frame["year"] < origin]
        current = frame[frame["year"] == origin]
        if len(history) < 200 or current.empty:
            continue

        design = _mixed_design(history, numeric)
        anchor_train = history[ANCHOR].to_numpy(float)
        anchor_test = current[ANCHOR].to_numpy(float)
        target = (history[TARGET].to_numpy(float) - anchor_train if target_mode == "change"
                  else history[TARGET].to_numpy(float))
        means, stds = design.mean(), design.std().replace(0.0, 1.0)

        # The target is centred rather than relying on a fitted intercept. With
        # a near-singular random-effects covariance the optimiser returns an
        # intercept of zero while fitting every slope correctly, which on the
        # level target leaves predictions centred on zero instead of on 3,500
        # kg/ha. Centring removes the intercept from the optimisation and the
        # mean is added back afterwards.
        offset = float(np.mean(target))
        try:
            fitted = sm.MixedLM(target - offset, ((design - means) / stds).fillna(0.0),
                                groups=history["district"]).fit(method="lbfgs")
        except Exception:                                        # noqa: BLE001
            continue

        future = ((_mixed_design(current, numeric).reindex(columns=design.columns)
                   - means) / stds).fillna(0.0)
        predicted = fitted.predict(future).to_numpy() + offset

        # Random intercepts apply only to districts seen in training; a district
        # absent from history falls back to the fixed effect alone. A singular
        # covariance means the estimated between-district variance is zero, in
        # which case every random intercept is zero and the model collapses to
        # pooled OLS - recorded rather than treated as an error.
        try:
            effects = {group: float(np.asarray(value).ravel()[0])
                       for group, value in fitted.random_effects.items()}
            predicted = predicted + current["district"].map(effects).fillna(0.0).to_numpy()
        except ValueError:
            singular += 1

        rows.append(pd.DataFrame({
            "origin": origin, "district": current["district"].to_numpy(),
            "season": current["season"].to_numpy(),
            "actual": current[TARGET].to_numpy(),
            "predicted": anchor_test + predicted if target_mode == "change" else predicted}))

    combined = pd.concat(rows, ignore_index=True)
    combined.attrs["singular_origins"] = singular
    return combined


def _mixed_design(frame: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    """Numeric predictors plus a season indicator, median-filled."""
    design = frame[numeric].astype(float).copy()
    design["is_maha"] = (frame["season"] == "Maha").astype(float).to_numpy()
    return design.fillna(design.median(numeric_only=True))


# --------------------------------------------------------------------------- #
# Family 3 - classical time series, one series per district-season
# --------------------------------------------------------------------------- #

def backtest_series_model(frame: pd.DataFrame, kind: str = "arima") -> pd.DataFrame:
    """Fit each district-season series independently and forecast one step.

    No pooling and no predictors: each of the 50 series sees only its own past.
    This is how much of the crop-forecasting literature works, and it is the
    fair test of whether pooling 25 districts into one model earns its keep.
    """
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    rows = []
    for origin in range(FIRST_ORIGIN, LAST_ORIGIN + 1):
        current = frame[frame["year"] == origin]
        if current.empty:
            continue
        for _, target_row in current.iterrows():
            series = frame[(frame["district"] == target_row["district"])
                           & (frame["season"] == target_row["season"])
                           & (frame["year"] < origin)].sort_values("year")[TARGET]
            if len(series) < 8:
                continue

            values = series.to_numpy(float)
            try:
                if kind == "arima":
                    forecast = ARIMA(values, order=(1, 1, 0),
                                     enforce_stationarity=False).fit().forecast(1)[0]
                else:
                    forecast = ExponentialSmoothing(
                        values, trend="add", damped_trend=True,
                        initialization_method="estimated").fit().forecast(1)[0]
            except Exception:                                    # noqa: BLE001
                forecast = values[-1]                            # fall back to persistence
            if not np.isfinite(forecast):
                forecast = values[-1]

            rows.append({"origin": origin, "district": target_row["district"],
                         "season": target_row["season"],
                         "actual": float(target_row[TARGET]), "predicted": float(forecast)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Family 4 - fitted ensemble weights, estimated strictly out of sample
# --------------------------------------------------------------------------- #

def deployed_members(frame: pd.DataFrame, sets: dict) -> dict:
    """Backtest predictions for the four members the app actually serves."""
    from src.models.ensemble import _members

    predictions = {}
    for label, set_name, mode, estimator in _members():
        predictions[label] = backtest_model(frame, sets[set_name], estimator, mode)
    return predictions


def nested_weight_test(members: dict) -> pd.DataFrame:
    """Fitted weights vs equal weights, with weights fitted only on the past.

    At origin T the weights come from the ``STACK_WINDOW`` origins before T.
    Those member predictions were themselves produced by models trained on data
    earlier still, so nothing from T or later touches the weighting. Equal
    weights are scored on the same restricted origins, so the two are compared
    on identical rows rather than on different amounts of data.
    """
    from scipy.optimize import nnls

    keys = ["origin", "district", "season"]
    labels = list(members)
    aligned = [members[label].sort_values(keys).reset_index(drop=True) for label in labels]
    base = aligned[0][keys + ["actual"]].copy()
    stacked = np.column_stack([frame["predicted"].to_numpy() for frame in aligned])

    origins = np.sort(base["origin"].unique())
    rows, weight_log = [], []
    for origin in origins[STACK_WINDOW:]:
        window = (base["origin"] >= origin - STACK_WINDOW) & (base["origin"] < origin)
        current = base["origin"] == origin
        if not window.any() or not current.any():
            continue

        # Non-negative least squares on the members' errors: weights cannot go
        # negative, which keeps the combination a genuine average rather than
        # an unconstrained regression that can extrapolate wildly.
        anchor = stacked[window.to_numpy()].mean(axis=1)
        weights, _ = nnls(stacked[window.to_numpy()] - anchor[:, None],
                          base.loc[window, "actual"].to_numpy(float) - anchor)
        weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(labels), 1 / len(labels))
        weight_log.append({"origin": int(origin), **dict(zip(labels, weights.round(3)))})

        block = base.loc[current, keys + ["actual"]].copy()
        block["fitted"] = stacked[current.to_numpy()] @ weights
        block["equal"] = stacked[current.to_numpy()].mean(axis=1)
        rows.append(block)

    combined = pd.concat(rows, ignore_index=True)
    fitted = combined.rename(columns={"fitted": "predicted"})[keys + ["actual", "predicted"]]
    equal = combined.rename(columns={"equal": "predicted"})[keys + ["actual", "predicted"]]

    comparison = pd.DataFrame([
        {"weighting": "equal (deployed)", **score(equal)},
        {"weighting": "fitted (nested NNLS)", **score(fitted)},
    ])
    comparison.attrs["paired"] = paired_test(fitted, equal)
    comparison.attrs["weights"] = pd.DataFrame(weight_log)
    return comparison


# --------------------------------------------------------------------------- #

def augmented_ensemble_search(frame: pd.DataFrame, sets: dict, members: dict,
                              cached: dict | None = None,
                              arima: pd.DataFrame | None = None,
                              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Does any new model *add* to the ensemble, even without beating it alone?

    This is the question the head-to-head table cannot answer. Averaging pays
    for **diversity**, not individual strength: a member that is slightly worse
    on its own still helps if it is wrong on different district-seasons. The
    Gaussian process, the latent-variable regression and the per-series ARIMA
    all fail differently from a boosted tree, so each is a plausible addition
    despite losing the head-to-head.

    Two results are returned because one of them is unbiased and the other is
    the one most papers report. The full-origin search picks the best
    combination using the same 26 origins it is scored on, which is mild
    selection bias. The nested check chooses on origins 1995-2012 only and
    scores the winner on 2013-2020, which no selection has touched. Where the
    two disagree, the nested one is the finding.

    Every combination is scored on **one** common set of district-seasons - the
    rows covered by every candidate in the pool. Without that, a combination
    containing ARIMA would be scored on 1,227 rows while the four-member
    ensemble was scored on 1,236, and the nine-row difference alone moves MAE
    by more than any of the models do. That artefact is large enough here to
    reverse the ranking, so it is not a technicality.
    """
    from itertools import combinations

    from sklearn.base import clone

    candidates = {
        # Best configuration of each genuinely distinct new family, taken from
        # the head-to-head table above.
        "gbm_absolute": ("base + expanded lags", "ratio", extra_zoo()["gbm_absolute"]),
        "ard": ("base + expanded lags", "change", extra_zoo()["ard"]),
        "quantile_median": ("base", "change", extra_zoo()["quantile_median"]),
        "gaussian_process": ("base + expanded lags", "change", extra_zoo()["gaussian_process"]),
        "pls": ("base + expanded lags", "change", extra_zoo()["pls"]),
    }
    cached = cached or {}
    pool = dict(members)
    for label, (set_name, mode, estimator) in candidates.items():
        key = (label, set_name, mode)
        pool[label] = (cached[key] if key in cached
                       else backtest_model(frame, sets[set_name], clone(estimator), mode))
    # A per-series model shares no machinery at all with the pooled members,
    # which makes it the most diverse candidate available.
    pool["arima_series"] = arima if arima is not None else backtest_series_model(frame, "arima")

    deployed = list(members)
    additions = [label for label in pool if label not in deployed]

    keys = ["origin", "district", "season"]
    common = pool[deployed[0]][keys]
    for label in pool:
        common = common.merge(pool[label][keys], on=keys)

    rows = []
    for size in range(0, 3):
        for extra in combinations(additions, size):
            label = "deployed" + ("" if not extra else " + " + " + ".join(extra))
            combined = _blend(pool, deployed + list(extra)).merge(common, on=keys)
            early = combined[combined["origin"] <= 2012]
            late = combined[combined["origin"] > 2012]
            rows.append({
                "members": label, "added": len(extra),
                **score(combined),
                "mae_choose_on_1995_2012": score(early)["mae"] if len(early) else np.nan,
                "mae_score_on_2013_2020": score(late)["mae"] if len(late) else np.nan,
            })
    table = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    assert table["n"].nunique() == 1, "combinations must be scored on identical rows"

    # The nested verdict: pick by the early window, report the late window.
    nested = table.sort_values("mae_choose_on_1995_2012").reset_index(drop=True)
    return table, nested


def _blend(pool: dict, labels: list[str]) -> pd.DataFrame:
    """Equal-weight average over the district-seasons every member covers."""
    keys = ["origin", "district", "season"]
    common = pool[labels[0]][keys]
    for label in labels[1:]:
        common = common.merge(pool[label][keys], on=keys)

    aligned = [pool[label].merge(common, on=keys).sort_values(keys).reset_index(drop=True)
               for label in labels]
    blended = aligned[0][keys + ["actual"]].copy()
    blended["predicted"] = np.column_stack(
        [frame["predicted"].to_numpy() for frame in aligned]).mean(axis=1)
    return blended


def _align(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict two prediction frames to the district-seasons they share."""
    keys = ["origin", "district", "season"]
    common = left[keys].merge(right[keys], on=keys)
    return (left.merge(common, on=keys).sort_values(keys).reset_index(drop=True),
            right.merge(common, on=keys).sort_values(keys).reset_index(drop=True))


def _banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def _main() -> int:
    from src.config import resolve

    frame = load_frame()
    sets = feature_sets(frame)
    print(f"Modelling frame: {len(frame):,d} rows, origins {FIRST_ORIGIN}-{LAST_ORIGIN}")

    _banner("Family 1 - estimators absent from the existing zoo")
    table, zoo_predictions = run_extra_zoo(frame, sets)
    best = table.dropna(subset=["mae"]).groupby("model", as_index=False).first()
    print(best.sort_values("mae")[["model", "features", "target", "mae", "rmse", "r2"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    _banner("Family 2 - panel econometrics (random intercept per district)")
    mixed_rows, mixed_predictions = [], {}
    for mode in ("change", "level"):
        predicted = backtest_mixed_effects(frame, sets["base + expanded lags"], mode)
        mixed_predictions[mode] = predicted
        mixed_rows.append({"model": f"mixed_effects_lm ({mode} target)",
                           "singular_origins": predicted.attrs["singular_origins"],
                           **score(predicted)})
    print(pd.DataFrame(mixed_rows).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    _banner("Family 3 - classical time series, no pooling, no predictors")
    series_rows, series_predictions = [], {}
    for kind in ("arima", "holt"):
        predicted = backtest_series_model(frame, kind)
        series_predictions[kind] = predicted
        series_rows.append({"model": f"{kind} (per district-season)", **score(predicted)})
    print(pd.DataFrame(series_rows).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    _banner("Family 4 - fitted ensemble weights, estimated only on earlier origins")
    members = deployed_members(frame, sets)
    comparison = nested_weight_test(members)
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    paired = comparison.attrs["paired"]
    print(f"\nfitted - equal: {paired['mean_difference']:+.2f} kg/ha  "
          f"CI [{paired['ci_low']:+.2f}, {paired['ci_high']:+.2f}]  "
          f"{'SIGNIFICANT' if paired['significant'] else 'not significant'}")
    print("\nFitted weights by origin (last five):")
    print(comparison.attrs["weights"].tail(5).to_string(index=False))

    # --------------------------------------------------------------------- #
    # One table, every candidate against the deployed ensemble on identical
    # origins, so the comparison is not spread across four separate outputs.
    # --------------------------------------------------------------------- #
    _banner("All families against the deployed ensemble")
    from src.models.search import ensemble

    deployed = ensemble(members, list(members))
    candidates = {"DEPLOYED equal-weight ensemble (4 members)": deployed}
    for mode, predicted in mixed_predictions.items():
        candidates[f"mixed_effects_lm ({mode})"] = predicted
    for kind, predicted in series_predictions.items():
        candidates[f"{kind} per series"] = predicted
    for _, row in best.sort_values("mae").head(4).iterrows():
        key = (row["model"], row["features"], row["target"])
        if key in zoo_predictions:
            candidates[f"{row['model']} / {row['features']} / {row['target']}"] = zoo_predictions[key]

    summary = []
    for label, predicted in candidates.items():
        # ARIMA and Holt skip series shorter than eight seasons, so scoring
        # them on their own rows and the ensemble on its rows would compare
        # two different test sets. Both sides are restricted to the rows they
        # share before any difference is taken.
        left, right = _align(predicted, deployed)
        is_reference = predicted is deployed
        paired_vs = paired_test(left, right)
        summary.append({
            "model": label, **score(left),
            "vs deployed": paired_vs["mean_difference"],
            # The reference row is a comparison with itself; reporting it as a
            # significant zero difference would be nonsense.
            "significant": "-" if is_reference
                           else ("yes" if paired_vs["significant"] else "no"),
        })
    summary_table = (pd.DataFrame(summary).sort_values("mae")
                     .reset_index(drop=True)
                     [["model", "n", "mae", "rmse", "r2", "mape", "vs deployed", "significant"]])
    print(summary_table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\n'vs deployed' is the paired MAE difference in kg/ha: negative beats the "
          "deployed ensemble.\nSignificance is a 20,000-sample bootstrap CI paired by origin.")

    _banner("Family 5 - does any new model ADD to the ensemble as an extra member?")
    augmented, nested = augmented_ensemble_search(
        frame, sets, members, cached=zoo_predictions, arima=series_predictions["arima"])
    print("Ranked on all 26 origins (mild selection bias - the winner was chosen here):")
    print(augmented.head(8)[["members", "added", "mae", "rmse", "r2"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    baseline_row = augmented[augmented["members"] == "deployed"].iloc[0]
    best_row = nested.iloc[0]
    print("\nNested check - combination chosen on 1995-2012, scored on 2013-2020:")
    print(f"  chosen:   {best_row['members']}")
    print(f"  its MAE on 2013-2020:        {best_row['mae_score_on_2013_2020']:,.2f}")
    print(f"  deployed MAE on 2013-2020:   {baseline_row['mae_score_on_2013_2020']:,.2f}")
    verdict = ("the addition holds up out of sample"
               if best_row["mae_score_on_2013_2020"] < baseline_row["mae_score_on_2013_2020"]
               else "the addition does NOT hold up - it was selection noise")
    print(f"  verdict:  {verdict}")


    output = resolve("tables") / "alt_models.csv"
    table.to_csv(output, index=False)
    summary_output = resolve("tables") / "alt_models_summary.csv"
    summary_table.to_csv(summary_output, index=False)
    augmented_output = resolve("tables") / "alt_models_ensemble_search.csv"
    augmented.to_csv(augmented_output, index=False)
    print(f"written -> {output}\nwritten -> {summary_output}\nwritten -> {augmented_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
