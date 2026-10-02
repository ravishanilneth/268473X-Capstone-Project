"""The production model: an equal-weight ensemble of four diverse regressors.

Chosen by systematic search (``src/search.py``) over 96 configurations - 16
model families x 3 feature sets x 2 target parameterisations - plus 91 ensemble
combinations, all evaluated by rolling-origin backtest over 26 origins and
paired by origin. Nothing was selected on the 2017-2020 test split.

Why an ensemble, and why these four
-----------------------------------
The members disagree in useful ways. Huber and Bayesian Ridge are linear and
extrapolate a trend but cannot represent interactions; the two boosted
ensembles do the reverse. One member predicts the *change* from last season and
another the *ratio*, so they fail differently when yield levels shift. Averaging
them beat every single configuration by a statistically significant margin,
which averaging only does when members make genuinely different mistakes.

Equal weights, deliberately. Fitting weights on the same 26 origins used to
evaluate them would be selection on the evaluation data, and with 26 points the
fitted weights would largely be noise.

Design choices that survived testing, with what they were worth:

* MAE / Huber objectives over squared error - the change target has fat tails
  (kurtosis 2.9), and robust losses stop a handful of extreme seasons dominating.
* An expanded lag structure (17 features: deeper lags, momentum, acceleration,
  volatility, deviation from own trajectory, the other season's yield).
* Pooling all districts in one model. Per-district models were **significantly
  worse** (+19.8 kg/ha), and per-zone and per-season splits were worse too -
  the data is too thin to support separate fits.

Run directly::

    python -m src.models.ensemble
"""

from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, HuberRegressor
from sklearn.pipeline import Pipeline

from src.config import CFG, SEED, TARGET, resolve
from src.models.estimators import build_preprocessor
from src.models.search import ANCHOR, feature_sets, load_frame, paired_test, score
from src.models.train import metrics

warnings.filterwarnings("ignore")


def _members():
    """(label, feature-set name, target mode, estimator) for each member."""
    import lightgbm as lgb
    from xgboost import XGBRegressor

    return [
        ("huber", "base", "change",
         HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=1000)),
        ("bayesian_ridge", "base + expanded lags", "change",
         BayesianRidge()),
        ("xgboost_mae", "base + expanded lags", "change",
         XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=3,
                      objective="reg:absoluteerror", subsample=0.8, colsample_bytree=0.8,
                      random_state=SEED, n_jobs=-1, tree_method="hist")),
        ("lightgbm_mae", "base + expanded + weather", "ratio",
         lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15,
                           min_child_samples=15, objective="mae",
                           random_state=SEED, n_jobs=-1, verbose=-1)),
    ]


class EnsembleYieldModel:
    """Fits every member and averages their kg/ha predictions.

    Each member owns its own feature set and target parameterisation, so
    predictions are converted back to kg/ha *before* averaging - averaging a
    change against a ratio would be meaningless.
    """

    def __init__(self, sets: dict[str, list[str]], seed: int = SEED):
        self.sets = sets
        self.seed = seed
        self.fitted_: list[tuple[str, list[str], str, Pipeline]] = []

    def fit(self, frame: pd.DataFrame) -> "EnsembleYieldModel":
        self.fitted_ = []
        anchor = frame[ANCHOR].to_numpy(dtype=float)
        actual = frame[TARGET].to_numpy(dtype=float)

        for label, set_name, mode, estimator in _members():
            columns = self.sets[set_name]
            pipeline = Pipeline([("preprocess", build_preprocessor(columns)), ("model", estimator)])
            target = actual - anchor if mode == "change" else actual / anchor
            pipeline.fit(frame[columns], target)
            self.fitted_.append((label, columns, mode, pipeline))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        anchor = frame[ANCHOR].to_numpy(dtype=float)
        predictions = []
        for _, columns, mode, pipeline in self.fitted_:
            raw = pipeline.predict(frame[columns])
            predictions.append(anchor + raw if mode == "change" else anchor * raw)
        return np.mean(np.column_stack(predictions), axis=1)

    def predict_members(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        """Per-member predictions, for explaining disagreement in the app."""
        anchor = frame[ANCHOR].to_numpy(dtype=float)
        out = {}
        for label, columns, mode, pipeline in self.fitted_:
            raw = pipeline.predict(frame[columns])
            out[label] = anchor + raw if mode == "change" else anchor * raw
        return out


def backtest(frame: pd.DataFrame, first: int = 1995, last: int = 2020) -> pd.DataFrame:
    sets = feature_sets(frame)
    rows = []
    for origin in range(first, last + 1):
        history = frame[frame["year"] < origin]
        current = frame[frame["year"] == origin]
        if len(history) < 200 or current.empty:
            continue
        model = EnsembleYieldModel(sets).fit(history)
        rows.append(pd.DataFrame({
            "origin": origin, "district": current["district"].to_numpy(),
            "season": current["season"].to_numpy(),
            "actual": current[TARGET].to_numpy(), "predicted": model.predict(current),
        }))
    return pd.concat(rows, ignore_index=True)


def fit_and_persist(frame: pd.DataFrame) -> "EnsembleYieldModel":
    """Fit on everything before the stress period and save for the app.

    The class is re-imported by its package path rather than used from the
    local namespace. Running this module as ``python -m src.models.ensemble``
    executes it as ``__main__``, so a class defined here pickles as
    ``__main__.EnsembleYieldModel`` and cannot be unpickled by anything that
    did not itself start from this file - the Streamlit app included. Importing
    it as ``src.final_model.EnsembleYieldModel`` gives the pickle a module path
    that resolves from anywhere.
    """
    from src.models.ensemble import EnsembleYieldModel as PortableEnsemble

    cutoff = CFG["split"]["stress_test"]["start"]
    training = frame[frame["year"] < cutoff]
    model = PortableEnsemble(feature_sets(frame)).fit(training)

    path = resolve("models") / "final_ensemble.joblib"
    joblib.dump({"model": model, "sets": feature_sets(frame), "seed": SEED,
                 "trained_through": int(training["year"].max())}, path)
    return model


def _main() -> int:
    frame = load_frame()
    print(f"Modelling frame: {len(frame):,d} rows, {frame.shape[1]} columns\n")

    predictions = backtest(frame)
    predictions.to_csv(resolve("tables") / "final_ensemble_backtest.csv", index=False)
    final = score(predictions)

    # The app's entire "past outlook" view reads past_predictions.csv, which had
    # no producer in src/ - it existed only because it was generated once by
    # hand. Writing it here closes that reproducibility hole. It extends the
    # headline backtest across the agrochemical-ban years so a user can select
    # them, flagged so nothing downstream mistakes them for headline material.
    stress_start = CFG["split"]["stress_test"]["start"]
    past = backtest(frame, first=1995, last=CFG["period"]["last_year"])
    past["stress_year"] = past["origin"] >= stress_start
    past.to_csv(resolve("tables") / "past_predictions.csv", index=False)
    normal, shock = past[~past["stress_year"]], past[past["stress_year"]]
    print(f"Past predictions: {len(past):,d} rows, origins "
          f"{int(past['origin'].min())}-{int(past['origin'].max())}  "
          f"(headline {len(normal):,d} MAE {score(normal)['mae']:.2f} | "
          f"stress {len(shock):,d} MAE {score(shock)['mae']:.2f})\n")

    # Reference points, recomputed here so the comparison is self-contained.
    reference = []
    for origin in range(1995, 2021):
        current = frame[frame["year"] == origin]
        if current.empty or len(frame[frame["year"] < origin]) < 200:
            continue
        reference.append(pd.DataFrame({
            "origin": origin, "district": current["district"].to_numpy(),
            "season": current["season"].to_numpy(), "actual": current[TARGET].to_numpy(),
            "predicted": current["yield_ma3"].fillna(current["prev_yield"]).to_numpy()}))
    baseline = pd.concat(reference, ignore_index=True)

    print("=" * 78)
    print("FINAL ENSEMBLE - rolling-origin backtest, 26 origins")
    print("=" * 78)
    print(f"  MAE   {final['mae']:8.2f} kg/ha")
    print(f"  RMSE  {final['rmse']:8.2f} kg/ha")
    print(f"  R2    {final['r2']:8.3f}")
    print(f"  MAPE  {final['mape']:8.2f} %")

    base = score(baseline)
    test = paired_test(predictions, baseline)
    print(f"\n  vs moving-average baseline (MAE {base['mae']:.2f}): "
          f"{test['mean_difference']:+.1f} kg/ha, CI [{test['ci_low']:+.1f}, {test['ci_high']:+.1f}], "
          f"win rate {test['win_rate']:.0%} -> {'SIGNIFICANT' if test['significant'] else 'ns'}")
    print(f"  skill score: {1 - final['mae'] / base['mae']:.1%}")

    fit_and_persist(frame)
    with open(resolve("models") / "final_ensemble_metrics.json", "w", encoding="utf-8") as fh:
        json.dump({"backtest": final, "baseline": base, "vs_baseline": test}, fh, indent=2)
    print(f"\n  saved -> {resolve('models') / 'final_ensemble.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
