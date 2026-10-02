"""Explaining the deployed ensemble, not a stand-in for it.

``src/evaluate.py`` already answers RQ3 with SHAP and permutation importance,
but it does so on a single XGBoost model from the earlier model grid. The
system actually serves a four-member ensemble - Huber, Bayesian ridge,
XGBoost-MAE and LightGBM-MAE - so those figures explain *a* model rather than
*the* model, and a reader asking "why did the app say 4,650?" had nothing to
read. This module closes that gap.

Two explanations, because they answer different questions.

**Local** - why this district-season, in kg/ha (:func:`explain_row`). Every
member is decomposed exactly, with no sampling:

* the tree members through ``shap.TreeExplainer``, which is exact for trees;
* the linear members through ``coefficient x (value - training mean)``, which
  *is* the SHAP value for a linear model.

The two target parameterisations are then put on one scale. A member predicting
a change contributes kg/ha directly. A member predicting a ratio contributes
``anchor x value``, which is exact rather than approximate, because the
anchor multiplies the whole prediction:

    change mode:  P = anchor + base + sum(c)
    ratio  mode:  P = anchor x (base + sum(c)) = anchor x base + sum(anchor x c)

so in both cases ``P = A + sum(contributions)`` with ``A`` the member's own
baseline. Averaging over members gives

    forecast = mean(A) + sum(mean(contribution))

which reconciles to the kilogram. :func:`explain_row` returns that residual so
the claim can be checked rather than trusted, and a test asserts it.

Because every member predicts a departure from the previous same-season yield,
``mean(A)`` is essentially that previous yield - so the explanation reads the
way a forecaster would actually say it: *start from last season, then these
factors move it*.

**Global** - which drivers matter across many seasons
(:func:`ensemble_permutation_importance`). Permutation importance is
model-agnostic, so unlike SHAP it applies to the whole ensemble rather than to
its tree members. It is measured out of sample: the ensemble is fitted on
seasons before 2013 and permuted on 2013-2020, which it has never seen.
Shuffling a column in the training split instead would measure how much the
model *relied* on it, not how much it *helps*.

Run directly::

    python -m src.explain
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import SEED, TARGET, resolve
from src.features.build import ANCHOR, CATEGORICAL
from src.models.ensemble import EnsembleYieldModel
from src.models.search import feature_sets, load_frame

warnings.filterwarnings("ignore")

# Split for the global measurement: fit before, permute after.
GLOBAL_FIT_BEFORE = 2013
GLOBAL_LAST_YEAR = 2020

# Rows drawn from training to estimate the mean of the transformed matrix,
# which is the reference point a linear contribution is measured against.
BACKGROUND_ROWS = 400


def _original_feature(transformed: str, columns: list[str]) -> str | None:
    """Map a transformed column name back to the feature it came from.

    ``ColumnTransformer`` emits ``numeric__prev_yield`` and
    ``categorical__district_Ampara``; both must resolve to a single name a
    reader recognises, or a one-hot encoded district would appear as
    twenty-five separate drivers.
    """
    name = transformed.split("__", 1)[-1]
    if name in columns:
        return name
    # Longest match first, so a prefix that is itself a column cannot win over
    # the more specific one.
    for column in sorted(columns, key=len, reverse=True):
        if name.startswith(f"{column}_"):
            return column
    return None


def _member_contributions(member, row: pd.DataFrame, background: pd.DataFrame,
                          anchor: float) -> tuple[dict[str, float], float] | None:
    """One member's contributions in kg/ha, plus its own baseline in kg/ha."""
    _label, columns, mode, pipeline = member
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    matrix = preprocess.transform(row[columns])
    reference = preprocess.transform(background[columns]).mean(axis=0)
    names = list(preprocess.get_feature_names_out())

    if hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_, dtype=float).ravel()
        values = coefficients * (np.asarray(matrix, dtype=float)[0] - reference)
        base = float(model.intercept_) + float(coefficients @ reference)
    else:
        import shap

        explainer = shap.TreeExplainer(model)
        raw = explainer.shap_values(np.asarray(matrix, dtype=float))
        values = np.asarray(raw, dtype=float).reshape(len(names))
        base = float(np.ravel(explainer.expected_value)[0])

    # Put change and ratio members on the same kg/ha scale.
    if mode == "ratio":
        values, baseline = values * anchor, anchor * base
    else:
        baseline = anchor + base

    contributions: dict[str, float] = {}
    for name, value in zip(names, values):
        feature = _original_feature(name, columns)
        if feature is not None:
            contributions[feature] = contributions.get(feature, 0.0) + float(value)
    return contributions, float(baseline)


def explain_row(model: EnsembleYieldModel, row: pd.DataFrame,
                background: pd.DataFrame | None = None) -> dict:
    """Why the ensemble predicted what it did, for one district-season.

    Returns the per-feature contributions in kg/ha averaged over members, the
    baseline they depart from, the ensemble's own prediction, and the residual
    between the two - which should be zero to within floating point.
    """
    if background is None:
        background = load_frame().sample(
            min(BACKGROUND_ROWS, len(load_frame())), random_state=SEED)

    anchor = float(row[ANCHOR].iloc[0])
    per_member, baselines = [], []
    for member in model.fitted_:
        result = _member_contributions(member, row, background, anchor)
        if result is None:
            continue
        contributions, baseline = result
        per_member.append(contributions)
        baselines.append(baseline)

    if not per_member:
        return {}

    features = sorted({name for member in per_member for name in member})
    averaged = {name: float(np.mean([member.get(name, 0.0) for member in per_member]))
                for name in features}
    baseline = float(np.mean(baselines))
    predicted = float(model.predict(row)[0])

    table = (pd.DataFrame({"feature": list(averaged), "contribution": list(averaged.values())})
             .assign(magnitude=lambda d: d["contribution"].abs())
             .sort_values("magnitude", ascending=False)
             .drop(columns="magnitude")
             .reset_index(drop=True))

    return {
        "anchor": anchor,
        "baseline": baseline,
        "predicted": predicted,
        "contributions": table,
        "residual": predicted - (baseline + table["contribution"].sum()),
        "members": len(per_member),
    }


def ensemble_permutation_importance(n_repeats: int = 10, seed: int = SEED) -> pd.DataFrame:
    """Out-of-sample permutation importance for the ensemble as a whole.

    Model-agnostic, so it covers all four members rather than the tree ones -
    which is the reason it, and not SHAP, is the global figure reported for the
    deployed system.
    """
    frame = load_frame()
    sets = feature_sets(frame)
    train = frame[frame["year"] < GLOBAL_FIT_BEFORE]
    test = frame[(frame["year"] >= GLOBAL_FIT_BEFORE)
                 & (frame["year"] <= GLOBAL_LAST_YEAR)].reset_index(drop=True)

    model = EnsembleYieldModel(sets).fit(train)
    baseline_mae = float(np.abs(model.predict(test) - test[TARGET]).mean())

    # Only features some member actually uses, and never the anchor: permuting
    # prev_yield would destroy the quantity every member predicts a departure
    # from, so its "importance" would measure the parameterisation, not the
    # feature.
    used = sorted({column for _, columns, _, _ in model.fitted_ for column in columns})
    rng = np.random.default_rng(seed)

    rows = []
    for column in used:
        if column == ANCHOR:
            continue
        scores = []
        for _ in range(n_repeats):
            shuffled = test.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            scores.append(float(np.abs(model.predict(shuffled) - shuffled[TARGET]).mean()))
        rows.append({
            "feature": column,
            "mae_increase": float(np.mean(scores)) - baseline_mae,
            "std": float(np.std(scores)),
            "used_by_members": sum(column in columns for _, columns, _, _ in model.fitted_),
        })

    table = (pd.DataFrame(rows).sort_values("mae_increase", ascending=False)
             .reset_index(drop=True))
    table.attrs["baseline_mae"] = baseline_mae
    table.attrs["n_test"] = len(test)
    return table


def _main() -> int:
    frame = load_frame()

    print("Global drivers of the deployed ensemble")
    print("=" * 78)
    print(f"Permutation importance, fitted on seasons before {GLOBAL_FIT_BEFORE} and "
          f"permuted on\n{GLOBAL_FIT_BEFORE}-{GLOBAL_LAST_YEAR}, which the ensemble "
          "has never seen. Model-agnostic, so it\ncovers all four members rather than "
          "only the tree ones.\n")
    importance = ensemble_permutation_importance()
    print(f"baseline MAE {importance.attrs['baseline_mae']:,.2f} kg/ha on "
          f"{importance.attrs['n_test']} district-seasons\n")
    print(importance.head(15).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    output = resolve("tables") / "explain_ensemble_importance.csv"
    importance.to_csv(output, index=False)
    print(f"\nwritten -> {output}")

    # A worked local explanation, and the reconciliation that makes it checkable.
    print(f"\n{'=' * 78}")
    print("A single forecast, explained")
    print("=" * 78)
    import joblib

    bundle = joblib.load(resolve("models") / "final_ensemble.joblib")
    model = bundle["model"]
    row = frame[(frame["district"] == "Kurunegala") & (frame["season"] == "Yala")
                & (frame["year"] == 2018)]
    if row.empty:
        row = frame.tail(1)

    result = explain_row(model, row)
    print(f"{row['district'].iloc[0]} {row['season'].iloc[0]} {int(row['year'].iloc[0])}\n")
    print(f"  baseline (last season's yield, adjusted)   {result['baseline']:>10,.0f} kg/ha")
    for _, entry in result["contributions"].head(8).iterrows():
        print(f"    {entry['feature']:<38} {entry['contribution']:>+10,.1f}")
    print(f"  forecast                                   {result['predicted']:>10,.0f} kg/ha")
    print(f"\n  reconciliation residual: {result['residual']:+.6f} kg/ha "
          f"across {result['members']} members")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
