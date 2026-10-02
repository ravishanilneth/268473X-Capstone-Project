"""Guards on the ensemble explanation.

The explanation's whole claim is that it *accounts for* the prediction rather
than gesturing at it, so the assertions here are about arithmetic:

* the contributions plus the baseline must equal what the model predicted, to
  within floating point - an explanation that does not add up is decoration;
* all four members must be decomposed, not only the two SHAP can handle, since
  explaining half the ensemble was the gap this module exists to close;
* one-hot columns must fold back into the feature a reader recognises, or a
  district would appear as twenty-five separate drivers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import SEED, resolve
from src.explain import _original_feature, explain_row
from src.features.build import ANCHOR


@pytest.fixture(scope="module")
def model():
    joblib = pytest.importorskip("joblib")
    path = resolve("models") / "final_ensemble.joblib"
    if not path.exists():
        pytest.skip("final ensemble not built")
    return joblib.load(path)["model"]


@pytest.fixture(scope="module")
def frame():
    from src.models.search import load_frame

    return load_frame()


@pytest.fixture(scope="module")
def background(frame):
    from src.explain import BACKGROUND_ROWS

    return frame.sample(min(BACKGROUND_ROWS, len(frame)), random_state=SEED)


def _row(frame: pd.DataFrame, district: str, season: str, year: int) -> pd.DataFrame:
    row = frame[(frame["district"] == district) & (frame["season"] == season)
                & (frame["year"] == year)]
    if row.empty:
        pytest.skip(f"no row for {district} {season} {year}")
    return row


@pytest.mark.parametrize(("district", "season", "year"), [
    ("Kurunegala", "Yala", 2018),
    ("Anuradhapura", "Maha", 2015),
    ("Ampara", "Yala", 2010),
])
def test_contributions_account_for_the_prediction(model, frame, background,
                                                  district, season, year):
    """baseline + contributions must equal the prediction, not approximate it."""
    result = explain_row(model, _row(frame, district, season, year), background)
    total = result["baseline"] + result["contributions"]["contribution"].sum()
    assert total == pytest.approx(result["predicted"], abs=1e-3)
    assert abs(result["residual"]) < 1e-3


def test_every_member_is_decomposed(model, frame, background):
    """SHAP alone covers only the tree members; the linear ones need coefficients."""
    result = explain_row(model, _row(frame, "Kurunegala", "Yala", 2018), background)
    assert result["members"] == len(model.fitted_) == 4


def test_the_baseline_sits_near_the_anchor(model, frame, background):
    """Every member predicts a departure from the previous same-season yield.

    So the point the contributions start from should be close to that yield. If
    it drifts far away, the change/ratio conversion in ``_member_contributions``
    is wrong even though the total may still reconcile.
    """
    row = _row(frame, "Kurunegala", "Yala", 2018)
    result = explain_row(model, row, background)
    anchor = float(row[ANCHOR].iloc[0])
    assert abs(result["baseline"] - anchor) < 0.25 * anchor


def test_contributions_are_returned_largest_first(model, frame, background):
    result = explain_row(model, _row(frame, "Kurunegala", "Yala", 2018), background)
    magnitudes = result["contributions"]["contribution"].abs().tolist()
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_one_hot_columns_fold_back_into_one_driver():
    columns = ["district", "season", "climate_zone", "prev_yield", "yield_ma3"]
    assert _original_feature("categorical__district_Ampara", columns) == "district"
    assert _original_feature("categorical__climate_zone_Dry", columns) == "climate_zone"
    assert _original_feature("categorical__season_Maha", columns) == "season"
    assert _original_feature("numeric__prev_yield", columns) == "prev_yield"
    assert _original_feature("numeric__unrelated_thing", columns) is None


def test_no_usable_feature_is_silently_dropped(model, frame, background):
    """Every driver that reaches a model must appear in the explanation.

    Four columns legitimately do not: ``x_rain_m5``, ``x_rain_m6``,
    ``x_tmax_m5`` and ``x_tmax_m6`` are entirely missing, because Yala's
    cut-off window spans only four months and so has no fifth or sixth. The
    imputer drops all-empty columns before the model ever sees them, so they
    have no contribution to report. Any *other* absence is a mapping bug.
    """
    result = explain_row(model, _row(frame, "Kurunegala", "Yala", 2018), background)
    explained = set(result["contributions"]["feature"])
    used = {column for _, columns, _, _ in model.fitted_ for column in columns}
    reaches_model = {column for column in used if frame[column].notna().any()}

    assert reaches_model <= explained, reaches_model - explained
    # And confirm the exclusions really are empty rather than merely absent.
    for column in used - reaches_model:
        assert frame[column].isna().all(), column


def test_global_importance_excludes_the_anchor():
    """Shuffling prev_yield corrupts the starting point, not just the feature."""
    path = resolve("tables") / "explain_ensemble_importance.csv"
    if not path.exists():
        pytest.skip("global importance not computed")
    table = pd.read_csv(path)
    assert ANCHOR not in set(table["feature"])
    assert (table["mae_increase"].diff().dropna() <= 0).all(), "not sorted by effect"


def test_global_importance_is_positive_for_the_leading_drivers():
    """A driver that helps must make error rise when it is shuffled."""
    path = resolve("tables") / "explain_ensemble_importance.csv"
    if not path.exists():
        pytest.skip("global importance not computed")
    table = pd.read_csv(path)
    assert table["mae_increase"].iloc[0] > 0
    assert table["used_by_members"].between(1, 4).all()
