"""Guards on the reported metrics.

Every figure in the report comes from ``full_metrics``, so a silent change to
any definition would change the report without anyone noticing. These pin the
definitions against hand-computable cases.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import full_metrics, nrmse_band


def test_perfect_prediction():
    actual = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    result = full_metrics(actual, actual.copy())
    assert result["mae_kg_ha"] == 0.0
    assert result["rmse_kg_ha"] == 0.0
    assert result["r2"] == 1.0
    assert result["nrmse_band"] == "excellent"


def test_hand_computed_case():
    """Errors of +100, -100, +200, -200 on a 1,000-4,000 target."""
    actual = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    predicted = np.array([900.0, 2100.0, 2800.0, 4200.0])

    result = full_metrics(actual, predicted)
    assert result["mae_kg_ha"] == pytest.approx(150.0)
    # full_metrics rounds to 2 dp, so compare with an absolute tolerance.
    assert result["rmse_kg_ha"] == pytest.approx(
        np.sqrt((100**2 + 100**2 + 200**2 + 200**2) / 4), abs=0.01)
    # bias = mean(actual - predicted) = (100 - 100 + 200 - 200) / 4 = 0
    assert result["bias_kg_ha"] == pytest.approx(0.0)
    # observed mean 2500 -> nMAE = 150/2500 = 6%
    assert result["nmae_pct"] == pytest.approx(6.0)
    # range 3000 -> scaled MAE = 150/3000 = 0.05
    assert result["mae_minmax"] == pytest.approx(0.05)


def test_mae_and_rmse_carry_target_units():
    """Scaling the target scales the errors identically - it is not a new metric."""
    actual = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    predicted = np.array([900.0, 2100.0, 2800.0, 4200.0])
    span = actual.max() - actual.min()

    absolute = full_metrics(actual, predicted)
    scaled = full_metrics((actual - actual.min()) / span, (predicted - actual.min()) / span)

    assert scaled["mae_kg_ha"] == pytest.approx(absolute["mae_kg_ha"] / span, abs=1e-4)
    # ...while the dimensionless metrics are unchanged by the rescaling.
    assert scaled["r2"] == pytest.approx(absolute["r2"], abs=1e-3)


def test_skill_score_uses_the_same_rows():
    actual = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    predicted = np.array([1100.0, 2100.0, 3100.0, 4100.0])   # MAE 100
    baseline = np.array([1200.0, 2200.0, 3200.0, 4200.0])    # MAE 200

    result = full_metrics(actual, predicted, baseline)
    assert result["baseline_mae_kg_ha"] == pytest.approx(200.0)
    assert result["skill_vs_baseline_pct"] == pytest.approx(50.0)


def test_nan_rows_are_dropped_pairwise():
    actual = np.array([1000.0, np.nan, 3000.0, 4000.0])
    predicted = np.array([1100.0, 2000.0, np.nan, 4100.0])
    result = full_metrics(actual, predicted)
    assert result["n"] == 2
    assert result["mae_kg_ha"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(5.0, "excellent"), (9.99, "excellent"), (10.0, "good"), (11.15, "good"),
     (19.9, "good"), (20.0, "fair"), (29.9, "fair"), (30.0, "poor"), (55.0, "poor")],
)
def test_nrmse_bands(value, expected):
    assert nrmse_band(value) == expected


def test_r2_and_nse_agree():
    """NSE and R2 are the same quantity for point predictions; keep them consistent."""
    rng = np.random.default_rng(0)
    actual = rng.normal(3500, 800, 200)
    predicted = actual + rng.normal(0, 300, 200)
    result = full_metrics(actual, predicted)
    assert result["r2"] == result["nse"]


def test_accuracy_is_the_complement_of_mape():
    actual = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    predicted = np.array([900.0, 2100.0, 2800.0, 4200.0])
    result = full_metrics(actual, predicted)
    assert result["accuracy_pct"] == pytest.approx(100 - result["mape_pct"], abs=0.01)


def test_tolerance_bands_are_monotonic_and_bounded():
    rng = np.random.default_rng(1)
    actual = rng.normal(3500, 800, 500)
    predicted = actual + rng.normal(0, 300, 500)
    r = full_metrics(actual, predicted)
    bands = [r["within_5pct"], r["within_10pct"], r["within_15pct"], r["within_20pct"]]
    assert bands == sorted(bands), "a wider tolerance cannot catch fewer forecasts"
    assert all(0 <= b <= 100 for b in bands)


def test_tolerance_band_hand_counted():
    """Relative errors are 10%, 5%, 6.67%, 5% -> two inside 5%, all four inside 10%."""
    actual = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    predicted = np.array([900.0, 2100.0, 2800.0, 4200.0])
    r = full_metrics(actual, predicted)
    # 2000->2100 and 4000->4200 are both exactly 5%
    assert r["within_5pct"] == pytest.approx(50.0)
    assert r["within_10pct"] == pytest.approx(100.0)


def test_variance_explained_matches_r2():
    rng = np.random.default_rng(2)
    actual = rng.normal(3500, 800, 300)
    predicted = actual + rng.normal(0, 400, 300)
    r = full_metrics(actual, predicted)
    assert r["variance_explained_pct"] == pytest.approx(r["r2"] * 100, abs=0.1)
