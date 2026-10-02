"""Guards on the alternative-model comparison.

The comparison is only worth reporting if it is fair, so the assertions here
are about fairness rather than about any model winning:

* fitted ensemble weights must be estimated only from origins strictly before
  the origin they are applied to - this is the exact failure identified in the
  benchmark paper (D-12), and it would be invisible in the metrics if it crept
  back in;
* models that skip rows (ARIMA needs eight prior seasons) must be compared
  against the ensemble on the rows they share, not on different test sets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiments.alt_models import STACK_WINDOW, _align, _blend, extra_zoo, nested_weight_test


def _members(n_origins: int = 14) -> dict:
    """Two synthetic members over a tidy origin grid."""
    rng = np.random.default_rng(0)
    keys = [(origin, f"D{d}", "Maha")
            for origin in range(2000, 2000 + n_origins) for d in range(6)]
    frame = pd.DataFrame(keys, columns=["origin", "district", "season"])
    frame["actual"] = rng.normal(4000, 400, len(frame))
    good = frame.assign(predicted=frame["actual"] + rng.normal(0, 100, len(frame)))
    poor = frame.assign(predicted=frame["actual"] + rng.normal(0, 400, len(frame)))
    return {"good": good, "poor": poor}


def test_fitted_weights_never_see_the_origin_they_score():
    """The whole point of the nested design: weights come from the past only."""
    members = _members()
    comparison = nested_weight_test(members)
    weights = comparison.attrs["weights"]

    first_origin = int(members["good"]["origin"].min())
    # The first STACK_WINDOW origins cannot be scored, because there is no
    # earlier window to fit weights on. If they appear, the fit used the future.
    assert weights["origin"].min() >= first_origin + STACK_WINDOW


def test_nested_weighting_scores_equal_and_fitted_on_identical_rows():
    """Otherwise the comparison measures sample size, not weighting."""
    comparison = nested_weight_test(_members())
    assert comparison["n"].nunique() == 1


def test_a_clearly_better_member_earns_more_weight():
    """Sanity check that the NNLS fit is doing something, not returning noise."""
    comparison = nested_weight_test(_members())
    weights = comparison.attrs["weights"]
    assert weights["good"].mean() > weights["poor"].mean()


def test_blend_restricts_to_shared_district_seasons():
    """A member missing rows must shrink the comparison, not corrupt it."""
    members = _members()
    partial = members["poor"].iloc[5:].reset_index(drop=True)
    blended = _blend({"good": members["good"], "partial": partial}, ["good", "partial"])

    assert len(blended) == len(partial)
    assert blended["predicted"].notna().all()


def test_combinations_with_different_coverage_are_scored_on_shared_rows():
    """The bug this guards against changed the ranking, not just the decimals.

    ARIMA needs eight prior seasons, so it covers nine fewer district-seasons
    than the pooled members. Scoring an ARIMA-containing combination on its own
    1,227 rows and the four-member ensemble on 1,236 made the former look 0.43
    kg/ha better; on identical rows it is 0.62 kg/ha worse. The comparison was
    measuring which rows were dropped, not which models were used.
    """
    members = _members()
    short = members["poor"].iloc[6:].reset_index(drop=True)
    pool = {"good": members["good"], "poor": members["poor"], "short": short}

    full = _blend(pool, ["good", "poor"])
    with_short = _blend(pool, ["good", "poor", "short"])
    assert len(full) > len(with_short)

    keys = ["origin", "district", "season"]
    aligned = full.merge(with_short[keys], on=keys)
    assert len(aligned) == len(with_short)


def test_blend_is_a_plain_average():
    members = _members()
    blended = _blend(members, ["good", "poor"])
    keys = ["origin", "district", "season"]
    expected = (members["good"].sort_values(keys).reset_index(drop=True)["predicted"]
                + members["poor"].sort_values(keys).reset_index(drop=True)["predicted"]) / 2
    np.testing.assert_allclose(blended["predicted"].to_numpy(), expected.to_numpy())


def test_align_returns_matching_keys_in_matching_order():
    """Paired significance testing is meaningless if the rows are not paired."""
    members = _members()
    left, right = _align(members["good"].iloc[3:], members["poor"].iloc[:-4])
    keys = ["origin", "district", "season"]
    assert len(left) == len(right)
    pd.testing.assert_frame_equal(left[keys], right[keys])


def test_extra_zoo_does_not_duplicate_the_existing_zoo():
    """This module exists to test what src/search.py does not already cover."""
    from src.models.search import model_zoo

    assert not set(extra_zoo()) & set(model_zoo())


def test_median_regression_optimises_absolute_error():
    """The stated reason for including quantile regression must actually hold.

    On a series with one extreme outlier, the median fit should sit closer to
    the bulk of the data than a least-squares fit, which the outlier drags.
    """
    from sklearn.linear_model import LinearRegression

    x = np.arange(40, dtype=float).reshape(-1, 1)
    y = 2.0 * x.ravel() + 5.0
    y[20] += 500.0                                   # one contaminated season

    median_fit = extra_zoo()["quantile_median"].fit(x, y)
    least_squares = LinearRegression().fit(x, y)

    clean = np.delete(np.arange(40), 20)
    truth = 2.0 * x.ravel() + 5.0
    median_error = np.abs(median_fit.predict(x)[clean] - truth[clean]).mean()
    squares_error = np.abs(least_squares.predict(x)[clean] - truth[clean]).mean()
    assert median_error < squares_error
