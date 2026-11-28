"""Guards on the multi-season horizon and on invalid-row exclusion.

Two claims are asserted here because both are quoted in the report and both
would be silently wrong if the code drifted:

* every season the app offers carries a *measured* accuracy, never an assumed
  one, and the chain stops where measurement stops (D-22);
* rows the source cannot have measured leave the modelling frame entirely,
  not merely the training half (D-21).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.forecast import HORIZON_ERROR, MAX_HORIZON, horizon
from src.data.preprocessing import flag_invalid_rows


def test_every_published_step_has_a_measured_error():
    """No forecast may be shown without its own backtested accuracy."""
    from src.forecast import PUBLISH_HORIZON

    assert set(range(1, PUBLISH_HORIZON + 1)) <= set(HORIZON_ERROR)


def test_the_published_horizon_is_shorter_than_the_measured_one():
    """The two limits answer different questions and must not be conflated.

    Skill against repeating the previous season persists for every measured
    step. What runs out sooner is the ability to say how uncertain a particular
    forecast is, so the product stops earlier than the study does (D-28). If
    these ever become equal, either the coverage table has been regenerated
    with a different tolerance or the cap has been hardcoded.
    """
    from src.forecast import MEASURED_HORIZON, PUBLISH_HORIZON

    assert PUBLISH_HORIZON < MEASURED_HORIZON
    assert MAX_HORIZON == PUBLISH_HORIZON, "MAX_HORIZON must mean the published cap"


def test_the_published_horizon_is_derived_from_interval_coverage():
    """Recompute the cap from the artefact and assert the constant matches.

    Guards against the cap being typed in later, which is the failure this
    project criticises elsewhere: a number that cannot be reproduced.
    """
    import pandas as pd

    from src.config import resolve
    from src.forecast import PUBLISH_HORIZON
    from src.evaluation.uncertainty import COVERAGE_TOLERANCE, publish_horizon

    path = resolve("tables") / "interval_coverage.csv"
    if not path.exists():
        pytest.skip("run `python -m src.evaluation.uncertainty`")
    recomputed = publish_horizon(pd.read_csv(path), tolerance=COVERAGE_TOLERANCE)
    assert recomputed == PUBLISH_HORIZON


def test_the_study_still_measures_beyond_what_is_published():
    """The inconvenient part of the finding must not be quietly dropped.

    Capping the product at four years is only defensible while the eight-year
    measurement still exists to justify it.
    """
    from src.forecast import PUBLISH_HORIZON

    assert max(HORIZON_ERROR) > PUBLISH_HORIZON


def test_error_grows_monotonically_within_each_season():
    """Chaining cannot make a forecast more accurate - but check it per season.

    Steps alternate season: step 1 is Yala, step 2 is Maha, step 3 is Yala
    again. Maha is intrinsically harder than Yala, so the raw step sequence
    zigzags and a global monotonicity assertion is simply wrong - an earlier
    version of this test asserted it and would now fail for the right reason.
    Within a single season the curve must still rise with every step.
    """
    for offset in (1, 2):                    # 1 = Yala steps, 2 = Maha steps
        steps = list(range(offset, MAX_HORIZON + 1, 2))
        maes = [HORIZON_ERROR[step][0] for step in steps]
        accuracies = [HORIZON_ERROR[step][1] for step in steps]

        # MAE is the headline metric and must rise strictly.
        assert maes == sorted(maes), (offset, maes)

        # Accuracy is 100 minus MAPE, which weights each error by the yield it
        # was made on, so it need not track MAE exactly - at the 16-step cap
        # the last Maha step is 6.6 kg/ha worse on MAE yet 0.09 points better
        # on accuracy, because the districts it reaches differ slightly in
        # level. Require a clear overall decline, and allow only trivial
        # step-to-step reversals.
        assert accuracies[0] > accuracies[-1] + 1.0, (offset, accuracies)
        reversals = [b - a for a, b in zip(accuracies, accuracies[1:]) if b > a]
        assert all(r < 0.25 for r in reversals), (offset, reversals)


def test_the_two_seasons_do_not_interleave_by_accident():
    """Every odd step is one season and every even step the other.

    This is what makes the per-season reading above valid. If the calendar
    ordering in ``horizon`` ever changed, the test above would silently start
    comparing unlike things.
    """
    panel = pd.DataFrame({
        "district": ["Kurunegala"] * 4,
        "season": ["Yala", "Maha", "Yala", "Maha"],
        "year": [2024, 2024, 2025, 2025],
        "yield_kg_ha": [4500.0, 4400.0, 4600.0, 4450.0],
    })
    plan = horizon(panel, dt.date(2026, 9, 15))
    seasons = [entry["season"] for entry in plan]
    assert len(set(seasons[0::2])) == 1, seasons
    assert len(set(seasons[1::2])) == 1, seasons
    assert seasons[0] != seasons[1], seasons


def test_horizon_is_capped_at_the_measured_limit():
    """Guards the exact failure this project criticises elsewhere: quoting a
    number beyond the range that was actually tested."""
    panel = pd.DataFrame({
        "district": ["Kurunegala"] * 4,
        "season": ["Yala", "Maha", "Yala", "Maha"],
        "year": [2024, 2024, 2025, 2025],
        "yield_kg_ha": [4500.0, 4400.0, 4600.0, 4450.0],
    })
    plan = horizon(panel, dt.date(2026, 9, 15))
    assert 0 < len(plan) <= MAX_HORIZON


def test_horizon_alternates_seasons_in_calendar_order():
    """Yala Y is followed by Maha Y, which is followed by Yala Y+1."""
    panel = pd.DataFrame({
        "district": ["Kurunegala"] * 4,
        "season": ["Yala", "Maha", "Yala", "Maha"],
        "year": [2024, 2024, 2025, 2025],
        "yield_kg_ha": [4500.0, 4400.0, 4600.0, 4450.0],
    })
    plan = horizon(panel, dt.date(2026, 9, 15))
    starts = [entry["start"] for entry in plan]
    assert starts == sorted(starts), starts


def test_impossible_extent_is_flagged():
    """Harvested cannot exceed sown: a field cannot be harvested twice over."""
    panel = pd.DataFrame({
        "district": ["Puttalam", "Puttalam"],
        "season": ["Maha", "Maha"],
        "year": [1983, 1984],
        "yield_kg_ha": [2000.0, 2500.0],
        "harvested_area_ha": [19763.0, 9000.0],
        "sown_area_ha": [10559.0, 10000.0],
    })
    flagged = flag_invalid_rows(panel, verbose=False)
    assert flagged["invalid_extent"].tolist() == [True, False]


def test_carried_forward_duplicate_is_flagged():
    """An estimate repeated to the kilogram is not an independent observation."""
    panel = pd.DataFrame({
        "district": ["Mullaitivu"] * 3,
        "season": ["Maha"] * 3,
        "year": [2000, 2001, 2002],
        "yield_kg_ha": [3000.0, 3000.0, 3200.0],
        "harvested_area_ha": [5000.0, 5000.0, 5200.0],
        "sown_area_ha": [5100.0, 5100.0, 5300.0],
    })
    flagged = flag_invalid_rows(panel, verbose=False)
    assert flagged["carried_forward"].tolist() == [False, True, False]


def test_negligible_extent_is_flagged():
    """A district average over 11 ha is not the same quantity as one over 60,000."""
    panel = pd.DataFrame({
        "district": ["Colombo", "Colombo"],
        "season": ["Yala", "Yala"],
        "year": [2010, 2011],
        "yield_kg_ha": [2800.0, 2900.0],
        "harvested_area_ha": [11.0, 4000.0],
        "sown_area_ha": [12.0, 4100.0],
    })
    flagged = flag_invalid_rows(panel, verbose=False)
    assert flagged["negligible_extent"].tolist() == [True, False]


def test_flagging_survives_absent_columns():
    """A check that cannot run flags nothing; it must not raise."""
    panel = pd.DataFrame({
        "district": ["Galle"], "season": ["Yala"], "year": [2010],
        "yield_kg_ha": [3000.0],
    })
    flagged = flag_invalid_rows(panel, verbose=False)
    assert not flagged["invalid_row"].any()


def test_invalid_rows_leave_the_modelling_frame():
    """D-21: excluded from evaluation as well as training, because scoring a
    forecast against a carried-forward figure scores it against nothing."""
    from src.features.build import build_modelling_frame

    years = list(range(2000, 2008))
    panel = pd.DataFrame({
        "district": ["Kurunegala"] * len(years),
        "season": ["Maha"] * len(years),
        "year": years,
        "yield_kg_ha": [3000.0, 3100.0, 3200.0, 3300.0, 3400.0, 3500.0, 3600.0, 3700.0],
        "harvested_area_ha": [5000.0] * len(years),
        "sown_area_ha": [5100.0] * len(years),
    })
    panel = flag_invalid_rows(panel, verbose=False)
    panel.loc[panel["year"] == 2005, "invalid_row"] = True

    frame = build_modelling_frame(panel)
    assert 2005 not in frame["year"].tolist()
    assert 2006 in frame["year"].tolist()
