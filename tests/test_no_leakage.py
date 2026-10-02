"""The leakage guard.

Scenario A claims to forecast from the mid-season cut-off. That claim is only
worth as much as its enforcement, so it is enforced here rather than asserted
in prose: these tests fail if any feature reaching a Scenario A model could not
have existed at the moment the forecast is imagined to be made.

The failure this prevents is the expensive kind - it produces *better* metrics,
not worse, so nothing about the results looks wrong until someone asks the
right question at a viva.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, TARGET, season_window
from src.features.build import (
    CURRENT_SEASON_AGRICULTURE,
    FEATURE_VARIANTS,
    FUTURE_INFORMATION,
    SCENARIOS,
    WEATHER_SEASON,
    add_lag_features,
    build_modelling_frame,
    feature_columns,
    split_by_year,
)


@pytest.mark.parametrize("variant", FEATURE_VARIANTS)
def test_scenario_a_uses_no_future_information(variant):
    """No current-season extent, no full-season weather, no target."""
    leaked = set(feature_columns("A", variant)) & FUTURE_INFORMATION
    assert not leaked, f"Scenario A leaks future information: {sorted(leaked)}"


@pytest.mark.parametrize("variant", FEATURE_VARIANTS)
def test_scenario_a_weather_is_cutoff_only(variant):
    """Every weather feature in Scenario A must end at the cut-off."""
    weather = [c for c in feature_columns("A", variant) if c.endswith(("_cutoff", "_season"))]
    assert all(c.endswith("_cutoff") for c in weather), f"non-cut-off weather in Scenario A: {weather}"


def test_scenario_b_deliberately_includes_current_season_information():
    """B is *supposed* to see the season; a guard that banned it would be wrong."""
    columns = set(feature_columns("B"))
    assert set(CURRENT_SEASON_AGRICULTURE) <= columns
    assert set(WEATHER_SEASON) <= columns


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("variant", FEATURE_VARIANTS)
def test_target_is_never_a_feature(scenario, variant):
    assert TARGET not in feature_columns(scenario, variant)


def test_ablation_variants_differ_only_by_weather():
    """RQ2 needs the two variants to be identical apart from weather."""
    for scenario in SCENARIOS:
        only = set(feature_columns(scenario, "agriculture_only"))
        both = set(feature_columns(scenario, "agriculture_weather"))
        assert only < both
        assert all(c.endswith(("_cutoff", "_season")) for c in both - only)


def test_cutoff_window_precedes_the_end_of_the_season():
    """The forecast point must sit strictly inside the season, for both seasons."""
    for season in CFG["seasons"]:
        start, end = season_window(season, 2020)
        _, cutoff = season_window(season, 2020, to_cutoff=True)
        assert start < cutoff < end


def test_lag_features_never_contain_their_own_target():
    """prev_yield and yield_ma3 must be built only from strictly earlier seasons."""
    frame = pd.DataFrame(
        {
            "district": ["Kurunegala"] * 5,
            "season": ["Maha"] * 5,
            "year": [2016, 2017, 2018, 2019, 2020],
            TARGET: [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
            "harvested_area_ha": [10.0] * 5,
            "sown_area_ha": [10.0] * 5,
        }
    )
    result = add_lag_features(frame).sort_values("year")

    assert np.isnan(result["prev_yield"].iloc[0]), "the first season can have no predecessor"
    assert list(result["prev_yield"].iloc[1:]) == [1000.0, 2000.0, 3000.0, 4000.0]

    # 2019's moving average may use 2016-2018 only; including 2019 would give 3000.
    assert result.loc[result["year"] == 2019, "yield_ma3"].iloc[0] == pytest.approx(2000.0)


def test_lags_are_taken_within_district_and_season():
    """Maha 2024's predecessor is Maha 2023, never Yala 2024 or another district."""
    frame = pd.DataFrame(
        {
            "district": ["Kandy", "Kandy", "Galle", "Galle"],
            "season": ["Maha", "Yala", "Maha", "Yala"],
            "year": [2020, 2020, 2020, 2020],
            TARGET: [1000.0, 2000.0, 3000.0, 4000.0],
            "harvested_area_ha": [10.0] * 4,
            "sown_area_ha": [10.0] * 4,
        }
    )
    result = add_lag_features(frame)
    assert result["prev_yield"].isna().all(), "no cross-season or cross-district leakage"


def test_splits_are_chronological_and_disjoint():
    """Train must end before validation begins, and so on - no random shuffling."""
    bounds = CFG["split"]
    order = ["train", "validation", "test", "stress_test"]
    for earlier, later in zip(order, order[1:]):
        assert bounds[earlier]["end"] < bounds[later]["start"], f"{earlier} overlaps {later}"


def test_split_assignment_respects_year_boundaries():
    frame = pd.DataFrame({"year": list(range(1982, 2026))})
    splits = split_by_year(frame)
    for name, subset in splits.items():
        bounds = CFG["split"][name]
        assert subset["year"].between(bounds["start"], bounds["end"]).all()
    total = sum(len(s) for s in splits.values())
    assert total == len(frame), "every year must land in exactly one split"


def test_stress_test_block_is_the_agrochemical_ban_period():
    """The 2021+ shock years are held out separately, not mixed into the test set."""
    assert CFG["split"]["stress_test"]["start"] == 2021
    assert CFG["split"]["test"]["end"] < 2021


def test_other_season_predecessor_is_never_in_the_future():
    """The adjacent-season lag must precede the target season in calendar order.

    The seasons interleave: Yala Y (Apr-Sep) then Maha Y (Oct Y - Mar Y+1) then
    Yala Y+1. So the predecessor of Maha Y is Yala Y, and the predecessor of
    Yala Y is Maha Y-1.

    An earlier implementation indexed on the shared year label and gave Yala Y
    the yield of Maha Y - a season starting in October, after the Yala it was
    meant to precede. The feature fed three of the four ensemble members, so the
    headline metric was optimistic until it was fixed.
    """
    from src.models.search import expand_features

    frame = pd.DataFrame({
        "district": ["Kurunegala"] * 6,
        "season": ["Yala", "Maha", "Yala", "Maha", "Yala", "Maha"],
        "year": [2020, 2020, 2021, 2021, 2022, 2022],
        TARGET: [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
        "prev_yield": [np.nan, np.nan, 1000.0, 2000.0, 3000.0, 4000.0],
        "prev_trend": [0.0] * 6,
        "yield_ma3": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0],
        "harvested_area_ha": [10.0] * 6,
        "sown_area_ha": [10.0] * 6,
        "prev_harvested_area": [10.0] * 6,
    })
    result = expand_features(frame).set_index(["year", "season"])["other_season_prev"]

    # Maha Y takes Yala Y (same year), Yala Y takes Maha Y-1 (previous year).
    assert result[(2020, "Maha")] == pytest.approx(1000.0)
    assert result[(2021, "Yala")] == pytest.approx(2000.0)
    assert result[(2021, "Maha")] == pytest.approx(3000.0)
    assert result[(2022, "Yala")] == pytest.approx(4000.0)
    assert result[(2022, "Maha")] == pytest.approx(5000.0)
    # The very first season in the record has no predecessor.
    assert np.isnan(result[(2020, "Yala")])


def test_other_season_predecessor_rejects_a_gap():
    """A missing predecessor season must yield NaN, never a much older value."""
    from src.models.search import expand_features

    # Yala 2016 is absent, so Maha 2016 has no adjacent predecessor. Without the
    # adjacency check it would silently inherit Yala 2011, five years stale.
    frame = pd.DataFrame({
        "district": ["Jaffna"] * 3,
        "season": ["Yala", "Maha", "Maha"],
        "year": [2011, 2011, 2016],
        TARGET: [1000.0, 2000.0, 3000.0],
        "prev_yield": [np.nan, np.nan, 2000.0],
        "prev_trend": [0.0] * 3,
        "yield_ma3": [1000.0, 2000.0, 3000.0],
        "harvested_area_ha": [10.0] * 3,
        "sown_area_ha": [10.0] * 3,
        "prev_harvested_area": [10.0] * 3,
    })
    result = expand_features(frame).set_index(["year", "season"])["other_season_prev"]

    assert result[(2011, "Maha")] == pytest.approx(1000.0), "Yala 2011 is adjacent to Maha 2011"
    assert np.isnan(result[(2016, "Maha")]), "Yala 2016 is missing, so there is no predecessor"
