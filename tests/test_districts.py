"""Guards on district-name normalisation and the season calendar."""

from __future__ import annotations

import datetime as dt

import pytest

from src.config import SEASONS, season_window
from src.data.districts import (
    CANONICAL_DISTRICTS,
    CONFLICT_AFFECTED,
    DISTRICT_NAMES,
    UnknownDistrictError,
    standardize_district_name,
)


def test_there_are_twenty_five_districts():
    assert len(CANONICAL_DISTRICTS) == 25
    assert len(set(DISTRICT_NAMES)) == 25


def test_centroids_lie_within_sri_lanka():
    for district in CANONICAL_DISTRICTS:
        assert 5.8 <= district.latitude <= 10.0, district.name
        assert 79.5 <= district.longitude <= 82.0, district.name


def test_conflict_affected_districts_are_real_districts():
    assert CONFLICT_AFFECTED <= set(DISTRICT_NAMES)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Kurunegala", "Kurunegala"),
        ("  KURUNEGALA District ", "Kurunegala"),
        ("kurunegala district", "Kurunegala"),
        ("nuwara-eliya", "Nuwara Eliya"),
        ("NuwaraEliya", "Nuwara Eliya"),
        ("Moneragala", "Monaragala"),          # DCS uses both spellings
        ("Mulaitivu", "Mullaitivu"),
        ("Amparai (a)", "Ampara"),             # footnote marker
        ("Killinochchi", "Kilinochchi"),
        ("Rathnapura", "Ratnapura"),
    ],
)
def test_standardize_district_name(raw, expected):
    assert standardize_district_name(raw) == expected


def test_every_canonical_name_is_its_own_fixed_point():
    for name in DISTRICT_NAMES:
        assert standardize_district_name(name) == name


@pytest.mark.parametrize("raw", ["", "   ", "Total", "Sri Lanka", "Westminster", None])
def test_unknown_names_raise_rather_than_pass_through(raw):
    """A mis-mapped district corrupts the panel silently, so this must be fatal."""
    with pytest.raises(UnknownDistrictError):
        standardize_district_name(raw)


def test_maha_spans_the_year_boundary():
    start, end = season_window("Maha", 2024)
    assert start == dt.date(2024, 10, 1)
    assert end == dt.date(2025, 3, 31)


def test_yala_stays_within_one_year():
    start, end = season_window("Yala", 2024)
    assert (start, end) == (dt.date(2024, 4, 1), dt.date(2024, 9, 30))


@pytest.mark.parametrize("season", SEASONS)
def test_cutoff_window_is_a_prefix_of_the_full_window(season):
    """Scenario A's observable weather must be a strict prefix of the season."""
    full_start, full_end = season_window(season, 2024)
    cut_start, cut_end = season_window(season, 2024, to_cutoff=True)
    assert cut_start == full_start
    assert cut_end < full_end
