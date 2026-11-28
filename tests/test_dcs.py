"""Guards on DCS parsing and cleaning.

These lock in the four source-data hazards found during acquisition, so a
re-download that changes shape fails loudly instead of quietly producing a
different dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import resolve
from src.data.dcs import NON_DISTRICT_ROWS, _normalise_year, _repair_year_sequence, _to_number
from src.data.districts import DISTRICT_NAMES
from src.data.preprocessing import clean_dcs_panel

PANEL_PATH = resolve("interim") / "integrated_panel.csv"
requires_panel = pytest.mark.skipif(
    not PANEL_PATH.exists(),
    reason="integrated panel not built - run `python -m src.data.preprocessing`",
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("-", np.nan), ("", np.nan), ("1,234", 1234.0), (" 4,180 ", 4180.0), ("3510*", 3510.0), (2038, 2038.0)],
)
def test_to_number(raw, expected):
    result = _to_number(raw)
    assert (np.isnan(result) and np.isnan(expected)) or result == expected


@pytest.mark.parametrize(
    ("label", "season", "expected"),
    [("1978/1979", "Maha", 1978), ("2025/2026", "Maha", 2025), (1979, "Yala", 1979), ("-", "Yala", None)],
)
def test_normalise_year(label, season, expected):
    assert _normalise_year(label, season) == expected


def test_year_repair_fixes_the_dcs_typos():
    """DCS ships a '198' for 1980 and a '2000' for 2020. Both must be repaired."""
    with pytest.warns(UserWarning, match="non-consecutive"):
        assert _repair_year_sequence([1979, 198, 1981, 1982], "test") == [1979, 1980, 1981, 1982]


def test_year_repair_is_silent_when_the_sequence_is_already_clean():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _repair_year_sequence([2001, 2002, 2003], "test") == [2001, 2002, 2003]


def test_non_district_rows_are_not_districts():
    """The exclusion list must never shadow a real district."""
    upper = {name.upper() for name in DISTRICT_NAMES}
    assert not (NON_DISTRICT_ROWS & upper)


def test_zero_yields_become_nan_and_are_flagged():
    panel = pd.DataFrame(
        {
            "district": ["Batticaloa", "Kurunegala"],
            "year": [1990, 2020],
            "season": ["Yala", "Maha"],
            "yield_kg_ha": [0.0, 4180.0],
            "harvested_area_ha": [13956.0, 60000.0],
        }
    )
    cleaned = clean_dcs_panel(panel, verbose=False)

    assert np.isnan(cleaned.loc[0, "yield_kg_ha"]), "zero yield must become NaN"
    assert cleaned.loc[0, "yield_was_zero_coded"]
    assert cleaned.loc[1, "yield_kg_ha"] == 4180.0, "valid yields must be untouched"
    assert not cleaned.loc[1, "yield_was_zero_coded"]
    assert len(cleaned) == 2, "rows are flagged, never dropped"


@requires_panel
def test_integrated_panel_shape_and_content():
    panel = pd.read_csv(PANEL_PATH)

    assert set(panel["district"]) == set(DISTRICT_NAMES)
    assert set(panel["season"]) == {"Maha", "Yala"}
    assert len(panel) == len(panel.drop_duplicates(["district", "year", "season"])), "duplicate keys"

    observed = panel["yield_kg_ha"].dropna()
    assert len(observed) > 2000, f"expected >2000 modellable rows, got {len(observed)}"
    assert (observed > 0).all(), "no zero yields may survive cleaning"
    assert observed.between(500, 9000).all(), "yields outside a plausible kg/ha range"


@requires_panel
def test_both_weather_windows_are_present_and_cutoff_is_a_subset():
    """The cut-off window must be shorter than the full season, never longer."""
    panel = pd.read_csv(PANEL_PATH)

    for name in ("rain_total", "temp_avg", "humidity_avg"):
        assert f"{name}_season" in panel.columns
        assert f"{name}_cutoff" in panel.columns

    assert (panel["n_days_cutoff"] < panel["n_days_season"]).all()
    # Rain accumulates, so a truncated window can never exceed the full one.
    assert (panel["rain_total_cutoff"] <= panel["rain_total_season"] + 1e-6).all()


def test_offline_collection_never_touches_the_network(monkeypatch):
    """`python run_all.py` rebuilds from the committed raw cache only.

    The DCS portal has started serving a Maha production sheet that was
    unavailable when the committed results were produced; an offline run must
    skip it rather than download it, or a clean clone would silently rebuild a
    different dataset from the one every reported number came from.
    """
    from src.data import dcs

    def no_network(*args, **kwargs):
        raise AssertionError("offline collection attempted a network request")

    monkeypatch.setattr(dcs.requests, "get", no_network)

    long_form = dcs.collect_all(offline=True, verbose=False)
    cached = {path.stem for path in resolve("raw_dcs").glob("*.xlsx")}
    collected = {f"{variable}_{season}"
                 for variable, season in long_form[["variable", "season"]].drop_duplicates()
                 .itertuples(index=False)}
    assert collected == cached


def test_offline_download_of_an_uncached_sheet_raises(monkeypatch):
    from src.data import dcs

    monkeypatch.setattr(dcs, "_cache_path", lambda variable, season: resolve("raw_dcs") / "not_cached.xlsx")
    monkeypatch.setattr(dcs.requests, "get", lambda *a, **k: pytest.fail("network used"))
    with pytest.raises(dcs.DCSParseError, match="offline"):
        dcs.download("yield_kg_ha", "Maha", offline=True)
