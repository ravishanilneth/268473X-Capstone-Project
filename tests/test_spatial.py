"""Guards on the district-to-grid-cell mapping.

The collision test is the important one: it is the regression guard for the
defect described in ``docs/DECISIONS.md`` D-03, where six groups of districts
shared a single MERRA-2 cell and received identical weather.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import resolve
from src.data.districts import DISTRICT_NAMES
from src.data.spatial import (
    GRID_LAT_STEP,
    GRID_LON_STEP,
    all_required_cells,
    district_cell_weights,
    load_district_shapes,
    snap_to_grid,
)

WEATHER_COLUMNS = ["PRECTOTCORR", "T2M", "T2M_MAX", "T2M_MIN", "RH2M"]


def test_boundary_file_covers_all_districts():
    shapes = load_district_shapes()
    assert set(shapes) == set(DISTRICT_NAMES)


def test_weights_sum_to_one_per_district():
    for district, mapping in district_cell_weights().items():
        assert mapping, f"{district} has no grid cells"
        assert sum(mapping.values()) == pytest.approx(1.0), district


def test_cells_lie_on_the_merra2_grid():
    for latitude, longitude in all_required_cells():
        assert latitude % GRID_LAT_STEP == pytest.approx(0.0, abs=1e-6)
        assert longitude % GRID_LON_STEP == pytest.approx(0.0, abs=1e-6)


def test_snap_reproduces_a_known_centroid_collision():
    """Colombo and Gampaha centroids really do share one cell.

    Documents the cause of the original defect rather than only its fix.
    """
    assert snap_to_grid(6.87, 79.95) == snap_to_grid(7.15, 80.00) == (7.0, 80.0)


def test_every_district_has_a_distinct_cell_composition():
    """No two districts may share an identical set of weighted cells."""
    weights = district_cell_weights()
    seen: dict[tuple, str] = {}
    for district, mapping in weights.items():
        signature = tuple(sorted((cell, round(share, 9)) for cell, share in mapping.items()))
        assert signature not in seen, f"{district} has the same cells as {seen[signature]}"
        seen[signature] = district


@pytest.mark.skipif(
    not (resolve("interim") / "weather_daily.csv").exists(),
    reason="district weather not built yet - run `python -m src.data_collection power`",
)
def test_district_weather_series_are_all_distinct():
    """The end-to-end guard: 25 districts, 25 different weather series."""
    frame = pd.read_csv(resolve("interim") / "weather_daily.csv", parse_dates=["date"])

    assert frame["district"].nunique() == len(DISTRICT_NAMES)
    assert frame[WEATHER_COLUMNS].isna().sum().sum() == 0, "district weather contains nulls"

    signatures = {
        district: pd.util.hash_pandas_object(group[WEATHER_COLUMNS].round(6), index=False).sum()
        for district, group in frame.groupby("district")
    }
    assert len(set(signatures.values())) == len(DISTRICT_NAMES), (
        "some districts share an identical weather series - the grid-cell "
        "collision described in DECISIONS.md D-03 has regressed"
    )
