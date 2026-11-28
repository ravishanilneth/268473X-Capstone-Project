"""Guards on the weather-value diagnostic.

The claim this module makes is narrow and easy to overstate, so the tests
pin the parts that would be embarrassing to get wrong:

* extremity must be measured *within* a district-season, because an absolute
  threshold re-discovers geography - the raw Yala rainfall correlation of
  -0.461 is almost entirely Dry zone versus Wet zone;
* the correlation helper must remove both the district level and the time
  trend, since removing one and not the other flips the sign;
* the significant tail effects must stay labelled as unknowable at the
  cut-off, because that distinction is the whole difference between "weather
  explains the error" and "weather could have provided advance warning".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import resolve
from src.experiments.weather_value import (
    EXTREME_Z,
    KNOWABLE,
    UNKNOWABLE,
    composite_extremity,
    district_season_z,
    error_by_extremity,
    weather_unusualness,
)

TABLE = resolve("tables") / "weather_error_by_extremity.csv"
requires_table = pytest.mark.skipif(
    not TABLE.exists(),
    reason="diagnostic not built - run `python -m src.experiments.weather_value`")


def _panel() -> pd.DataFrame:
    """Two districts with very different rainfall levels but identical spreads.

    Constructed so that an absolute threshold would call every Wet row extreme
    and no Dry row extreme, while the correct within-district measure finds the
    same one unusual season in each.
    """
    rows = []
    for district, level in (("Dry", 250.0), ("Wet", 1000.0)):
        for index, year in enumerate(range(2000, 2010)):
            rain = level + (200.0 if year == 2005 else 0.0) + index
            rows.append({"district": district, "season": "Yala", "year": year,
                         "x_rain_total": rain, "yield_kg_ha": 4000.0})
    return pd.DataFrame(rows)


def test_extremity_is_measured_within_each_district_season():
    """An absolute cut would flag geography; a within-district one flags weather."""
    panel = _panel()
    panel["z"] = district_season_z(panel, "x_rain_total")

    flagged = panel[panel["z"].abs() > EXTREME_Z]
    assert set(flagged["district"]) == {"Dry", "Wet"}, "both districts must flag"
    assert set(flagged["year"]) == {2005}, "only the genuinely unusual season"


def test_a_district_with_no_variation_yields_no_z_score():
    """A zero standard deviation must give NaN, never a divide-by-zero Inf."""
    flat = pd.DataFrame({"district": ["A"] * 5, "season": ["Maha"] * 5,
                         "year": range(2000, 2005), "x_rain_total": [500.0] * 5})
    assert district_season_z(flat, "x_rain_total").isna().all()


def test_the_max_composite_is_degenerate_with_many_features():
    """Why 'max' was rejected on construction rather than on its result.

    With seven noisy axes, nearly every row is extreme on at least one, so a
    max-based measure cannot separate unusual seasons from ordinary ones.
    """
    rng = np.random.default_rng(0)
    rows = []
    for district in ("A", "B", "C"):
        for year in range(1990, 2020):
            row = {"district": district, "season": "Maha", "year": year}
            for column in KNOWABLE:
                row[column] = float(rng.normal(100, 10))
            rows.append(row)
    frame = pd.DataFrame(rows)

    by_max = weather_unusualness(frame, how="max")
    by_mean = weather_unusualness(frame, how="mean")
    # The max of seven half-normals sits much further out than their mean, so a
    # fixed threshold catches far more rows - which is the degeneracy.
    assert (by_max > EXTREME_Z).mean() > (by_mean > EXTREME_Z).mean()


def test_unusualness_uses_only_knowable_features():
    """A composite containing xs_ columns would be unusable at forecast time."""
    # The two series must differ in SHAPE, not merely direction: a reversed
    # ramp has an identical |z| profile, which would make this test pass for
    # the wrong reason.
    spike = np.full(20, 200.0)
    spike[7] = 2000.0
    frame = pd.DataFrame({
        "district": ["A"] * 20, "season": ["Maha"] * 20, "year": range(2000, 2020),
        "x_rain_total": np.linspace(100, 300, 20),
        "xs_rain_late": spike,
    })
    only_knowable = weather_unusualness(frame)
    forced = weather_unusualness(frame, columns=["xs_rain_late"])

    assert not np.allclose(only_knowable.to_numpy(), forced.to_numpy())
    # And the knowable-only measure must not react to the xs_ spike at all.
    assert only_knowable.idxmax() != 7


def test_detrended_correlation_removes_geography_and_trend():
    """The lesson from the -0.461 -> +0.221 -> -0.006 decomposition.

    Builds a panel where rainfall and yield are related only through the
    district level and a shared time trend. The raw correlation is large; the
    controlled one must be near zero.
    """
    from src.experiments.weather_value import _detrended_correlation

    rows = []
    for district, level, yield_level in (("Wet", 1000.0, 2900.0), ("Dry", 250.0, 4000.0)):
        for year in range(1990, 2020):
            rows.append({"district": district, "season": "Yala", "year": year,
                         "x_rain_total": level, "yield_kg_ha": yield_level + 20 * (year - 1990)})
    frame = pd.DataFrame(rows)

    raw = frame["x_rain_total"].corr(frame["yield_kg_ha"])
    controlled = _detrended_correlation(frame, "x_rain_total")

    assert abs(raw) > 0.5, "the confound must be present to begin with"
    assert not np.isfinite(controlled) or abs(controlled) < 0.1


@requires_table
def test_the_significant_tail_effects_are_the_unknowable_ones():
    """The headline distinction, asserted so a rebuild cannot blur it.

    If a future change makes a knowable feature significant on its own that is
    good news, but it must be noticed rather than absorbed silently - so this
    asserts the *unknowable* block is where the significant effects sit today.
    """
    table = pd.read_csv(TABLE)
    significant = table[table["significant"]]
    assert len(significant), "expected at least one significant tail effect"
    assert (~significant["knowable_at_cutoff"]).all(), (
        "a knowable feature became individually significant - update D-26 and "
        "the app's risk wording rather than deleting this test")


@requires_table
def test_tail_error_is_worse_than_normal_error_for_rainfall():
    """Direction, not significance: every rainfall measure should point one way."""
    table = pd.read_csv(TABLE).set_index("feature")
    for feature in ("xs_rain_late", "xs_rain_total", "x_rain_total"):
        if feature in table.index:
            assert table.loc[feature, "pct_worse"] > 0, feature


@requires_table
def test_every_reported_feature_is_classified_by_knowability():
    table = pd.read_csv(TABLE)
    assert table["knowable_at_cutoff"].isin([True, False]).all()
    for feature in table["feature"]:
        expected = feature in KNOWABLE
        assert bool(table.set_index("feature").loc[feature, "knowable_at_cutoff"]) == expected
        assert feature in KNOWABLE + UNKNOWABLE


def test_composite_reports_every_definition_tried():
    """Three were tried; reporting only the one that passed would be selection."""
    path = resolve("tables") / "weather_composite_extremity.csv"
    if not path.exists():
        pytest.skip("composite not built - run `python -m src.experiments.weather_value`")
    table = pd.read_csv(path)
    assert set(table["definition"]) == {"mean", "max", "count"}
