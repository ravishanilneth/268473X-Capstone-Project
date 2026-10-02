"""Guards on the ENSO source and its season windows.

The most valuable test here is :func:`test_no_x_window_crosses_its_cutoff`. It
iterates ``ENSO_WINDOWS`` rather than naming features, so it covers windows
that do not exist yet, and it closes a real gap: ``tests/test_no_leakage.py``
checks the ``_cutoff``/``_season`` suffix convention used by
``features.feature_columns`` and does not cover the ``x_``/``xs_`` block at all.

The parsing tests exist because the source file is a fixed-layout text file
that is rewritten in place every month, with a ``-99.99`` sentinel and four
trailer lines after the data. Every one of those is a way to silently acquire
bad numbers, so each has a test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, resolve, season_window
from src.data.enso import (
    ELNINO_THRESHOLD,
    ENSO_WINDOWS,
    LANINA_THRESHOLD,
    STRONG_THRESHOLD,
    EnsoError,
    _window_mean,
    classify,
    parse_nina34,
)

ROWS = [
    " 1948    -0.43   -0.11    0.12   -0.00    0.43   -0.06    0.00   -0.22   -0.47   -0.95   -1.01    0.12",
    " 1949    -0.38    0.07   -0.85   -0.22    0.03   -1.14   -0.48   -0.50   -0.97   -0.81   -1.64   -1.35",
    " 1950    -0.40   -0.02    0.22    0.74    1.09    1.58    1.73    1.89   -99.99   -99.99   -99.99   -99.99",
]
TRAILER = ["  -99.99", "  NINA34", " 5N-5S 170W-120W", " ERSST V6",
           " https://psl.noaa.gov/data/climateindices/"]


# parse_nina34 rejects a document with fewer than several hundred observed
# months, which protects the real download. Rather than disabling that guard,
# every fixture is padded with filler years so it satisfies it honestly; the
# three interesting years stay at the front where the assertions look.
PAD_FROM, PAD_TO = 1951, 2010


def _document(rows=None, header=None, trailer=True, pad=True) -> str:
    body = list(rows if rows is not None else ROWS)
    last = 1950
    if pad:
        body += [f" {year}" + "     0.10" * 12 for year in range(PAD_FROM, PAD_TO + 1)]
        last = PAD_TO
    lines = [header if header is not None else f"  1948        {last}"] + body
    if trailer:
        lines += TRAILER
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

def test_trailer_lines_are_discarded_by_construction():
    """The header's year range decides how many rows exist, so trailers cannot
    become data - including the bare ``-99.99`` line that follows it."""
    frame = parse_nina34(_document())
    assert len(frame) == (PAD_TO - 1948 + 1) * 12
    assert frame["year"].max() == PAD_TO
    assert {1948, 1949, 1950}.issubset(set(frame["year"]))


def test_sentinel_becomes_nan_not_a_temperature():
    frame = parse_nina34(_document())
    missing = frame[(frame["year"] == 1950) & (frame["month"] >= 9)]
    assert missing["nino34_anom"].isna().all()
    assert (frame["nino34_anom"].dropna().abs() < 6).all()


def test_observed_values_survive_parsing():
    frame = parse_nina34(_document())
    august_1950 = frame[(frame["year"] == 1950) & (frame["month"] == 8)]
    assert float(august_1950["nino34_anom"].iloc[0]) == pytest.approx(1.89)


def test_a_short_row_raises_rather_than_shifting_the_series():
    broken = list(ROWS)
    broken[1] = " 1949    -0.38    0.07"
    with pytest.raises(EnsoError, match="expected 13 fields"):
        parse_nina34(_document(broken))


def test_a_year_out_of_sequence_raises():
    """A gap would misalign every subsequent month by one year."""
    broken = list(ROWS)
    broken[1] = broken[1].replace(" 1949", " 1951", 1)
    with pytest.raises(EnsoError, match="not consecutive"):
        parse_nina34(_document(broken))


def test_an_implausible_value_raises():
    broken = list(ROWS)
    broken[0] = broken[0].replace("-0.43", "42.00", 1)
    with pytest.raises(EnsoError, match="exceeds anything ever observed"):
        parse_nina34(_document(broken))


def test_a_missing_header_raises():
    with pytest.raises(EnsoError):
        parse_nina34(_document(header="NINA34 monthly anomaly"))


# --------------------------------------------------------------------------- #
# Windows - the part that protects against leakage
# --------------------------------------------------------------------------- #

def test_no_x_window_crosses_its_cutoff():
    """Every forecast-legal ENSO window must end on or before the cut-off.

    Generic over ``ENSO_WINDOWS`` so it covers windows added later. This is
    also why the windows are declared as data rather than built in code.
    """
    year = 2015
    for season, windows in ENSO_WINDOWS.items():
        _, cutoff = season_window(season, year, to_cutoff=True)
        for name, months in windows.items():
            if not name.startswith("x_"):
                continue
            for offset, month in months:
                # The window averages a whole month, so the last day of it is
                # what must sit inside the cut-off.
                last_day = (pd.Timestamp(year + offset, month, 1)
                            + pd.offsets.MonthEnd(0)).date()
                assert last_day <= cutoff, (
                    f"{season}/{name} reaches {last_day}, past the "
                    f"{cutoff} cut-off")


def test_xs_windows_stay_inside_the_season():
    """The oracle windows may pass the cut-off but not leave the season."""
    year = 2015
    for season, windows in ENSO_WINDOWS.items():
        start, end = season_window(season, year)
        for name, months in windows.items():
            if not name.startswith("xs_"):
                continue
            for offset, month in months:
                first_day = pd.Timestamp(year + offset, month, 1).date()
                assert start <= first_day <= end, f"{season}/{name} {first_day}"


def test_at_least_one_xs_window_does_cross_the_cutoff():
    """Otherwise the oracle bound would be measuring nothing extra."""
    year = 2015
    crossings = 0
    for season, windows in ENSO_WINDOWS.items():
        _, cutoff = season_window(season, year, to_cutoff=True)
        for name, months in windows.items():
            if name.startswith("xs_") and any(
                    pd.Timestamp(year + o, m, 1).date() > cutoff for o, m in months):
                crossings += 1
    assert crossings >= 2, "expected an after-cut-off window in both seasons"


@pytest.mark.parametrize("season,expected", [
    ("Maha", [(0, 10), (0, 11), (0, 12)]),
    ("Yala", [(0, 5), (0, 6), (0, 7)]),
])
def test_the_primary_window_is_the_three_months_ending_at_the_cutoff(season, expected):
    """Maha's is Zubair's Oct-Dec window; pinning it by name stops a silent drift."""
    assert ENSO_WINDOWS[season]["x_enso_cut3"] == expected


def test_a_window_missing_any_month_is_nan():
    """A three-month mean from one month must not look as confident as one
    from three - and the live 2026 tail is exactly where this arises."""
    monthly = {(2020, 10): 1.0, (2020, 11): 1.2}       # December absent
    assert np.isnan(_window_mean(monthly, 2020, [(0, 10), (0, 11), (0, 12)]))
    assert _window_mean(monthly, 2020, [(0, 10), (0, 11)]) == pytest.approx(1.1)


def test_every_season_declares_the_same_window_names():
    """A name present for one season and not the other would make any
    per-season comparison quietly incomparable."""
    names = [set(windows) for windows in ENSO_WINDOWS.values()]
    assert all(group == names[0] for group in names)


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(("anomaly", "phase"), [
    (-2.0, "La Nina"), (-1.5, "La Nina"), (-0.5, "La Nina"),
    (-0.49, "Neutral"), (0.0, "Neutral"), (0.49, "Neutral"),
    (0.5, "El Nino"), (1.5, "El Nino"), (2.4, "El Nino"),
])
def test_phase_matches_the_conventional_thresholds(anomaly, phase):
    assert classify(anomaly)[0] == phase


def test_strength_separates_at_one_and_a_half():
    assert classify(STRONG_THRESHOLD)[1] == "strong"
    assert classify(STRONG_THRESHOLD - 0.01)[1] == "moderate"
    assert classify(-STRONG_THRESHOLD)[1] == "strong"


def test_an_unknown_anomaly_is_labelled_unknown():
    """The live Maha 2026 row has no cut-off window yet, so this is reachable."""
    assert classify(float("nan")) == ("unknown", "unknown")


# --------------------------------------------------------------------------- #
# Artefacts
# --------------------------------------------------------------------------- #

SEASONAL = resolve("interim") / "enso_seasonal.csv"
requires_seasonal = pytest.mark.skipif(
    not SEASONAL.exists(), reason="run `python -m src.data.enso`")


@requires_seasonal
def test_the_series_is_national_with_no_district_column():
    table = pd.read_csv(SEASONAL)
    assert "district" not in table.columns
    assert not table.duplicated(["year", "season"]).any()


@requires_seasonal
def test_the_seasonal_table_spans_the_modelling_period():
    table = pd.read_csv(SEASONAL)
    assert table["year"].min() <= CFG["period"]["first_year"] - 1
    assert table["year"].max() >= CFG["period"]["last_year"]


@requires_seasonal
def test_no_model_feature_is_a_string():
    """A string column would crash build_preprocessor's median imputer."""
    table = pd.read_csv(SEASONAL)
    for column in table.columns:
        if column.startswith(("x_", "xs_")):
            assert pd.api.types.is_numeric_dtype(table[column]), column


@requires_seasonal
def test_the_state_labels_are_not_model_features():
    """enso_state is for reporting; it must not carry an x_ prefix."""
    table = pd.read_csv(SEASONAL)
    for column in ("enso_state", "enso_strength", "enso_peak_state"):
        assert column in table.columns
        assert not column.startswith(("x_", "xs_"))


@requires_seasonal
def test_indicators_agree_with_the_continuous_value():
    table = pd.read_csv(SEASONAL).dropna(subset=["x_enso_cut3"])
    expected_elnino = (table["x_enso_cut3"] >= ELNINO_THRESHOLD).astype(float)
    expected_lanina = (table["x_enso_cut3"] <= LANINA_THRESHOLD).astype(float)
    pd.testing.assert_series_equal(table["x_enso_elnino"], expected_elnino,
                                   check_names=False)
    pd.testing.assert_series_equal(table["x_enso_lanina"], expected_lanina,
                                   check_names=False)


# --------------------------------------------------------------------------- #
# Reaching the model, and staying out of the control arm
# --------------------------------------------------------------------------- #

FRAME_READY = (resolve("interim") / "weather_features.csv").exists()
requires_frame = pytest.mark.skipif(
    not FRAME_READY, reason="run `python -m src.features.weather`")


@requires_frame
def test_production_feature_set_stays_free_of_enso():
    """The ablation needs a control arm the treatment cannot contaminate.

    feature_sets() sweeps every x_-prefixed column into
    "base + expanded + weather", which is the deployed ensemble's weather
    member. Without an explicit exclusion, merging ENSO upstream would change
    the production model silently and leave the experiment comparing ENSO
    against itself.
    """
    from src.models.search import feature_sets, load_frame

    sets = feature_sets(load_frame())
    for name in ("base", "base + expanded lags", "base + expanded + weather"):
        offenders = [c for c in sets[name] if c.startswith("x_enso")]
        assert not offenders, f"{name} has been contaminated with {offenders}"

    assert any(c.startswith("x_enso") for c in sets["base + expanded + enso"])


@requires_frame
def test_enso_reaches_the_modelling_frame():
    from src.models.search import load_frame

    frame = load_frame()
    assert "x_enso_cut3" in frame.columns
    assert frame["x_enso_cut3"].notna().all()


@requires_frame
def test_enso_reaches_the_forecast_path():
    """The failure this guards is silent: the backtest works, the live forecast
    median-imputes a missing column, and nothing raises.

    Five modules re-read weather_features.csv and re-derive from it, so the
    merge lives in that file rather than at each point of use.
    """
    import datetime as dt

    from src.forecast import build_forecast_rows

    rows = build_forecast_rows(dt.date.today())
    if rows.empty:
        pytest.skip("no pending season today")
    assert "x_enso_cut3" in rows.columns
    assert rows["x_enso_cut3"].notna().all(), "ENSO is missing at forecast time"


@requires_frame
def test_enso_is_constant_across_districts_within_a_season():
    """NINO3.4 is one number for the whole Pacific. Variation across districts
    would mean the join key is wrong."""
    from src.models.search import load_frame

    frame = load_frame()
    spread = frame.groupby(["year", "season"])["x_enso_cut3"].nunique()
    assert (spread <= 1).all()


@requires_frame
def test_season_interactions_are_zero_outside_their_own_season():
    """x_enso_maha must be inert on Yala rows, or the split does nothing."""
    from src.models.search import load_frame

    frame = load_frame()
    if "x_enso_maha" not in frame.columns:
        pytest.skip("interactions not built")
    assert (frame.loc[frame["season"] == "Yala", "x_enso_maha"] == 0).all()
    assert (frame.loc[frame["season"] == "Maha", "x_enso_yala"] == 0).all()
    # And non-trivial where they do apply, otherwise they carry no information.
    assert frame.loc[frame["season"] == "Maha", "x_enso_maha"].abs().sum() > 0
