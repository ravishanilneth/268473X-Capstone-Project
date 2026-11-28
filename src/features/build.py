"""Feature construction and the two prediction scenarios.

A *scenario* fixes the moment in time at which the prediction is imagined to be
made, and therefore what information is legitimately available. Everything
upstream of this module is scenario-agnostic; this is where the choice is made
explicit.

Scenario A - mid-season forecast (primary, and what the app serves)
    Standing at the mid-season cut-off (31 Dec for Maha, 31 Jul for Yala),
    roughly halfway through the season. Uses previous seasons' agriculture, the
    weather that has actually fallen so far, and fixed district characteristics.
    Does *not* use this season's sown or harvested extent, or the second half of
    the season's weather - neither exists yet.

Scenario B - end-of-season estimation (secondary, for comparison)
    Standing after harvest but before DCS publishes official statistics, which
    lag the season by months. Adds this season's extent and full-season weather.
    This is not forecasting the season; it is estimating what the official
    figure will say, earlier than the official figure arrives.

Scenario B will score better. That is the problem being easier, not the model
being better, and the gap between them is a reported result (it quantifies what
forecasting early costs) rather than a reason to prefer B.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, TARGET

# --------------------------------------------------------------------------- #
# Feature groups
# --------------------------------------------------------------------------- #

# Known before the season starts: last season's outcome.
#
# ``prev_sown_area`` is deliberately excluded: it correlates with
# ``prev_harvested_area`` at r = 0.989, which leaves Linear Regression's
# coefficients unstable and therefore useless for answering RQ3 ("which
# features contribute most"). Sown and harvested extent differ only by crop
# failure, so dropping one loses almost no information.
LAGGED_AGRICULTURE = ["prev_yield", "prev_harvested_area", "yield_ma3", "prev_trend"]

# Fixed district characteristics, plus the season label and year trend.
STATIC_CONTEXT = ["district", "season", "year", "climate_zone", "major_irrigation_share"]

WEATHER_BASE = ["rain_total", "rain_days", "temp_avg", "temp_max", "temp_min", "humidity_avg"]
WEATHER_CUTOFF = [f"{name}_cutoff" for name in WEATHER_BASE]
WEATHER_SEASON = [f"{name}_season" for name in WEATHER_BASE]

# This season's own agriculture. Known only after the fact - Scenario B only.
# ``sown_area_ha`` is dropped for the same collinearity reason as above
# (r = 0.990 with harvested extent).
CURRENT_SEASON_AGRICULTURE = ["harvested_area_ha"]

# Never legitimate in a Scenario A feature set. Includes the dropped extent
# columns so that reintroducing either one still trips the leakage guard.
FUTURE_INFORMATION = frozenset(
    CURRENT_SEASON_AGRICULTURE + WEATHER_SEASON + ["sown_area_ha", "production_000mt", TARGET]
)

# The anchor for change-target modelling: models predict the difference from
# this column, and it is added back to recover a kg/ha prediction.
ANCHOR = "prev_yield"

# Seasons of history used to estimate a district's own yield trajectory.
TREND_WINDOW = 5

CATEGORICAL = ["district", "season", "climate_zone"]

SCENARIOS = ("A", "B")
FEATURE_VARIANTS = ("agriculture_only", "agriculture_weather")


def feature_columns(scenario: str, variant: str = "agriculture_weather") -> list[str]:
    """Column names for one scenario and feature variant.

    ``variant`` drives the RQ2 ablation: ``agriculture_only`` withholds every
    weather feature so the two can be compared directly.

    >>> "harvested_area_ha" in feature_columns("A")
    False
    >>> "harvested_area_ha" in feature_columns("B")
    True
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    if variant not in FEATURE_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {FEATURE_VARIANTS}")

    columns = list(LAGGED_AGRICULTURE) + list(STATIC_CONTEXT)
    if scenario == "B":
        columns += list(CURRENT_SEASON_AGRICULTURE)
    if variant == "agriculture_weather":
        columns += list(WEATHER_CUTOFF if scenario == "A" else WEATHER_SEASON)
    return columns


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Previous same-season yield, previous extents, and a 3-season average.

    Lags are taken *within* district and season, so the predecessor of Maha
    2024 is Maha 2023 rather than Yala 2024 - the same season a year earlier is
    the meaningful comparison for a crop calendar.

    ``shift(1)`` before ``rolling`` is what keeps the moving average free of the
    current observation; without it ``yield_ma3`` would contain its own target.
    """
    panel = panel.sort_values(["district", "season", "year"]).copy()
    grouped = panel.groupby(["district", "season"], observed=True)

    panel["prev_yield"] = grouped[TARGET].shift(1)
    panel["prev_harvested_area"] = grouped["harvested_area_ha"].shift(1)
    panel["prev_sown_area"] = grouped["sown_area_ha"].shift(1)
    panel["yield_ma3"] = grouped[TARGET].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    panel["prev_trend"] = grouped[TARGET].transform(_trailing_slope)
    return panel


def _trailing_slope(series: pd.Series, window: int = TREND_WINDOW) -> pd.Series:
    """Slope, in kg/ha per season, through the previous ``window`` same-season yields.

    Fixes a systematic spatial bias. The pooled model carries one global ``year``
    coefficient, but district trends differ roughly sevenfold - Kegalle improves
    at ~6 kg/ha/yr while Vavuniya improves at ~42. A single average trend
    therefore under-predicts fast-improving districts and over-predicts slow
    ones, and the correlation between a district's trend and its prediction bias
    measured **0.870**.

    Giving each row its own district's recent trajectory lets one coefficient
    serve every district, which is far more economical than 25 district-by-year
    interaction terms and extends to districts unseen in training.

    ``shift(1)`` runs before the rolling window, so the slope is computed
    entirely from seasons strictly before the one being predicted.
    """
    def slope(values: np.ndarray) -> float:
        index = np.arange(len(values), dtype=float)
        return float(np.polyfit(index, values, 1)[0])

    return series.shift(1).rolling(window, min_periods=3).apply(slope, raw=True)


def change_target(frame: pd.DataFrame) -> pd.Series:
    """The modelling target for change-target mode: this season minus last.

    National yield rose by roughly a third over the study period, so the level of
    yield is strongly non-stationary. With training ending in 2012 and testing on
    2017-2020, the test period averages 24.7% above the training period, and
    every test year lies beyond the training range of the raw ``year`` feature.

    Two things follow. Tree models cannot extrapolate a trend - their leaf
    values are averages of training targets - so they would systematically
    under-predict a rising series. And the persistence baseline is immune to
    the problem, because ``prev_yield`` moves with the level automatically.
    Comparing the two on the level target would therefore measure the trend,
    not the models.

    Modelling the *change* removes the shift: the difference from last season
    is close to stationary, so training and test periods are on the same scale
    and every model competes on the same question - what makes this season
    differ from the last one.
    """
    return frame[TARGET] - frame[ANCHOR]


def build_modelling_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Panel -> the modelling table: lagged features added, unusable rows removed.

    Rows are kept only where the target and ``prev_yield`` both exist. Without
    a previous yield there is no persistence baseline to compare against, so
    such rows could not participate in the central comparison in any case.
    """
    frame = add_lag_features(panel)
    frame = frame[frame[TARGET].notna() & frame["prev_yield"].notna()]
    # Rows the source cannot have measured are excluded from modelling entirely,
    # not merely from training: scoring a forecast against a carried-forward
    # estimate is scoring it against a number that was never observed. See
    # src/preprocessing.flag_invalid_rows for what qualifies and why.
    if "invalid_row" in frame.columns:
        frame = frame[~frame["invalid_row"].astype(bool)]
    return frame.sort_values(["year", "district", "season"]).reset_index(drop=True)


def split_by_year(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Time-based split into train / validation / test / stress_test.

    Strictly chronological, never random: a random split would place 2019
    observations in training while testing on 2015, letting the model learn
    from the future. The stress-test block is the 2021+ agrochemical-ban years,
    reported separately and never used for model selection (D-09).
    """
    splits = {}
    for name, bounds in CFG["split"].items():
        mask = frame["year"].between(bounds["start"], bounds["end"])
        splits[name] = frame[mask].reset_index(drop=True)
    return splits


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in splits.items():
        bounds = CFG["split"][name]
        rows.append(
            {
                "split": name,
                "years": f"{bounds['start']}-{bounds['end']}",
                "rows": len(frame),
                "districts": frame["district"].nunique() if len(frame) else 0,
                "mean_yield": round(frame[TARGET].mean(), 1) if len(frame) else None,
            }
        )
    return pd.DataFrame(rows)
