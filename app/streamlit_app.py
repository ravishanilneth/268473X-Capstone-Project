"""PaddyPredict — district paddy yield forecasting.

Serves the four-member ensemble described in ``src/final_model.py``, in the
Scenario A framing: a forecast issued at the mid-season cut-off, using only
information that exists at that moment.

Two views, because the model is accurate at two quite different granularities
and a planner needs both:

* **National forecast** — district forecasts aggregated by harvested extent.
  District errors are largely idiosyncratic and cancel on aggregation, so
  accuracy rises from 91.5% to 96.2% at this level using the very same
  forecasts.
* **District forecast** — the fine-grained output, with the ensemble's own
  members shown so a reader can see how much they agree. Disagreement between
  members is the most direct uncertainty signal available here.

Only unpublished seasons are offered. A yield the Department of Census and
Statistics has already published is a matter of public record that anyone can
look up, so re-serving it through a forecasting tool adds nothing and buries
the one thing here that does not exist elsewhere. The picker therefore starts
at the first unpublished season and moves forward on its own as seasons are
published.

``forecast_horizon.csv`` reaches eight seasons - four years - beyond the last
published one. Skill against assuming nothing changes persists for sixteen
(D-25), but the horizon is capped where a *calibrated interval* stops covering
what it claims, which is the tighter constraint (D-28). Each row carries the
accuracy measured for its own chain length and an 80% interval calibrated by
conformal prediction on the chained backtest.

The model's record against seasons that *can* be checked has not been dropped;
it moved to the history chart in both tabs, where the grey dashed line is what
this system would have said at the time - each point from an ensemble retrained
on data strictly before that season. A whole line of that is better evidence
than a picker that showed one season at a time, and the accuracy tables in
*About the model* quantify it.

Run with::

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run app/streamlit_app.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import CFG, TARGET, resolve
from src.data.districts import DISTRICT_NAMES

st.set_page_config(page_title="PaddyPredict", page_icon="🌾", layout="wide")

ACCENT = "#1d6b5a"
SEASONS = ["Maha", "Yala"]

# Drivers a user may override to ask a what-if question. Bounds are generous
# but finite, so a slip of the keyboard cannot push the model somewhere it has
# never been without the out-of-range warning firing.
EDITABLE = {
    "prev_yield": ("Previous same-season yield", "kg/ha", 500.0, 8000.0, 25.0),
    "yield_ma3": ("3-season average yield", "kg/ha", 500.0, 8000.0, 25.0),
    "prev_harvested_area": ("Previous harvested extent", "ha", 0.0, 150000.0, 500.0),
    "x_rain_total": ("Rainfall to cut-off", "mm", 0.0, 3000.0, 10.0),
    "x_temp_max": ("Mean daily maximum temperature", "°C", 20.0, 40.0, 0.1),
    "x_humidity_avg": ("Mean relative humidity", "%", 40.0, 100.0, 0.5),
}

# The first season that can be scored out of sample: the 1995 origin is the
# earliest with enough history behind it to train on.
FIRST_SCORED_YEAR = 1995

# Feature names are written for the code; these are written for a reader. Any
# driver without an entry falls back to its raw name rather than being hidden,
# so a new feature cannot silently vanish from the explanation.
DRIVER_LABELS = {
    "prev_yield": "Previous same-season yield",
    "yield_ma3": "3-season average yield",
    "prev_trend": "District's recent trend",
    "prev_change": "Last season's change",
    "prev_dev_ma3": "Deviation from 3-season average",
    "prev_dev_expanding": "Deviation from long-run average",
    "expanding_mean": "District's long-run average",
    "yield_sd5": "Volatility of recent yields",
    "prev_yield2": "Yield two seasons ago",
    "other_season_prev": "The other season's last yield",
    "prev_harvested_area": "Previous harvested extent",
    "prev_harvest_ratio": "Harvested share of sown extent",
    "major_irrigation_share": "Major-irrigation share",
    "climate_zone": "Climate zone",
    "district": "District",
    "season": "Season",
    "year": "Long-run upward trend",
    "x_rain_total": "Rainfall to cut-off",
    "x_rain_late": "Late-season rainfall",
    "x_rain_late_share": "Share of rain falling late",
    "x_heavy_rain_late": "Heavy late rainfall",
    "x_temp_max": "Maximum temperature",
    "x_temp_avg": "Average temperature",
    "x_temp_min": "Minimum temperature",
    "x_humidity_avg": "Average humidity",
    "x_rain_days": "Rain days to cut-off",
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

@st.cache_resource
def load_model():
    bundle = joblib.load(resolve("models") / "final_ensemble.joblib")
    return bundle["model"], bundle["trained_through"]


@st.cache_data
def load_frame() -> pd.DataFrame:
    """The modelling frame - feature rows for seasons with a known outcome."""
    from src.models.search import load_frame as _load

    return _load()


@st.cache_data
def load_panel() -> pd.DataFrame:
    return pd.read_csv(resolve("interim") / "integrated_panel.csv")


@st.cache_data
def load_past() -> pd.DataFrame:
    """Out-of-sample predictions for 1995-2025, one row per district-season."""
    path = resolve("tables") / "past_predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    past = pd.read_csv(path).rename(columns={"origin": "year"})
    past["error"] = past["predicted"] - past["actual"]
    return past


@st.cache_data
def load_horizon() -> pd.DataFrame:
    path = resolve("tables") / "forecast_horizon.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_metrics() -> pd.DataFrame:
    path = resolve("tables") / "metrics_by_aggregation.csv"
    return pd.read_csv(path, index_col=0) if path.exists() else pd.DataFrame()


@st.cache_data
def _background() -> pd.DataFrame:
    """Reference rows a contribution is measured against, sampled once."""
    from src.config import SEED
    from src.explain import BACKGROUND_ROWS

    frame = load_frame()
    return frame.sample(min(BACKGROUND_ROWS, len(frame)), random_state=SEED)


@st.cache_data
def load_national_error() -> dict[int, float]:
    """Per-step national error. Replaces a single hardcoded figure.

    The app used to print "±155 kg/ha" beside every horizon. That is the
    one-season-ahead value; at eight years the measured figure is 376, so the
    claim was wrong by a factor of 2.4 exactly where a reader most needed it.
    """
    path = resolve("tables") / "national_horizon_error.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {int(r.seasons_ahead): float(r.national_mae_kg_ha)
            for r in table.itertuples()}


@st.cache_data
def load_global_importance() -> pd.DataFrame:
    """Out-of-sample permutation importance for the deployed ensemble."""
    path = resolve("tables") / "explain_ensemble_importance.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def pending_feature_rows() -> pd.DataFrame:
    """Feature rows for the season whose cut-off has passed but is unpublished.

    Only these support a what-if: their predictors are recorded facts. A
    chained season further out is anchored on a forecast rather than on an
    observation, so editing its inputs would be a scenario built on a scenario.
    """
    import datetime as dt

    from src.forecast import build_forecast_rows

    try:
        return build_forecast_rows(dt.date.today())
    except Exception:                                            # noqa: BLE001
        return pd.DataFrame()


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

def season_years(season: str) -> list[int]:
    """Only the seasons this app can tell you something new about.

    Deliberately excludes every season whose outcome the Department of Census
    and Statistics has already published. Those yields are a matter of public
    record and anyone can look them up; re-serving them through a forecasting
    tool adds nothing and buries the one thing here that does not exist
    elsewhere.

    The list therefore grows forward on its own: the horizon table always
    starts at the earliest season whose outcome is unpublished, so a user
    opening this in 2028 is offered 2028 onward and never 2026.

    The model's track record against published seasons is not lost - it moved
    to the history chart, where the whole record is visible at once instead of
    one season at a time, and to the accuracy tables in *About the model*.
    """
    horizon = load_horizon()
    if horizon.empty:
        return []
    return sorted(horizon.loc[horizon["season"] == season, "year"]
                  .astype(int).unique(), reverse=True)


def is_future(season: str, year: int) -> bool:
    horizon = load_horizon()
    if horizon.empty:
        return False
    return bool(((horizon["season"] == season) & (horizon["year"] == year)).any())


def extent_weights(panel: pd.DataFrame, districts, season: str) -> np.ndarray:
    """Most recent known harvested extent per district, for area weighting.

    Weighting by extent rather than averaging districts equally is what makes
    the national figure mean anything: Ampara harvests roughly a hundred times
    the paddy area of Colombo, and an unweighted mean would give them the same
    say in the national yield.
    """
    known = panel[panel["harvested_area_ha"].notna()].sort_values("year")
    latest = known.groupby(["district", "season"], observed=True)["harvested_area_ha"].last()
    weights = np.array([latest.get((d, season), np.nan) for d in districts], dtype=float)
    return np.where(np.isnan(weights), np.nanmedian(weights), weights)


# The agrochemical-ban warning that used to live here has been removed rather
# than left unreachable. It fired for 2021-2025, and now that the app offers
# only unpublished seasons the earliest selectable year is 2026 - and the
# horizon only ever moves forward, so no selection can fall inside that period
# again. The ban's effect on accuracy is still reported, in the About tab under
# "Where it is least reliable", where it belongs as context rather than as a
# per-season alert.


@st.cache_data
def national_series(season: str) -> pd.DataFrame:
    """National recorded yield, the model's hindcast, and the forecast.

    Three series on one extent weighting, so they are comparable:

    ``recorded``
        What DCS published, districts combined by harvested extent.
    ``model, at the time``
        What this system would have said - from ``past_predictions.csv``, where
        each prediction comes from an ensemble retrained on data strictly
        before that season. This is the track record the per-season picker used
        to show one year at a time, and it is far more convincing as a whole
        line than as a single lookup.
    ``forecast``
        The unpublished seasons, with their 80% interval.
    """
    panel, past, horizon = load_panel(), load_past(), load_horizon()
    rows = []

    observed = panel[(panel["season"] == season) & panel[TARGET].notna()]
    for year, block in observed.groupby("year"):
        weights = extent_weights(panel, block["district"], season)
        rows.append({"year": int(year), "series": "recorded",
                     "yield": float(np.average(block[TARGET], weights=weights))})

    if not past.empty:
        for year, block in past[past["season"] == season].groupby("year"):
            weights = extent_weights(panel, block["district"], season)
            rows.append({"year": int(year), "series": "model, at the time",
                         "yield": float(np.average(block["predicted"], weights=weights))})

    if not horizon.empty:
        for year, block in horizon[horizon["season"] == season].groupby("year"):
            weights = extent_weights(panel, block["district"], season)
            entry = {"year": int(year), "series": "forecast",
                     "yield": float(np.average(block["forecast_kg_ha"], weights=weights))}
            if {"lower_kg_ha", "upper_kg_ha"} <= set(block.columns):
                entry["lower"] = float(np.average(block["lower_kg_ha"], weights=weights))
                entry["upper"] = float(np.average(block["upper_kg_ha"], weights=weights))
            rows.append(entry)

    return pd.DataFrame(rows)


def history_chart(series: pd.DataFrame, title: str, height: int = 320) -> None:
    """Recorded history, the model's track record, and the forecast with a band.

    Shared by both tabs so a reader learns the convention once: solid green is
    what was published, grey dashed is what the system would have said at the
    time, orange dashed is the forecast, and the shaded band is its 80%
    interval.
    """
    import altair as alt

    if series.empty:
        st.info("No record to chart.")
        return

    axis = alt.X("year:Q", title="season year", axis=alt.Axis(format="d"),
                 scale=alt.Scale(zero=False, nice=False))
    value = alt.Y("yield:Q", title="kg/ha", scale=alt.Scale(zero=False))
    layers = []

    forecast = series[series["series"] == "forecast"]
    # The interval first, so the lines draw over it.
    if not forecast.empty and "lower" in forecast.columns:
        band = forecast.dropna(subset=["lower", "upper"])
        if not band.empty:
            layers.append(
                alt.Chart(band).mark_area(opacity=0.18, color="#c2683a")
                .encode(x=axis, y=alt.Y("lower:Q", title="kg/ha"), y2="upper:Q"))

    for label, colour, dash in (("recorded", ACCENT, []),
                                ("model, at the time", "#7a8b99", [4, 3]),
                                ("forecast", "#c2683a", [6, 3])):
        block = series[series["series"] == label]
        if block.empty:
            continue
        chart = (alt.Chart(block)
                 .encode(x=axis, y=value,
                         tooltip=[alt.Tooltip("year:Q", format="d", title="year"),
                                  alt.Tooltip("yield:Q", format=",.0f", title="kg/ha"),
                                  alt.Tooltip("series:N", title="series")]))
        layers.append(chart.mark_line(color=colour, strokeDash=dash, strokeWidth=2))
        layers.append(chart.mark_circle(color=colour, size=30, opacity=0.7))

    st.altair_chart(alt.layer(*layers).properties(height=height, title=title),
                    width="stretch")


def band_banner(band: str, seasons_ahead: int) -> None:
    """Say which kind of number this is before showing it.

    A forecast anchored on a recorded yield and one chained on the system's own
    output are different claims, and presenting them identically invites a
    reader to trust them equally. Anything beyond the published horizon is a
    third kind - measured, but with no interval that holds up in real time -
    and is not offered at all rather than being labelled and shown regardless.
    """
    years = seasons_ahead / 2
    if band == "Forecast":
        st.success(
            f"**Forecast** · {years:.1f} year{'s' if years != 1 else ''} ahead. "
            "Anchored on a published yield for the previous same season, so this "
            "rests on a recorded number rather than on another estimate."
        )
    elif band == "Outlook":
        st.info(
            f"**Outlook** · {years:.1f} years ahead. Anchored on this system's own "
            "earlier forecast rather than on a recorded yield, so error compounds "
            "with each step. The interval below still holds up when calibrated on "
            "what a forecaster would have known at the time — which is why this "
            "range is offered and longer ones are not."
        )


def basis_caption(season: str, year: int, trained_through: int) -> None:
    """Where in the calendar this forecast was issued from.

    Every season the app offers is unpublished, so there is no past-outlook
    variant of this caption any more: a season whose outcome exists is not
    something this tool needs to tell anyone about.
    """
    cutoff = CFG["seasons"][season]["midseason_cutoff"]
    st.caption(
        f"Issued at the mid-season cut-off, {cutoff['day']}/{cutoff['month']} of "
        f"{year}, from the ensemble trained through {trained_through}. The outcome "
        "has not been published by the Department of Census and Statistics, so this "
        "figure cannot be checked yet — which is what separates a forecast from "
        "hindsight."
    )


def gate(key: str, selection: tuple, *, ready: bool = True,
         label: str = "Show forecast") -> bool:
    """Show results only for the selection that was actually submitted.

    A button that merely latches is not enough: once pressed it stays pressed,
    so changing a dropdown re-renders a new forecast with no further click. The
    submitted selection is stored instead, and results appear only while the
    current inputs still match it - so a changed input clears the output and
    waits for the button, which is what the button is for.

    ``ready`` is false while any input is still empty, which disables the
    button rather than letting it be pressed on an incomplete selection.
    """
    if st.button(label, type="primary", key=f"btn_{key}", disabled=not ready):
        st.session_state[f"ran_{key}"] = selection
    return ready and st.session_state.get(f"ran_{key}") == selection


# --------------------------------------------------------------------------- #
# National forecast
# --------------------------------------------------------------------------- #

def national_tab() -> None:
    st.subheader("National forecast")
    st.caption(
        "District forecasts combined by harvested extent. District errors are "
        "largely independent of one another, so they cancel when districts are "
        "pooled: accuracy rises from **91.5%** at district level to **96.2%** for "
        "a national seasonal figure, from the very same forecasts."
    )

    panel, past, horizon = load_panel(), load_past(), load_horizon()
    _, trained_through = load_model()

    left, right, _ = st.columns([1, 1, 2])
    # index=None so nothing is pre-selected. A default would put a forecast for
    # an arbitrary season in front of the reader as though they had asked for it.
    season = left.selectbox("Season", SEASONS, index=None, key="nat_season",
                            placeholder="Select a season")
    years = season_years(season) if season else []
    year = right.selectbox(
        "Season year", years, index=None, key="nat_year",
        placeholder="Select a season first" if not season else "Select a year",
        disabled=not season,
        help="Maha is labelled by its starting year: 2024 means the 2024/25 Maha "
             "season, which runs October 2024 to March 2025.",
    )
    year = int(year) if year is not None else None

    if not gate("nat", (season, year), ready=season is not None and year is not None):
        st.info("Choose a season and year, then press **Show forecast**.")
        return

    block = horizon[(horizon["season"] == season) & (horizon["year"] == year)].copy()
    if block.empty:
        st.error(f"No forecast available for {season} {year}.")
        return
    block = block.rename(columns={"forecast_kg_ha": "predicted"})

    ahead = int(block["seasons_ahead"].iloc[0])
    accuracy = float(block["expected_accuracy_pct"].iloc[0])
    district_mae = float(block["expected_mae_kg_ha"].iloc[0])

    st.divider()
    st.markdown(f"### {season} {year} · national")
    band_banner(str(block["band"].iloc[0]) if "band" in block.columns else "", ahead)
    basis_caption(season, year, trained_through)

    weights = extent_weights(panel, block["district"], season)
    national = float(np.average(block["predicted"], weights=weights))

    columns = st.columns(4)
    columns[0].metric("National yield", f"{national:,.0f} kg/ha")
    columns[1].metric(
        "Implied production", f"{national * weights.sum() / 1e6:,.0f} kt",
        help="National yield times the total harvested extent used for weighting.")
    columns[2].metric("Districts covered", f"{len(block)}")

    national_error = load_national_error().get(ahead)
    columns[3].metric(
        "Expected accuracy", f"{accuracy:.1f}%",
        delta=f"{ahead} season{'s' if ahead != 1 else ''} ahead", delta_color="off",
        help="District-level accuracy measured for this chain length. A national "
             "figure is more accurate still, because district errors cancel.")

    if {"lower_kg_ha", "upper_kg_ha"} <= set(block.columns):
        lower = float(np.average(block["lower_kg_ha"], weights=weights))
        upper = float(np.average(block["upper_kg_ha"], weights=weights))
        st.caption(
            f"District-level 80% intervals combine to roughly **{lower:,.0f} – "
            f"{upper:,.0f} kg/ha** on this weighting. Treat that as indicative: the "
            "national interval is calibrated separately in "
            "`national_interval_calibration.csv`, because district errors are "
            "correlated within a season and averaging their bounds overstates the "
            "width."
        )
    if national_error is not None:
        st.caption(
            f"Typical district error at this horizon is ±{district_mae:,.0f} kg/ha. "
            f"At national level it is **±{national_error:,.0f} kg/ha**, because "
            "aggregation cancels the district-specific part — and it grows with the "
            "horizon like everything else, which is why it is read per step rather "
            "than quoted once."
        )

    st.markdown("##### The record, and where this forecast sits in it")
    st.caption(
        "Solid is what the Department of Census and Statistics published. The grey "
        "dashed line is what this system would have said **at the time** — each "
        "point from an ensemble retrained on data strictly before that season, so "
        "it is a genuine track record rather than a fit. The shaded band is the "
        "80% interval on the forecast."
    )
    history_chart(national_series(season), f"National {season} yield, kg/ha")

    st.markdown("##### By climate zone")
    st.caption(
        "The Department of Agriculture's agro-ecological zones. Dry-zone districts "
        "are largely irrigated and out-yield the rainfed Wet zone in Maha; the "
        "ordering reverses in Yala."
    )
    if "climate_zone" not in block.columns:
        zones = panel[["district", "climate_zone"]].drop_duplicates()
        block = block.merge(zones, on="district", how="left")
    block["weight"] = weights

    # No recorded column here any more: every season this tab serves is
    # unpublished by construction, so a "recorded" column could only ever be
    # empty. The published record lives in the chart above instead.
    zonal = block.groupby("climate_zone", observed=True).apply(
        lambda d: pd.Series({
            "districts": len(d),
            "forecast (kg/ha)": np.average(d["predicted"], weights=d["weight"]),
        }), include_groups=False).reset_index()
    st.dataframe(zonal.style.format({"forecast (kg/ha)": "{:,.0f}"}),
                 hide_index=True, width="stretch")

    st.markdown("##### By district")
    wanted = ["district", "climate_zone", "prev_yield", "predicted", "vs_prev_pct"]
    table = block[[c for c in wanted if c in block.columns]].copy()
    if {"lower_kg_ha", "upper_kg_ha"} <= set(block.columns):
        table["80% interval"] = [f"{low:,.0f} – {high:,.0f}" for low, high
                                 in zip(block["lower_kg_ha"], block["upper_kg_ha"])]
    renames = {"climate_zone": "zone", "prev_yield": "last recorded (kg/ha)",
               "predicted": "forecast (kg/ha)", "vs_prev_pct": "change %"}
    table = table.rename(columns=renames)
    st.dataframe(
        table.sort_values("forecast (kg/ha)", ascending=False).style.format({
            "forecast (kg/ha)": "{:,.0f}", "last recorded (kg/ha)": "{:,.0f}",
            "change %": "{:+.1f}"}),
        hide_index=True, width="stretch", height=420,
    )
    st.caption(
        "**Last recorded** is the most recent published yield this forecast is "
        "anchored on, and **change %** is the movement from it. There is no "
        "recorded column for the forecast season itself — that is what makes it a "
        "forecast."
    )


# --------------------------------------------------------------------------- #
# District forecast
# --------------------------------------------------------------------------- #

def district_tab() -> None:
    st.subheader("District forecast")
    st.caption(
        "One district, one season. This is the model's native grain — and its "
        "hardest question, because roughly 85% of the error variance here is "
        "specific to a single district-season and shared with nothing else."
    )

    panel, past, horizon = load_panel(), load_past(), load_horizon()
    model, trained_through = load_model()

    left, middle, right = st.columns([1, 1, 1])
    # All three start empty. Kurunegala was previously pre-selected, which
    # amounted to the app answering a question that had not been asked.
    district = left.selectbox(
        "District", sorted(DISTRICT_NAMES), index=None, key="dis_district",
        placeholder="Select a district")
    season = middle.selectbox("Season", SEASONS, index=None, key="dis_season",
                              placeholder="Select a season")
    years = season_years(season) if season else []
    year = right.selectbox(
        "Season year", years, index=None, key="dis_year",
        placeholder="Select a season first" if not season else "Select a year",
        disabled=not season,
        help="Maha is labelled by its starting year: 2024 means the 2024/25 Maha "
             "season, which runs October 2024 to March 2025.",
    )
    year = int(year) if year is not None else None

    ready = None not in (district, season, year)
    if not gate("dis", (district, season, year), ready=ready):
        st.info("Choose a district, season and year, then press **Show forecast**.")
        return

    row = horizon[(horizon["district"] == district) & (horizon["season"] == season)
                  & (horizon["year"] == year)]

    st.divider()
    st.markdown(f"### {district} · {season} {year}")
    if not row.empty:
        band_banner(str(row.iloc[0].get("band", "")), int(row.iloc[0]["seasons_ahead"]))
    basis_caption(season, year, trained_through)

    if row.empty:
        st.error(
            f"No forecast for {district} in {season} {year}. The most common reason "
            "is a missing previous season — a forecast needs a published yield to "
            "anchor on, and the conflict-affected northern districts have gaps."
        )
        _history_chart(district, season)
        return

    record = row.iloc[0]
    predicted = float(record["forecast_kg_ha"])
    history = panel[(panel["district"] == district) & (panel["season"] == season)].sort_values("year")
    district_mean = float(history[TARGET].mean())

    columns = st.columns(4)
    columns[0].metric("Forecast yield", f"{predicted:,.0f} kg/ha")
    columns[1].metric(
        "vs district average", f"{district_mean:,.0f} kg/ha",
        delta=f"{(predicted / district_mean - 1) * 100:+.1f}%",
        help="This district's mean yield across every season on record.")

    ahead = int(record["seasons_ahead"])
    columns[2].metric("Recorded yield", "not published")
    # The delta used to read "±390 kg/ha", which a reader takes for a range.
    # Measured against the chained backtest that band contains the truth 59%
    # of the time, so the range is now shown separately and properly
    # calibrated, and this metric states only what it is.
    columns[3].metric(
        "Expected accuracy", f"{float(record['expected_accuracy_pct']):.1f}%",
        delta=f"{ahead} season{'s' if ahead != 1 else ''} ahead",
        delta_color="off",
        help="Typical error, measured by chaining forecasts this many seasons "
             "ahead across historical origins. It is an average, not a range — "
             "the range is the 80% interval shown below.")

    lower, upper = record.get("lower_kg_ha"), record.get("upper_kg_ha")
    if pd.notna(lower) and pd.notna(upper):
        realised = record.get("interval_coverage")
        band = st.columns(2)
        band[0].metric("80% interval", f"{lower:,.0f} – {upper:,.0f} kg/ha",
                       help="Calibrated on the chained backtest by conformal "
                            "prediction, separately for each step. It is "
                            "asymmetric because the system under-forecasts "
                            "further out, and a symmetric band would hide that.")
        if pd.notna(realised):
            band[1].metric("That interval's measured coverage",
                           f"{float(realised):.0%}",
                           help="How often an interval built only from what a "
                                "forecaster would have known at the time actually "
                                "contained the recorded yield, against the 80% "
                                "it claims.")
    st.caption(
        f"Anchored on {record['basis']} information. Previous same-season yield "
        f"used as the anchor: {float(record['prev_yield']):,.0f} kg/ha "
        f"({float(record['vs_prev_pct']):+.1f}% change forecast)."
    )

    extent = record.get("prev_harvested_area", history["harvested_area_ha"].dropna().iloc[-1]
                        if history["harvested_area_ha"].notna().any() else np.nan)
    if pd.notna(extent) and extent > 0:
        st.caption(
            f"At a harvested extent of {float(extent):,.0f} ha this implies roughly "
            f"**{predicted * float(extent) / 1e6:,.1f} thousand tonnes** of paddy."
        )

    if "member_spread" in record.index and pd.notna(record["member_spread"]):
        st.markdown("##### Model agreement")
        st.caption(
            "The forecast is the average of four models that fail in different "
            "ways. A wide spread means the season looks unusual relative to what "
            "each of them learned, and the forecast deserves more caution."
        )
        st.metric("Spread between ensemble members", f"{float(record['member_spread']):,.0f} kg/ha")

    _history_chart(district, season)
    _why(model, district, season, year,
         basis=str(record["basis"]) if "basis" in record.index else None)
    _what_if(model, district, season, year, predicted)


@st.cache_data
def district_series(district: str, season: str) -> pd.DataFrame:
    """The same three series as the national chart, for one district."""
    panel, past, horizon = load_panel(), load_past(), load_horizon()
    rows = []

    observed = panel[(panel["district"] == district) & (panel["season"] == season)]
    for row in observed.dropna(subset=[TARGET]).itertuples():
        rows.append({"year": int(row.year), "series": "recorded",
                     "yield": float(getattr(row, TARGET))})

    if not past.empty:
        hindcast = past[(past["district"] == district) & (past["season"] == season)]
        for row in hindcast.itertuples():
            rows.append({"year": int(row.year), "series": "model, at the time",
                         "yield": float(row.predicted)})

    if not horizon.empty:
        ahead = horizon[(horizon["district"] == district)
                        & (horizon["season"] == season)]
        for row in ahead.itertuples():
            entry = {"year": int(row.year), "series": "forecast",
                     "yield": float(row.forecast_kg_ha)}
            if hasattr(row, "lower_kg_ha") and pd.notna(row.lower_kg_ha):
                entry["lower"] = float(row.lower_kg_ha)
                entry["upper"] = float(row.upper_kg_ha)
            rows.append(entry)

    return pd.DataFrame(rows)


def _history_chart(district: str, season: str) -> None:
    """This district's record, the model's track record, and the forecast band.

    Shares :func:`history_chart` with the national tab, so the two read the
    same way and a reader learns the convention once.
    """
    st.markdown("##### The record, and where this forecast sits in it")
    series = district_series(district, season)
    if series.empty:
        st.info("No published record for this district and season.")
        return

    history_chart(series, f"{district} — {season} yield, kg/ha")
    recorded = series[series["series"] == "recorded"]
    st.caption(
        f"{season} yields for {district}, {int(recorded['year'].min())}–"
        f"{int(recorded['year'].max())}. Solid is what was published; the grey "
        "dashed line is what this system would have said **at the time**, each "
        "point from an ensemble retrained on data strictly before that season. "
        "Gaps are seasons the Department of Census and Statistics did not publish, "
        "mostly conflict-period records in the north and east."
    )


def _feature_row(district: str, season: str, year: int) -> pd.DataFrame:
    """The feature row behind a forecast, if one can be assembled."""
    frame = load_frame()
    candidate = frame[(frame["district"] == district) & (frame["season"] == season)
                      & (frame["year"] == year)]
    if candidate.empty:
        pending = pending_feature_rows()
        if not pending.empty:
            candidate = pending[(pending["district"] == district)
                                & (pending["season"] == season)
                                & (pending["year"] == year)]
    return candidate


def _why(model, district: str, season: str, year: int,
         basis: str | None = None) -> None:
    """Per-feature contributions in kg/ha for this district-season.

    Every member is decomposed exactly - SHAP for the two tree members,
    coefficient times centred value for the two linear ones - and the results
    are averaged, so the figures below sum to the model's own prediction rather
    than approximating it. See ``src/explain.py``.
    """
    from src.explain import explain_row

    st.markdown("##### Why this forecast")

    row = _feature_row(district, season, year)
    if row.empty:
        st.info(
            "Not available for this season. A chained forecast is anchored on the "
            "forecast before it, so its inputs are estimates rather than recorded "
            "values and there is nothing firm to attribute the number to."
        )
        return

    try:
        result = explain_row(model, row, background=_background())
    except Exception as error:                                   # noqa: BLE001
        st.warning(f"The contributions could not be computed: {error}")
        return
    if not result:
        return

    # Whether this explains the number shown above depends on which model
    # produced that number, and the difference is not cosmetic.
    if basis == "mid-season":
        st.caption(
            "These contributions explain **the forecast above**: it came from this "
            "same four-member ensemble on these same inputs, and they reconcile to "
            "the kilogram."
        )
    else:
        st.caption(
            f"The forecast above is a *{basis}* one, produced by the three "
            "weather-free members because no weather exists for a season that has "
            "not started. The contributions below come from all four members, so "
            "they explain how the ensemble reads this season rather than "
            "reproducing that exact figure."
        )

    columns = st.columns(3)
    columns[0].metric("Starting point", f"{result['baseline']:,.0f} kg/ha",
                      help="Where the ensemble begins before any of this season's "
                           "drivers are applied. Because every member predicts a "
                           "departure from the previous same-season yield, this sits "
                           "close to that previous yield.")
    columns[1].metric("Net effect of drivers",
                      f"{result['contributions']['contribution'].sum():+,.0f} kg/ha")
    columns[2].metric("This model's prediction", f"{result['predicted']:,.0f} kg/ha")

    top = result["contributions"].head(10).copy()
    top["direction"] = np.where(top["contribution"] >= 0, "raises", "lowers")
    top["label"] = top["feature"].map(lambda f: DRIVER_LABELS.get(f, f))

    import altair as alt

    chart = (alt.Chart(top)
             .mark_bar()
             .encode(
                 x=alt.X("contribution:Q", title="effect on the forecast (kg/ha)"),
                 y=alt.Y("label:N", sort=alt.SortField("contribution", "descending"),
                         title=None),
                 color=alt.Color("direction:N",
                                 scale=alt.Scale(domain=["raises", "lowers"],
                                                 range=[ACCENT, "#b5502f"]),
                                 legend=alt.Legend(title=None, orient="top")),
                 tooltip=[alt.Tooltip("label:N", title="driver"),
                          alt.Tooltip("contribution:Q", format="+,.1f",
                                      title="kg/ha")])
             .properties(height=28 * len(top) + 40))
    st.altair_chart(chart, width="stretch")

    st.caption(
        f"Starting point {result['baseline']:,.0f} + drivers "
        f"{result['contributions']['contribution'].sum():+,.0f} = "
        f"{result['predicted']:,.0f} kg/ha, reconciling to "
        f"{abs(result['residual']):.4f} kg/ha across {result['members']} members. "
        "A driver's effect is measured against a typical district-season, so "
        "**previous same-season yield** can appear as a *negative* driver: a "
        "district coming off an unusually strong season is expected to give some "
        "of it back, which is regression to the mean rather than a forecast of "
        "decline."
    )


def _what_if(model, district: str, season: str, year: int,
             headline: float) -> None:
    """Optional scenario tool, kept visibly separate from the headline figure."""
    candidate = _feature_row(district, season, year)

    with st.expander("What-if: change the drivers and re-run", expanded=False):
        if candidate.empty:
            st.info(
                "Not available for this season. A chained forecast is anchored on "
                "the forecast before it rather than on a recorded yield, so its "
                "inputs are themselves estimates — editing them would build a "
                "scenario on top of a scenario."
            )
            return

        st.caption(
            "This runs the **current** ensemble, trained through "
            f"{load_model()[1]}, on inputs you choose. It answers *what would the "
            "model say if conditions were different*, which is a different question "
            "from the headline figure above, so the two are shown separately."
        )

        basis = candidate.iloc[0].copy()
        columns = st.columns(3)
        for index, (column, (label, unit, low, high, step)) in enumerate(EDITABLE.items()):
            if column not in basis.index or pd.isna(basis[column]):
                continue
            basis[column] = columns[index % 3].number_input(
                f"{label} ({unit})", min_value=low, max_value=high,
                value=float(basis[column]), step=step, key=f"whatif_{column}")

        scenario_frame = basis.to_frame().T
        try:
            scenario = float(model.predict(scenario_frame)[0])
            members = {k: float(v[0]) for k, v in model.predict_members(scenario_frame).items()}
        except Exception as error:                               # noqa: BLE001
            st.error(f"The model could not score these inputs: {error}")
            return

        pair = st.columns(2)
        pair[0].metric("Scenario forecast", f"{scenario:,.0f} kg/ha",
                       delta=f"{scenario - headline:+,.0f} kg/ha vs headline",
                       delta_color="off")
        pair[1].metric("Spread between members",
                       f"{max(members.values()) - min(members.values()):,.0f} kg/ha")

        spread = pd.DataFrame({"model": list(members), "forecast": list(members.values())})
        spread["deviation"] = spread["forecast"] - scenario
        st.dataframe(
            spread.style.format({"forecast": "{:,.0f}", "deviation": "{:+,.0f}"}),
            hide_index=True, width="stretch")

        for message in out_of_range_warnings(basis, load_frame()):
            st.warning(message)


def out_of_range_warnings(row: pd.Series, frame: pd.DataFrame) -> list[str]:
    """Flag inputs outside the range the model was trained on.

    A model asked to predict from inputs it has never seen is extrapolating,
    and the user is told so rather than handed a confident number.
    """
    messages = []
    for column, (label, unit, *_rest) in EDITABLE.items():
        if column not in frame.columns or pd.isna(row.get(column)):
            continue
        low, high = frame[column].quantile([0.01, 0.99])
        if row[column] < low or row[column] > high:
            messages.append(
                f"**{label}** at {row[column]:,.0f} {unit} falls outside the "
                f"1st–99th percentile of the training data "
                f"({low:,.0f}–{high:,.0f} {unit}). The model is extrapolating."
            )
    return messages


# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #

def about_tab() -> None:
    st.subheader("How this forecast is made, and what it can and cannot do")

    metrics = load_metrics()
    if not metrics.empty:
        st.markdown("##### Measured accuracy")
        st.caption(
            "Rolling-origin backtesting: the ensemble is retrained at every origin "
            "year from 1995 and tested on the year it has never seen, giving 26 "
            "independent out-of-sample tests rather than one lucky split. Accuracy "
            "is 100% minus the mean absolute percentage error."
        )
        show = metrics[["n", "accuracy_pct", "within_10pct", "mae_kg_ha", "rmse_kg_ha", "r2"]]
        show.columns = ["n", "accuracy %", "within 10%", "MAE kg/ha", "RMSE kg/ha", "R²"]
        st.dataframe(show.style.format({
            "accuracy %": "{:.2f}", "within 10%": "{:.1f}", "MAE kg/ha": "{:,.1f}",
            "RMSE kg/ha": "{:,.1f}", "R²": "{:.3f}"}), width="stretch")

    st.markdown("##### How far ahead it can see, and why it stops there")
    horizon = load_horizon()
    if not horizon.empty:
        st.info(
            "**The system forecasts four years, and measures eight.** Forecast "
            "skill — beating the assumption that this season resembles the last — "
            "holds for all eight. What runs out sooner is the ability to say *how "
            "uncertain* any single forecast is: an interval calibrated only on "
            "what a forecaster would have known at the time contains the recorded "
            "yield about 78% of the time at six months, but barely half by eight "
            "years. A number whose stated range is wrong that often is not worth "
            "publishing, whatever its average skill — so the last four years live "
            "in the report as a finding rather than in the app as a product."
        )
        st.caption(
            "Degradation is measured, not assumed: each row comes from chaining "
            "forecasts that many seasons ahead across historical origins, so "
            "compounding is already included."
        )
        steps = (horizon.groupby(["seasons_ahead", "season", "year"], as_index=False)
                 .agg(expected_accuracy_pct=("expected_accuracy_pct", "first"),
                      expected_mae_kg_ha=("expected_mae_kg_ha", "first"),
                      districts=("district", "count"))
                 .sort_values("seasons_ahead"))
        steps["season year"] = steps["season"] + " " + steps["year"].astype(int).astype(str)
        st.dataframe(
            steps[["season year", "seasons_ahead", "districts",
                   "expected_mae_kg_ha", "expected_accuracy_pct"]]
            .rename(columns={"seasons_ahead": "seasons ahead",
                             "expected_mae_kg_ha": "expected MAE kg/ha",
                             "expected_accuracy_pct": "expected accuracy %"})
            .style.format({"expected MAE kg/ha": "{:,.0f}", "expected accuracy %": "{:.1f}"}),
            hide_index=True, width="stretch")

    st.markdown("##### What drives the forecast")
    importance = load_global_importance()
    if not importance.empty:
        st.caption(
            "How much each driver is worth, measured by shuffling it and watching "
            "error rise. The ensemble is fitted on seasons before 2013 and shuffled "
            "on 2013-2020, which it has never seen — shuffling inside the training "
            "data would measure how much the model *relied* on a driver rather than "
            "how much it *helps*. Permutation importance is model-agnostic, so "
            "unlike SHAP it covers all four members, not just the two tree ones."
        )
        show = importance.head(10).copy()
        show["driver"] = show["feature"].map(lambda f: DRIVER_LABELS.get(f, f))
        show = show[["driver", "mae_increase", "std", "used_by_members"]]
        show.columns = ["driver", "MAE rises by (kg/ha)", "±", "used by members"]
        st.dataframe(
            show.style.format({"MAE rises by (kg/ha)": "{:,.2f}", "±": "{:,.2f}"}),
            hide_index=True, width="stretch")
        st.caption(
            "**Previous same-season yield is absent from this table on purpose.** "
            "It is the anchor every member predicts a departure from, so shuffling "
            "it corrupts the starting point as well as the feature, and the result "
            "would measure the parameterisation rather than the driver. Its effect "
            "shows up instead in the per-forecast breakdown on the District "
            "forecast tab."
        )

    st.markdown("##### Past outlook versus forecast")
    st.write(
        "Selecting a season from **1995 to 2025** gives a *past outlook*: what the "
        "system would have said at that season's cut-off, from an ensemble "
        "retrained on data strictly earlier. Every figure in the accuracy table "
        "above is built from exactly these predictions. Selecting **2026 or later** "
        "gives a *forecast* whose outcome is not yet known. The app never "
        "re-predicts a past season with the current model, because a model that "
        "has already seen a season is not forecasting it."
    )

    st.markdown("##### What it is")
    st.write(
        "A forecast of **district-season average paddy yield**, issued roughly "
        "halfway through the cultivation season — 31 December for Maha, 31 July "
        "for Yala. It uses previous seasons' yields and extents, the weather "
        "observed up to that date, and fixed district characteristics: climate "
        "zone and major-irrigation share. It does **not** use the current "
        "season's harvested extent, which is not known until the season ends."
    )

    st.markdown("##### What it is not")
    st.write(
        "It is a **decision-support estimate at district level, not a farm-level "
        "prediction**. It cannot tell an individual cultivator what their field "
        "will yield. Most year-to-year variation in a district's yield is specific "
        "to that district and season, and no model built in this project could "
        "predict it — including one handed the actual yields of all 24 other "
        "districts in the same season, which reaches MAE 307 against this "
        "system's 306."
    )

    st.markdown("##### On weather")
    st.write(
        "Adding seasonal weather does **not** significantly improve the forecast. "
        "That is not because weather is irrelevant to paddy: the strongest effect "
        "found is rain during the ripening and harvest quarter, which reduces "
        "yield through lodging and grain damage. But at the moment the forecast is "
        "issued, that quarter is still in the future. The weather that matters "
        "most is precisely the weather not yet knowable."
    )

    st.markdown("##### Where it is least reliable")
    st.write(
        "Conflict-affected northern districts have sparse records and the largest "
        "errors, Jaffna worst. Accuracy also collapses under structural breaks: "
        "across the 2021-2025 agrochemical-ban period, error rises from MAE 306 to "
        "523 kg/ha and the simplest baseline becomes the most robust predictor. "
        "Treat any forecast issued during an unusual policy period with caution."
    )


# --------------------------------------------------------------------------- #

def main() -> None:
    st.title("🌾 PaddyPredict")
    st.caption(
        "Paddy yield forecasting for Sri Lanka, at district and national level · "
        "25 districts · Maha and Yala seasons · built on Department of Census "
        "and Statistics records and CHIRPS rainfall"
    )

    national, district, about = st.tabs(
        ["National forecast", "District forecast", "About the model"])
    with national:
        national_tab()
    with district:
        district_tab()
    with about:
        about_tab()


if __name__ == "__main__":
    main()
