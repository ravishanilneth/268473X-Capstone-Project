"""Forecasting seasons whose outcome has not yet been published.

Why this module exists
----------------------
Backtesting shows what the model *would have* forecast for seasons whose
outcome is already known. That is how a forecasting system is validated, and it
is what every metric in this project rests on - but it is not forecasting. A
system that can only re-predict the past is a validation harness, not a
decision-support tool.

A season is genuinely forecastable when three things hold at once:

1. its mid-season cut-off has passed, so the weather the model needs exists;
2. the previous same-season statistics have been published, so the lagged
   predictors exist;
3. its own outcome has **not** been published, so the forecast is a real
   prediction rather than a retrospective fit.

Sri Lanka's calendar makes this a recurring window rather than a rare
coincidence. DCS publishes district yield some months after a season ends, so
between a season's cut-off and its publication there is a period - typically
several months - during which this system produces the estimate that does not
otherwise exist. That period is the system's entire reason for being.

Run directly::

    python -m src.forecast
"""

from __future__ import annotations

import datetime as dt

import joblib
import numpy as np
import pandas as pd

from src.config import CFG, SEASONS, TARGET, resolve, season_window
from src.features.build import add_lag_features
from src.models.search import expand_features, feature_sets
from src.features.weather import add_nonlinear_and_interaction_terms

# Accuracy per chain length, loaded from the measurement rather than copied
# from it. ``src/horizon_study.py`` writes reports/tables/horizon_error.csv by
# chaining forecasts forward from historical origins; reading it here means the
# horizon the app offers and the accuracy it claims are the same artefact, and
# extending one cannot silently leave the other behind.
#
# There is deliberately no fallback table. An earlier version carried a
# hardcoded six-step dict, so a missing CSV silently reset the horizon from
# sixteen steps to six and the app served a range no document described. A loud
# failure is correct: the table is an output of the study, not a constant.


def _load_horizon_error() -> dict[int, tuple[float, float]]:
    """{seasons ahead: (MAE kg/ha, accuracy %)} from the horizon study."""
    path = resolve("tables") / "horizon_error.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - run `python -m src.evaluation.horizon`. The forecast "
            "horizon and the accuracy it quotes both come from this table, so "
            "there is no safe default to fall back on.")
    table = pd.read_csv(path)
    return {int(r.seasons_ahead): (float(r.mae), float(r.accuracy_pct))
            for r in table.itertuples()}


HORIZON_ERROR = _load_horizon_error()

# How far degradation has been measured: the point where skill against simply
# repeating the previous season stops being significant. Derived, never chosen,
# because quoting a forecast whose error has never been measured is the failure
# this project criticises in the benchmark literature (D-12).
MEASURED_HORIZON = max(HORIZON_ERROR)


def _load_publish_horizon() -> int:
    """How far the system actually serves, from the interval coverage table.

    A strictly tighter constraint than skill, and a different question. Skill
    asks whether the forecast beats repeating the previous season, and it does
    so for all sixteen measured steps. This asks whether the system can state *how
    uncertain* any particular forecast is - and past four years the answer is
    no: an interval calibrated only on what a forecaster would have known at
    the time contains the truth barely half the time while claiming 80%.
    Publishing a number with a band that wrong is not made acceptable by a
    caption, so the product stops here and the longer measurement is reported
    as a finding instead (D-28).
    """
    from src.evaluation.uncertainty import COVERAGE_TOLERANCE, publish_horizon

    path = resolve("tables") / "interval_coverage.csv"
    if not path.exists():
        return MEASURED_HORIZON
    limit = publish_horizon(pd.read_csv(path), tolerance=COVERAGE_TOLERANCE)
    return limit or MEASURED_HORIZON


PUBLISH_HORIZON = _load_publish_horizon()

# Retained under the old name because callers and tests reference it. It means
# the published cap, which is what every caller actually wanted.
MAX_HORIZON = PUBLISH_HORIZON

# Two bands, and the boundary between them is the same derived number. A
# "Forecast" rests on a recorded previous season; an "Outlook" is chained on
# the system's own output but still carries an interval that holds up in real
# time. Anything past PUBLISH_HORIZON would be a third kind - a trend
# projection with no valid interval - and is not offered.
BAND_FORECAST, BAND_OUTLOOK = "Forecast", "Outlook"


def horizon_band(seasons_ahead: int) -> str:
    """Which band a step falls in. Derived from the basis, not from a constant.

    Steps 1 and 2 anchor on a published yield - the mid-season and pre-season
    regimes - so they are forecasts in the ordinary sense. Every later step
    anchors on the system's own earlier output.
    """
    return BAND_FORECAST if seasons_ahead <= 2 else BAND_OUTLOOK

STATIC_COLUMNS = [
    "climate_zone", "major_irrigation_share", "official_annual_rainfall_mm",
    "wet_zone_share", "intermediate_zone_share", "dry_zone_share",
    "conflict_affected_district",
]


def pending_seasons(panel: pd.DataFrame, today: dt.date | None = None) -> list[tuple[str, int]]:
    """Seasons whose cut-off has passed but whose outcome is not yet published."""
    today = today or dt.date.today()
    observed = panel[panel[TARGET].notna()]
    pending = []

    for season in SEASONS:
        latest = int(observed[observed["season"] == season]["year"].max())
        for year in range(latest + 1, CFG["period"]["last_year"] + 1):
            _, cutoff = season_window(season, year, to_cutoff=True)
            if cutoff <= today:
                pending.append((season, year))
    return pending


def build_forecast_rows(today: dt.date | None = None) -> pd.DataFrame:
    """Feature rows for every pending season, built from history plus live weather.

    A stub row is appended for each pending district-season with the target left
    empty, then the ordinary lag machinery runs over the combined frame. Because
    every lag is a backward shift, the stub row picks up exactly the predictors a
    forecaster would have: the previous season's outcome, the district's recent
    trajectory, and the weather observed so far.
    """
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    weather = pd.read_csv(resolve("interim") / "weather_features.csv")

    pending = pending_seasons(panel, today)
    if not pending:
        return pd.DataFrame()

    stubs = []
    for season, year in pending:
        for district in sorted(panel["district"].unique()):
            history = panel[(panel["district"] == district) & (panel["season"] == season)]
            if history.empty:
                continue
            latest = history.sort_values("year").iloc[-1]
            row = {"district": district, "season": season, "year": year,
                   TARGET: np.nan, "sown_area_ha": np.nan, "harvested_area_ha": np.nan}
            for column in STATIC_COLUMNS:
                if column in latest.index:
                    row[column] = latest[column]
            stubs.append(row)

    combined = pd.concat([panel, pd.DataFrame(stubs)], ignore_index=True)
    # Weather for the pending season replaces the stub's empty columns.
    combined = combined.drop(columns=[c for c in combined.columns if c.startswith(("x_", "xs_"))],
                             errors="ignore")
    combined = combined.merge(weather, on=["district", "year", "season"], how="left")
    combined = add_nonlinear_and_interaction_terms(combined)
    combined = expand_features(add_lag_features(combined))

    keys = {(season, year) for season, year in pending}
    forecast = combined[[(s, y) in keys for s, y in zip(combined["season"], combined["year"])]]
    # A forecast needs a previous season to anchor on.
    return forecast[forecast["prev_yield"].notna()].reset_index(drop=True)


def horizon(panel: pd.DataFrame, today: dt.date | None = None) -> list[dict]:
    """Every season that can be forecast now, and on what basis.

    Three regimes, in decreasing order of information:

    ``mid-season``
        The cut-off has passed, so observed weather is available. The full
        four-member ensemble is used. One step only - step 1.
    ``pre-season``
        The previous season's yield is published but the cut-off has not
        arrived, so no weather exists for this season yet. The weather-free
        members carry it. One step only - step 2.
    ``chained``
        Even the previous season is unpublished, so this season's own forecast
        stands in for a recorded yield, and error compounds with each link.
        Every remaining step is of this kind.

    The cost of each further step is measured rather than argued, in
    ``reports/tables/horizon_error.csv``: within a season, MAE runs 275 -> 458
    (Yala) and 322 -> 480 (Maha) across eight years, and accuracy falls 92.2%
    to 87.8%. Skill against repeating the previous season stays significant
    throughout, at 10.6-12.5% per four-step block
    (``reports/tables/horizon_skill_blocks.csv``).

    Every figure quoted here has an artefact behind it. An earlier version of
    this docstring described a one-chained-step regime and quoted two
    weather-cost numbers that appeared nowhere else in the repository; the
    correction is recorded in docs/DECISIONS.md.
    """
    today = today or dt.date.today()
    observed = panel[panel[TARGET].notna()]
    latest = {s: int(observed[observed["season"] == s]["year"].max()) for s in SEASONS}

    candidates = []
    # Enough candidate years per season to fill MAX_HORIZON steps, which
    # alternate between the two seasons, plus one spare so the cap - not the
    # candidate list - is what limits the plan.
    span = MAX_HORIZON // 2 + 2
    for season in SEASONS:
        for year in range(latest[season] + 1, latest[season] + span):
            start, _ = season_window(season, year)
            _, cutoff = season_window(season, year, to_cutoff=True)
            candidates.append({"season": season, "year": year, "start": start,
                               "cutoff": cutoff, "prev_published": year - 1 <= latest[season]})

    plan = []
    for entry in sorted(candidates, key=lambda e: e["start"]):
        if entry["prev_published"] and entry["cutoff"] <= today:
            entry["basis"] = "mid-season"
        elif entry["prev_published"]:
            entry["basis"] = "pre-season"
        else:
            entry["basis"] = "chained"
        plan.append(entry)
    return plan[:MAX_HORIZON]


def forecast(today: dt.date | None = None) -> pd.DataFrame:
    """Predict every pending district-season. Returns one row per district."""
    rows = build_forecast_rows(today)
    if rows.empty:
        return rows

    bundle = joblib.load(resolve("models") / "final_ensemble.joblib")
    model = bundle["model"]

    rows = rows.copy()
    rows["forecast_kg_ha"] = model.predict(rows)
    for label, values in model.predict_members(rows).items():
        rows[f"member_{label}"] = values

    member_columns = [c for c in rows.columns if c.startswith("member_")]
    rows["member_spread"] = rows[member_columns].max(axis=1) - rows[member_columns].min(axis=1)
    rows["vs_prev_pct"] = (rows["forecast_kg_ha"] / rows["prev_yield"] - 1) * 100

    keep = (["district", "season", "year", "climate_zone", "prev_yield",
             "forecast_kg_ha", "vs_prev_pct", "member_spread"] + member_columns)
    return rows[keep].sort_values(["season", "year", "district"]).reset_index(drop=True)


def national_forecast(rows: pd.DataFrame, panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Area-weighted national aggregate of a set of district forecasts."""
    if rows.empty:
        return rows
    if panel is None:
        panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")

    areas = (panel[panel["harvested_area_ha"].notna()]
             .sort_values("year").groupby(["district", "season"], observed=True)
             ["harvested_area_ha"].last().rename("weight").reset_index())
    merged = rows.merge(areas, on=["district", "season"], how="left")
    merged["weight"] = merged["weight"].fillna(merged["weight"].median())

    out = []
    for (season, year), group in merged.groupby(["season", "year"]):
        out.append({
            "season": season, "year": int(year), "districts": len(group),
            "forecast_kg_ha": float(np.average(group["forecast_kg_ha"], weights=group["weight"])),
            "harvested_area_ha": float(group["weight"].sum()),
        })
    national = pd.DataFrame(out)
    national["implied_production_000t"] = (
        national["forecast_kg_ha"] * national["harvested_area_ha"] / 1e6)
    return national


def forecast_ahead(today: dt.date | None = None) -> pd.DataFrame:
    """Forecast every season in the plan: one mid-season, one pre-season, and
    the rest chained.

    Seasons are processed in calendar order so that a chained season can use the
    forecast produced for the season before it. That ordering is what makes the
    chain possible and also what makes it compound.
    """
    today = today or dt.date.today()
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    weather = pd.read_csv(resolve("interim") / "weather_features.csv")
    bundle = joblib.load(resolve("models") / "final_ensemble.joblib")
    model = bundle["model"]

    # Members that need no weather at all, for pre-season and chained regimes.
    weather_free = [m for m in model.fitted_ if not any(c.startswith(("x_", "xs_")) for c in m[1])]

    working = panel.copy()
    results = []

    for entry in horizon(panel, today):
        season, year, basis = entry["season"], entry["year"], entry["basis"]

        stubs = []
        for district in sorted(panel["district"].unique()):
            history = working[(working["district"] == district) & (working["season"] == season)]
            history = history[history[TARGET].notna()]
            if history.empty:
                continue
            latest = history.sort_values("year").iloc[-1]
            row = {"district": district, "season": season, "year": year, TARGET: np.nan,
                   "sown_area_ha": np.nan, "harvested_area_ha": np.nan}
            for column in STATIC_COLUMNS:
                if column in latest.index:
                    row[column] = latest[column]
            stubs.append(row)
        if not stubs:
            continue

        combined = pd.concat([working, pd.DataFrame(stubs)], ignore_index=True)
        combined = combined.drop(columns=[c for c in combined.columns if c.startswith(("x_", "xs_"))],
                                 errors="ignore")
        combined = combined.merge(weather, on=["district", "year", "season"], how="left")
        combined = add_nonlinear_and_interaction_terms(combined)
        combined = expand_features(add_lag_features(combined))

        target_rows = combined[(combined["season"] == season) & (combined["year"] == year)]
        target_rows = target_rows[target_rows["prev_yield"].notna()].copy()
        if target_rows.empty:
            continue

        if basis == "mid-season":
            target_rows["forecast_kg_ha"] = model.predict(target_rows)
            members = model.predict_members(target_rows)
        else:
            anchor = target_rows["prev_yield"].to_numpy(dtype=float)
            stacked, members = [], {}
            for label, columns, mode, pipeline in weather_free:
                raw = pipeline.predict(target_rows[columns])
                values = anchor + raw if mode == "change" else anchor * raw
                stacked.append(values)
                members[label] = values
            target_rows["forecast_kg_ha"] = np.mean(np.column_stack(stacked), axis=1)

        for label, values in members.items():
            target_rows[f"member_{label}"] = values
        member_columns = [c for c in target_rows.columns if c.startswith("member_")]
        target_rows["member_spread"] = (target_rows[member_columns].max(axis=1)
                                        - target_rows[member_columns].min(axis=1))
        target_rows["vs_prev_pct"] = (target_rows["forecast_kg_ha"] / target_rows["prev_yield"] - 1) * 100
        target_rows["basis"] = basis
        target_rows["cutoff"] = str(entry["cutoff"])

        results.append(target_rows[["district", "season", "year", "basis", "cutoff",
                                    "climate_zone", "prev_yield", "forecast_kg_ha",
                                    "vs_prev_pct", "member_spread"]])

        # Feed this forecast forward so a later chained season can anchor on it.
        promoted = target_rows[["district", "season", "year", "forecast_kg_ha"]].copy()
        promoted = promoted.rename(columns={"forecast_kg_ha": TARGET})
        for column in STATIC_COLUMNS:
            if column in target_rows.columns:
                promoted[column] = target_rows[column].to_numpy()
        promoted["sown_area_ha"] = np.nan
        promoted["harvested_area_ha"] = np.nan
        working = pd.concat([working, promoted], ignore_index=True)

    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)


def _main() -> int:
    today = dt.date.today()
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    pending = pending_seasons(panel, today)

    print(f"Today: {today}")
    if not pending:
        print("\nNo season is currently forecastable. Either every cut-off that has "
              "passed already has a published outcome, or the next cut-off has not "
              "yet been reached.")
        return 0

    print("\nForecastable now (cut-off passed, outcome not yet published):")
    for season, year in pending:
        start, end = season_window(season, year)
        _, cutoff = season_window(season, year, to_cutoff=True)
        print(f"  {season} {year}: season {start} to {end}, forecast issued at {cutoff}")

    rows = forecast(today)
    if rows.empty:
        print("\nNo district had enough history to anchor a forecast.")
        return 0

    output = resolve("tables") / "live_forecast.csv"
    rows.to_csv(output, index=False)

    # The full horizon is written alongside the mid-season forecast, each season
    # carrying the accuracy measured for its own chain length rather than
    # inheriting the headline figure. See docs/DECISIONS.md D-22.
    extended = forecast_ahead(today)
    plan = horizon(panel, today)
    step_of = {(entry["season"], entry["year"]): step
               for step, entry in enumerate(plan, start=1)}
    horizon_output = resolve("tables") / "forecast_horizon.csv"
    if not extended.empty and plan:
        extended["seasons_ahead"] = [
            step_of.get((row.season, row.year)) for row in extended.itertuples()
        ]
        extended["expected_mae_kg_ha"] = extended["seasons_ahead"].map(
            lambda step: HORIZON_ERROR.get(step, (np.nan, np.nan))[0])
        extended["expected_accuracy_pct"] = extended["seasons_ahead"].map(
            lambda step: HORIZON_ERROR.get(step, (np.nan, np.nan))[1])
        extended["band"] = extended["seasons_ahead"].map(horizon_band)

        # A calibrated interval per step, plus the real-time coverage that
        # interval actually achieved. Publishing the coverage beside the bound
        # is the point: a band is only worth showing if a reader can see how
        # often it has held.
        calibration_path = resolve("tables") / "interval_calibration.csv"
        if calibration_path.exists():
            from src.evaluation.uncertainty import apply_intervals

            extended = apply_intervals(extended, pd.read_csv(calibration_path),
                                       level=0.80)
        coverage_path = resolve("tables") / "interval_coverage.csv"
        if coverage_path.exists():
            coverage = pd.read_csv(coverage_path)
            realtime = (coverage[coverage["level"] == 0.80]
                        .set_index("seasons_ahead")["realtime"])
            extended["interval_coverage"] = extended["seasons_ahead"].map(realtime)

        extended.to_csv(horizon_output, index=False)

    print(f"\n{'-' * 78}")
    print(f"{'district':<15}{'zone':<14}{'prev':>9}{'forecast':>11}{'change':>9}{'spread':>9}")
    print(f"{'-' * 78}")
    for _, r in rows.iterrows():
        print(f"{r['district']:<15}{str(r['climate_zone']):<14}{r['prev_yield']:>9,.0f}"
              f"{r['forecast_kg_ha']:>11,.0f}{r['vs_prev_pct']:>8.1f}%{r['member_spread']:>9,.0f}")

    national = national_forecast(rows, panel)
    print(f"\n{'-' * 78}")
    for _, r in national.iterrows():
        print(f"NATIONAL {r['season']} {r['year']}: {r['forecast_kg_ha']:,.0f} kg/ha across "
              f"{r['districts']} districts")
        print(f"  implied production at last known extent: "
              f"{r['implied_production_000t']:,.0f} thousand tonnes")

    if not extended.empty and plan:
        print(f"\n{'-' * 78}")
        print("Full horizon. The accuracy below is measured by chaining that many "
              "seasons\nahead across historical origins, so compounding is already "
              "included:")
        print(f"\n{'season':<12}{'ahead':>7}{'national':>12}{'districts':>11}"
              f"{'exp. MAE':>11}{'exp. acc':>10}")
        summary = national_forecast(extended, panel)
        summary["seasons_ahead"] = [
            step_of.get((row.season, row.year)) for row in summary.itertuples()
        ]
        for _, r in summary.sort_values("seasons_ahead").iterrows():
            step = step_of.get((r["season"], r["year"]))
            mae, accuracy = HORIZON_ERROR.get(step, (float("nan"), float("nan")))
            label = f"{r['season']} {int(r['year'])}"
            print(f"{label:<12}{step:>7}{r['forecast_kg_ha']:>12,.0f}"
                  f"{r['districts']:>11,d}{mae:>11,.0f}{accuracy:>9.1f}%")
        print(f"\nwritten -> {horizon_output}")

    print(f"\nwritten -> {output}")
    print("\nThese are genuine forecasts: the outcome has not been published, so they "
          "cannot be checked yet. That is what distinguishes them from every other "
          "number in this project.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
