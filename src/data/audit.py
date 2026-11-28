"""Independent audit of the data integration.

Written to answer a specific challenge: could the error magnitude be caused by a
bug in how the two sources were joined? A season-year misalignment in the
weather merge would be invisible in every summary statistic *and* would produce
exactly the null weather result observed in D-11 and D-12, so it had to be ruled
out rather than assumed away.

Each check re-derives a value independently of the pipeline that produced it -
re-reading the source workbook, or recomputing an aggregate straight from the
daily series - so a shared bug cannot make both sides agree.

Run directly::

    python -m src.data.audit
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import TARGET, resolve, season_window
from src.features.build import add_lag_features, build_modelling_frame

# District, season, labelled year - chosen to span the period and the zones.
DCS_SPOT_CHECKS = [
    ("COLOMBO", "1978/1979", "Colombo", 1978),
    ("KURUNEGALA", "2019/2020", "Kurunegala", 2019),
    ("ANURADHAPURA", "2010/2011", "Anuradhapura", 2010),
    ("HAMBANTOTA", "2017/2018", "Hambantota", 2017),
    ("POLONNARUWA", "2024/2025", "Polonnaruwa", 2024),
]

WEATHER_SPOT_CHECKS = [
    ("Kurunegala", 2016, "Maha"),
    ("Anuradhapura", 2010, "Maha"),
    ("Hambantota", 2019, "Yala"),
    ("Jaffna", 2005, "Maha"),
    ("Galle", 1998, "Yala"),
]

PLAUSIBLE_RANGES = {
    TARGET: (1000, 7000, "kg/ha"),
    "harvested_area_ha": (0, 130_000, "ha"),
    "rain_total_season": (50, 4000, "mm"),
    "temp_avg_season": (15, 32, "degC"),
    "humidity_avg_season": (50, 95, "%"),
}


def audit_dcs_parsing() -> pd.DataFrame:
    """Re-read the source workbook directly and compare against the panel."""
    warnings.filterwarnings("ignore")
    panel = pd.read_csv(resolve("interim") / "dcs_panel.csv")
    raw = pd.ExcelFile(resolve("raw_dcs") / "yield_kg_ha_Maha.xlsx").parse(0, header=None)
    years, subheaders = raw.iloc[2].tolist(), raw.iloc[3].tolist()

    rows = []
    for excel_name, year_label, district, year in DCS_SPOT_CHECKS:
        matches = raw[raw[1].astype(str).str.strip().str.upper() == excel_name]
        columns = [i for i, v in enumerate(years) if str(v).strip() == year_label]
        if matches.empty or not columns:
            rows.append({"district": district, "year": year, "status": "NOT FOUND"})
            continue

        start = columns[0]
        total = [i for i in range(start, start + 4) if str(subheaders[i]).strip().title() == "Total"]
        from_excel = float(raw.iat[matches.index[0], total[0]])

        cell = panel[(panel["district"] == district) & (panel["year"] == year) & (panel["season"] == "Maha")]
        from_panel = float(cell[TARGET].iloc[0]) if len(cell) else np.nan

        rows.append({"district": district, "year": year, "excel": from_excel, "panel": from_panel,
                     "status": "MATCH" if abs(from_excel - from_panel) < 1 else "MISMATCH"})
    return pd.DataFrame(rows)


def audit_weather_aggregation() -> pd.DataFrame:
    """Recompute seasonal aggregates straight from the daily series.

    The panel's rainfall is CHIRPS, falling back to NASA POWER on any day
    CHIRPS lacks (D-16). The two daily files are read and combined here
    directly, rather than through ``features.weather.load_daily``, so that a
    bug in that shared loader could not make both sides agree.
    """
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    daily = pd.read_csv(resolve("interim") / "weather_daily.csv", parse_dates=["date"])
    chirps = pd.read_csv(resolve("interim") / "chirps_daily.csv", parse_dates=["date"])
    daily = daily.merge(chirps, on=["district", "date"], how="left")
    daily["PRECTOTCORR"] = daily["CHIRPS_RAIN"].fillna(daily["PRECTOTCORR"])

    rows = []
    for district, year, season in WEATHER_SPOT_CHECKS:
        start, end = season_window(season, year)
        window = daily[(daily["district"] == district)
                       & (daily["date"] >= pd.Timestamp(start))
                       & (daily["date"] <= pd.Timestamp(end))]
        cell = panel[(panel["district"] == district) & (panel["year"] == year) & (panel["season"] == season)]
        if cell.empty:
            continue
        record = cell.iloc[0]
        rows.append({
            "district": district, "season": season, "year": year,
            "window": f"{start} to {end}", "days": len(window),
            "rain_recomputed": round(float(window["PRECTOTCORR"].sum()), 1),
            "rain_panel": round(float(record["rain_total_season"]), 1),
            "status": "MATCH" if abs(window["PRECTOTCORR"].sum() - record["rain_total_season"]) < 0.5 else "MISMATCH",
        })
    return pd.DataFrame(rows)


def audit_known_climate_events() -> pd.DataFrame:
    """End-to-end check: do documented droughts and floods appear in both series?

    The strongest available alignment test. If weather were joined to the wrong
    season, the 2011 floods and the 1995 drought would not line up with the
    yield record - and they do.
    """
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    panel = panel[panel[TARGET].notna()]
    maha = panel[panel["season"] == "Maha"].copy()

    for column in (TARGET, "rain_total_season"):
        grouped = maha.groupby("district")[column]
        maha[f"{column}_z"] = (maha[column] - grouped.transform("mean")) / grouped.transform("std")

    national = maha.groupby("year")[[f"{TARGET}_z", "rain_total_season_z"]].mean()
    national.columns = ["yield_anomaly", "rain_anomaly"]
    national["correlation_all"] = national["rain_anomaly"].corr(national["yield_anomaly"])
    return national.round(3)


def audit_join_integrity() -> dict:
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    keys = ["district", "year", "season"]
    weather_columns = [c for c in panel.columns if c.endswith(("_season", "_cutoff"))]
    return {
        "rows": len(panel),
        "unique_keys": len(panel.drop_duplicates(keys)),
        "duplicate_keys": len(panel) - len(panel.drop_duplicates(keys)),
        "districts": panel["district"].nunique(),
        "weather_nulls": int(panel[weather_columns].isna().sum().sum()),
        "climate_zone_nulls": int(panel["climate_zone"].isna().sum()),
        "districts_with_multiple_zones": int((panel.groupby("district")["climate_zone"].nunique() > 1).sum()),
    }


def audit_lag_alignment() -> dict:
    """Verify lags come from the previous same-season observation and nothing else.

    Lags are deliberately computed on the *full* panel before rows lacking a
    predecessor are dropped, so re-deriving them on the filtered frame will
    disagree for each district-season's first surviving row. That disagreement
    is correct behaviour, not a defect.
    """
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    frame = build_modelling_frame(panel)
    self_leak = int(np.isclose(frame["prev_yield"], frame[TARGET]).sum())

    # The lags the pipeline builds on the full panel, compared against an
    # independent derivation - an as-of join to the latest *strictly earlier*
    # row of the same district and season - rather than re-running the
    # groupby-shift the implementation itself uses.
    full = add_lag_features(panel).sort_values("year")
    earlier = (panel[["district", "season", "year", TARGET]]
               .rename(columns={"year": "source_year", TARGET: "expected_prev"})
               .sort_values("source_year"))
    joined = pd.merge_asof(full, earlier, left_on="year", right_on="source_year",
                           by=["district", "season"], allow_exact_matches=False)
    aligned = np.isclose(joined["prev_yield"].fillna(-1), joined["expected_prev"].fillna(-1)).all()

    # Where whole years are missing from the record (conflict-era northern
    # districts), the predecessor is older than one year. It is still past
    # information, so not leakage, but the lag is staler than its name says -
    # reported rather than hidden, as D-18 did for the other-season lag.
    modelled = frame[["district", "season", "year"]].merge(
        joined[["district", "season", "year", "source_year"]], on=["district", "season", "year"])
    stale = modelled[modelled["year"] - modelled["source_year"] > 1]

    return {"rows": len(frame),
            "prev_yield_is_latest_earlier_same_season": bool(aligned),
            "rows_where_prev_equals_current": self_leak,
            "rows_whose_predecessor_is_over_1_year_old": len(stale)}


def audit_repeated_values() -> pd.DataFrame:
    """Consecutive seasons recording an identical yield.

    These are almost certainly carried-forward estimates from seasons when
    crop-cutting surveys could not be run, not independent measurements: 85% of
    them fall in conflict-affected districts against a 25% base rate, and all
    lie between 1988 and 2009. They flatter the persistence baseline, which
    predicts them exactly.
    """
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    observed = panel[panel[TARGET].notna()].sort_values(["district", "season", "year"])
    repeated = observed[observed.groupby(["district", "season"])[TARGET].diff() == 0]
    return repeated[["district", "season", "year", TARGET, "conflict_affected_district"]]


def audit_units() -> pd.DataFrame:
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    rows = []
    for column, (low, high, unit) in PLAUSIBLE_RANGES.items():
        series = panel[column].dropna()
        rows.append({"column": column, "unit": unit, "min": round(float(series.min()), 1),
                     "max": round(float(series.max()), 1),
                     "pct_in_plausible_range": round(float(series.between(low, high).mean() * 100), 2)})
    return pd.DataFrame(rows)


def _main() -> int:
    print("=" * 84)
    print("1. DCS parsing - source workbook re-read independently")
    print("=" * 84)
    dcs = audit_dcs_parsing()
    print(dcs.to_string(index=False))
    print(f"   -> {(dcs['status'] == 'MATCH').sum()}/{len(dcs)} exact matches")

    print("\n" + "=" * 84)
    print("2. Weather aggregation - recomputed from the daily series")
    print("=" * 84)
    weather = audit_weather_aggregation()
    print(weather.to_string(index=False))
    print(f"   -> {(weather['status'] == 'MATCH').sum()}/{len(weather)} exact matches")

    print("\n" + "=" * 84)
    print("3. Join integrity")
    print("=" * 84)
    for key, value in audit_join_integrity().items():
        print(f"   {key:<32} {value}")

    print("\n" + "=" * 84)
    print("4. Lag alignment")
    print("=" * 84)
    for key, value in audit_lag_alignment().items():
        print(f"   {key:<40} {value}")

    print("\n" + "=" * 84)
    print("5. Units and plausibility")
    print("=" * 84)
    print(audit_units().to_string(index=False))

    print("\n" + "=" * 84)
    print("6. Known climate events (end-to-end alignment)")
    print("=" * 84)
    events = audit_known_climate_events()
    correlation = events["correlation_all"].iloc[0]
    for year, label in [(2010, "Jan 2011 floods"), (1995, "drought"), (1988, "drought")]:
        if year in events.index:
            row = events.loc[year]
            print(f"   Maha {year}: rain anomaly {row['rain_anomaly']:+.2f}, "
                  f"yield anomaly {row['yield_anomaly']:+.2f}   ({label})")
    print(f"   national rain anomaly vs yield anomaly: r = {correlation:+.3f}")

    print("\n" + "=" * 84)
    print("7. Repeated (carried-forward) yield values")
    print("=" * 84)
    repeated = audit_repeated_values()
    print(f"   {len(repeated)} rows; {repeated['conflict_affected_district'].mean() * 100:.0f}% in "
          f"conflict-affected districts; years {int(repeated['year'].min())}-{int(repeated['year'].max())}")
    repeated.to_csv(resolve("tables") / "audit_repeated_values.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
