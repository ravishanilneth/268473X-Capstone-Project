"""Cleaning, weather aggregation, and integration into one district-season panel.

Deliberately scenario-agnostic. Both weather aggregation windows are computed
and kept side by side:

``*_season``
    The full cultivation window - what is knowable only after the season ends.
``*_cutoff``
    The window truncated at the mid-season cut-off - what is knowable at
    forecast time.

Choosing between them is what defines a prediction scenario, and that choice is
made explicitly elsewhere, not here. This module gives both to whichever
scenario is later built.

Run directly::

    python -m src.data.preprocessing
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, SEASONS, TARGET, resolve, season_window
from src.data.districts import CONFLICT_AFFECTED, DISTRICT_NAMES
from src.data.spatial import district_climate_profile
from src.features.weather import load_daily

# Physically impossible values, used to separate "recorded as zero" from
# "genuinely zero". A harvested paddy field cannot average 0 kg/ha.
IMPOSSIBLE_ZERO_COLUMNS = ("yield_kg_ha",)

WEATHER_AGGREGATIONS = {
    "rain_total": ("PRECTOTCORR", "sum"),
    "rain_days": ("PRECTOTCORR", lambda s: float((s >= 1.0).sum())),
    "temp_avg": ("T2M", "mean"),
    "temp_max": ("T2M_MAX", "max"),
    "temp_min": ("T2M_MIN", "min"),
    "humidity_avg": ("RH2M", "mean"),
}


def clean_dcs_panel(panel: pd.DataFrame, *, verbose: bool = True) -> pd.DataFrame:
    """Convert missing-coded-as-zero yields to NaN and flag what was changed.

    DCS records 21 district-seasons with a yield of exactly 0, all in
    conflict-affected Northern and Eastern districts between 1985 and 1994.
    Sixteen of them report a non-zero harvested extent alongside that zero,
    which is impossible: a field that was harvested cannot average 0 kg/ha.
    These are missing observations written as zero, and leaving them in would
    drag district means down by a wide margin and teach the model a false
    relationship.

    They are converted to NaN rather than dropped, so the rows remain visible
    in coverage reporting and the decision stays auditable.
    """
    cleaned = panel.copy()
    cleaned["yield_was_zero_coded"] = False

    for column in IMPOSSIBLE_ZERO_COLUMNS:
        mask = cleaned[column] == 0
        if verbose and mask.any():
            affected = cleaned.loc[mask, "district"].value_counts()
            print(
                f"  {column}: {int(mask.sum())} zero values -> NaN "
                f"(years {int(cleaned.loc[mask, 'year'].min())}-{int(cleaned.loc[mask, 'year'].max())}, "
                f"districts: {', '.join(affected.index)})"
            )
        cleaned.loc[mask, "yield_was_zero_coded"] = True
        cleaned.loc[mask, column] = np.nan

    cleaned["conflict_affected_district"] = cleaned["district"].isin(CONFLICT_AFFECTED)
    return flag_invalid_rows(cleaned, verbose=verbose)


def flag_invalid_rows(panel: pd.DataFrame, *, verbose: bool = True) -> pd.DataFrame:
    """Mark rows that are physically impossible or are not real measurements.

    This is deliberately narrow. It flags records that cannot be true, or that
    the source did not actually measure - not records that are merely extreme.
    An earlier experiment established that removing genuine outliers (Hambantota's
    high yields, post-war recovery in the north) *degrades* accuracy, because
    those are real agronomy. Three classes qualify:

    ``invalid_extent``
        Harvested extent exceeds sown extent, which is impossible - a field
        cannot be harvested twice over. Two rows, one of them Puttalam Maha
        1983 at 19,763 ha harvested against 10,559 sown, nearly double.

    ``carried_forward``
        The yield is identical to the previous season to the kilogram. Fifteen
        rows, 87% of them in conflict-affected districts between 1981 and 2009,
        where crop-cutting surveys could not be run and the previous estimate
        appears to have been repeated. These are not independent observations,
        and they flatter any persistence baseline, which predicts them exactly.

    ``negligible_extent``
        Fewer than 100 harvested hectares. A district average computed from 11
        hectares is not the same quantity as one computed from 60,000, and
        treating them as equivalent observations is not defensible.

    Rows are flagged rather than deleted here, so they stay visible in coverage
    reporting; the modelling frame excludes them.
    """
    flagged = panel.copy()
    ordered = flagged.sort_values(["district", "season", "year"])
    absent = pd.Series(False, index=flagged.index)

    def column(name: str) -> pd.Series:
        """The column if present, otherwise all-NaN - a check that cannot run
        is a check that flags nothing, not an error."""
        return flagged[name] if name in flagged.columns else pd.Series(np.nan, index=flagged.index)

    harvested, sown = column("harvested_area_ha"), column("sown_area_ha")

    invalid_extent = harvested.notna() & sown.notna() & (harvested > sown * 1.001)
    carried_forward = (
        ordered.groupby(["district", "season"], observed=True)[TARGET].diff().eq(0)
        .reindex(flagged.index, fill_value=False)
        if TARGET in flagged.columns else absent
    )
    negligible = harvested.notna() & (harvested < 100)

    flagged["invalid_extent"] = invalid_extent
    flagged["carried_forward"] = carried_forward
    flagged["negligible_extent"] = negligible
    flagged["invalid_row"] = invalid_extent | carried_forward | negligible

    if verbose and flagged["invalid_row"].any():
        print(f"  invalid rows flagged: {int(flagged['invalid_row'].sum())} "
              f"(impossible extent {int(invalid_extent.sum())}, "
              f"carried forward {int(carried_forward.sum())}, "
              f"negligible extent {int(negligible.sum())}) — excluded from modelling, "
              f"retained in coverage reporting")
    return flagged


def aggregate_weather(daily: pd.DataFrame, *, verbose: bool = True) -> pd.DataFrame:
    """Daily district weather -> season-level features, for both windows.

    Returns one row per district x year x season, with each feature present
    twice: ``<name>_season`` over the full cultivation window and
    ``<name>_cutoff`` over the window truncated at the mid-season cut-off.
    """
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])

    first_year = CFG["period"]["first_year"] - 1   # one extra year for lag features
    last_year = CFG["period"]["last_year"]

    records: list[dict] = []
    for season in SEASONS:
        for year in range(first_year, last_year + 1):
            full_start, full_end = season_window(season, year)
            _, cutoff_end = season_window(season, year, to_cutoff=True)

            window = daily[(daily["date"] >= pd.Timestamp(full_start)) & (daily["date"] <= pd.Timestamp(full_end))]
            if window.empty:
                continue

            for suffix, end in (("_season", full_end), ("_cutoff", cutoff_end)):
                subset = window[window["date"] <= pd.Timestamp(end)]
                if subset.empty:
                    continue
                grouped = subset.groupby("district")
                frame = pd.DataFrame(index=grouped.size().index)
                for name, (column, how) in WEATHER_AGGREGATIONS.items():
                    frame[name + suffix] = grouped[column].agg(how)
                frame["n_days" + suffix] = grouped.size()

                for district, row in frame.iterrows():
                    records.append({"district": district, "year": year, "season": season, **row.to_dict()})

    combined = pd.DataFrame.from_records(records)
    aggregated = combined.groupby(["district", "year", "season"], as_index=False).first()

    if verbose:
        print(f"  aggregated {len(aggregated):,d} district-season weather rows "
              f"({aggregated['year'].min()}-{aggregated['year'].max()})")
    return aggregated


def build_integrated_dataset(*, verbose: bool = True) -> pd.DataFrame:
    """Join cleaned DCS statistics to season-level weather.

    Deliberately an inner join on the modelling period: a row without weather
    cannot be modelled, and a weather row without an observed season is not an
    observation. Both losses are reported rather than absorbed silently.
    """
    panel = pd.read_csv(resolve("interim") / "dcs_panel.csv")

    # Rainfall comes from CHIRPS, temperature and humidity from NASA POWER.
    # Using ``load_daily`` here rather than reading weather_daily.csv directly
    # keeps a single rainfall series across the whole project - otherwise the
    # panel's rain columns would be POWER's while the enriched features were
    # CHIRPS's, and two different rainfall values would be in circulation.
    # See docs/DECISIONS.md D-16 for why CHIRPS is used for rainfall.
    daily = load_daily("chirps")

    if verbose:
        print("Cleaning DCS panel:")
    cleaned = clean_dcs_panel(panel, verbose=verbose)

    if verbose:
        print("Aggregating weather:")
    weather = aggregate_weather(daily, verbose=verbose)

    if verbose:
        print("Attaching official climatic zones:")
    climate = district_climate_profile().drop(columns=["zone_points_matched"])
    if verbose:
        counts = climate["climate_zone"].value_counts().to_dict()
        print(f"  {counts} (Dept. of Agriculture agro-ecological regions)")

    merged = cleaned.merge(weather, on=["district", "year", "season"], how="inner")
    merged = merged.merge(climate, on="district", how="left", validate="many_to_one")
    merged = merged[
        (merged["year"] >= CFG["period"]["first_year"] - 1)
        & (merged["year"] <= CFG["period"]["last_year"])
    ]
    merged = merged.sort_values(["district", "season", "year"]).reset_index(drop=True)

    if verbose:
        dcs_only = len(cleaned) - len(merged)
        print(f"  merged: {len(merged):,d} rows "
              f"({dcs_only:,d} DCS rows dropped - outside the weather period or unmatched)")

    output = resolve("interim") / "integrated_panel.csv"
    merged.to_csv(output, index=False)
    if verbose:
        print(f"  written -> {output}")
    return merged


def coverage_report(panel: pd.DataFrame) -> pd.DataFrame:
    """Observed vs expected district-seasons, per district."""
    years = panel["year"].nunique()
    rows = []
    for district in DISTRICT_NAMES:
        subset = panel[panel["district"] == district]
        rows.append(
            {
                "district": district,
                "conflict_affected": district in CONFLICT_AFFECTED,
                "rows": len(subset),
                "expected": years * len(SEASONS),
                "yield_present": int(subset["yield_kg_ha"].notna().sum()),
                "yield_pct": round(100 * subset["yield_kg_ha"].notna().mean(), 1) if len(subset) else 0.0,
                "first_year": int(subset["year"].min()) if len(subset) else None,
                "last_year": int(subset["year"].max()) if len(subset) else None,
            }
        )
    return pd.DataFrame(rows).sort_values("yield_pct")


def _main() -> int:
    panel = build_integrated_dataset()

    report = coverage_report(panel)
    output = resolve("tables") / "panel_coverage.csv"
    report.to_csv(output, index=False)

    print(f"\nCoverage report -> {output}")
    print(report.to_string(index=False))

    modellable = panel["yield_kg_ha"].notna().sum()
    print(f"\nIntegrated panel: {len(panel):,d} rows, "
          f"{modellable:,d} with an observed yield ({modellable / len(panel):.1%})")
    print(f"Period {int(panel['year'].min())}-{int(panel['year'].max())}, "
          f"{panel['district'].nunique()} districts, {panel['season'].nunique()} seasons")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
