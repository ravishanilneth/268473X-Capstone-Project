"""Download and normalise the DCS district-level paddy statistics.

Eight URLs on the DCS paddy statistics portal return ``.xlsx`` files directly
(the page *is* the file - there is no HTML table and no separate download link),
covering the full cross-product of four variables and two seasons for
1979-2025::

    average yield | sown extent | harvested extent | production   x   Maha | Yala

Layout hazards these files actually contain
-------------------------------------------
Two different sheet layouts
    Yield, sown extent and harvested extent use a two-row header: a year row
    where each year spans four columns, over a sub-header row splitting the
    year into ``Major | Minor | Rainfed | Total`` irrigation schemes.
    Production uses a flat one-column-per-year layout with a single header row
    and no irrigation split.

Rows that are not districts
    ``SRI LANKA`` (national total), and the irrigation schemes ``UDAWALAWE``
    and ``MAHAWELI 'H'``, are interleaved with the 25 real districts. They are
    dropped explicitly by name rather than by position, and anything else
    unrecognised raises.

A typo in the source data
    The Yala production sheet labels its 1980 column ``198``. Year labels are
    therefore validated for a strictly consecutive sequence and repaired from
    column position when they are not, with the repair reported rather than
    applied silently.

Missing values
    Written as ``-``. Converted to NaN at parse time.

The irrigation breakdown is a bonus: ``major_irrigation_share`` can be computed
per district *per season-year* from the extent columns, rather than held fixed
at one reference year as originally planned.

Run directly::

    python -m src.data.dcs                # download, parse, write data/interim
"""

from __future__ import annotations

import io
import time
import warnings

import pandas as pd
import requests

from src.config import CFG, resolve
from src.data.districts import DISTRICT_NAMES, UnknownDistrictError, standardize_district_name

BASE_URL = "https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics/"

# variable -> season -> URL slug. The slug misspelling of "Yield" is the
# portal's own; it is not a typo here.
SOURCES: dict[str, dict[str, str]] = {
    "yield_kg_ha": {
        "Maha": "Average_Yeild-Maha_Season-1979-2025",
        "Yala": "Average_Yeild-Yala_Season-1979-2025",
    },
    "sown_area_ha": {
        "Maha": "Sown_Extent-Maha_Seasons-1979-2025",
        "Yala": "Sown_Extent-Yala_Seasons-1979-2025",
    },
    "harvested_area_ha": {
        "Maha": "Harvested_Extent-Maha_Seasons-1979-2025",
        "Yala": "Harvested_Extent-Yala_Seasons-1979-2025",
    },
    "production_000mt": {
        "Maha": "Production-Maha_Season-1979-2025",
        "Yala": "Production-Yala_Season-1979-2025",
    },
}

# Variables the pipeline can proceed without. The Maha production URL on the
# DCS portal returns an empty response - a broken link at source, not a
# transient failure - so production is collected opportunistically and is NOT a
# model feature. See docs/DECISIONS.md D-06.
OPTIONAL_VARIABLES = frozenset({"production_000mt"})

IRRIGATION_SCHEMES = ("Major", "Minor", "Rainfed", "Total")

# Present in the district column but not districts: the national total, two
# named irrigation schemes DCS reports alongside districts, and a cultivation
# category. Listed explicitly so that anything *else* unrecognised still raises.
NON_DISTRICT_ROWS = {
    "SRI LANKA",
    "SRILANKA",
    "UDAWALAWE",
    "MAHAWELI 'H'",
    "MAHAWELI H",
    "TOTAL",
    "HIGHLAND PADDY",
    "LOWLAND PADDY",
    "ALL ISLAND",
}

MISSING_TOKENS = {"-", "", "..", "...", "n.a.", "na", "N/A"}


class DCSParseError(RuntimeError):
    """A DCS sheet did not match either known layout."""


def _cache_path(variable: str, season: str):
    return resolve("raw_dcs") / f"{variable}_{season}.xlsx"


def download(variable: str, season: str, *, force: bool = False,
             offline: bool = False) -> bytes:
    """Fetch one DCS workbook, caching it verbatim under ``data/raw/dcs``.

    ``offline=True`` never touches the network: a workbook that is not already
    cached raises :class:`DCSParseError` instead of being downloaded. A
    reproduction run uses this, so that it rebuilds from exactly the committed
    raw files rather than from whatever the portal serves on the day - the
    portal has, for example, started serving the Maha production sheet that was
    unavailable when the committed results were produced (D-06).
    """
    path = _cache_path(variable, season)
    if path.exists() and not force:
        return path.read_bytes()
    if offline:
        raise DCSParseError(f"{variable}/{season}: not in the raw cache and offline=True")

    url = BASE_URL + SOURCES[variable][season]
    retries = CFG["power_api"]["retries"]
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            # The portal intermittently returns an empty 200; treat as failure.
            if not response.content[:2] == b"PK":
                raise DCSParseError(
                    f"{variable}/{season}: expected an xlsx (PK header), got "
                    f"{len(response.content)} bytes starting {response.content[:16]!r}"
                )
            path.write_bytes(response.content)
            return response.content
        except (requests.RequestException, DCSParseError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)

    raise DCSParseError(f"{variable}/{season}: download failed after {retries} attempts") from last_error


def _to_number(value) -> float:
    """DCS cell -> float, with ``-`` and friends becoming NaN."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().replace(",", "")
    if text in MISSING_TOKENS:
        return float("nan")
    text = text.rstrip("*abcdefgh() ")  # footnote markers
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _normalise_year(label, season: str) -> int | None:
    """Year label -> the integer year that labels the season.

    A Maha season spans a year boundary and is labelled ``1978/1979`` by DCS;
    it is stored here as 1978, matching ``season_window("Maha", 1978)``.

    >>> _normalise_year("1978/1979", "Maha")
    1978
    >>> _normalise_year(1979, "Yala")
    1979
    """
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return None

    text = str(label).strip()
    if "/" in text:
        text = text.split("/")[0].strip()
    text = "".join(ch for ch in text if ch.isdigit())
    if len(text) != 4:
        return None
    return int(text)


def _locate_header(sheet: pd.DataFrame) -> tuple[int, int]:
    """Find the (row, column) of the ``District`` header cell."""
    for row in range(min(12, len(sheet))):
        for column in range(min(4, sheet.shape[1])):
            value = sheet.iat[row, column]
            if isinstance(value, str) and value.strip().upper().startswith("DISTRICT"):
                return row, column
    raise DCSParseError("no 'District' header cell found in the first rows/columns")


def _repair_year_sequence(years: list[int | None], label: str) -> list[int | None]:
    """Force a strictly consecutive year sequence, reporting any repair.

    Guards the known ``198`` typo in the Yala production sheet without
    hard-coding that one case.
    """
    known = [(index, year) for index, year in enumerate(years) if year is not None]
    if not known:
        raise DCSParseError(f"{label}: no parseable year labels")

    anchor_index, anchor_year = known[len(known) // 2]
    expected = [anchor_year + (index - anchor_index) for index in range(len(years))]

    repairs = [
        (index, years[index], expected[index])
        for index in range(len(years))
        if years[index] is not None and years[index] != expected[index]
    ]
    if repairs:
        detail = ", ".join(f"col {i}: {got!r} -> {want}" for i, got, want in repairs[:5])
        warnings.warn(f"{label}: repaired non-consecutive year labels ({detail})", stacklevel=2)
    return expected


def parse_sheet(content: bytes, variable: str, season: str) -> pd.DataFrame:
    """Parse one DCS workbook into long form.

    Returns columns ``district, year, season, variable, scheme, value``, where
    ``scheme`` is one of Major/Minor/Rainfed/Total (always ``Total`` for the
    production sheets, which carry no irrigation split).
    """
    sheet = pd.ExcelFile(io.BytesIO(content)).parse(0, header=None)
    header_row, district_column = _locate_header(sheet)
    label = f"{variable}/{season}"

    # Grouped layout iff the row below the year row names irrigation schemes.
    below = [str(v).strip().title() for v in sheet.iloc[header_row + 1].tolist() if isinstance(v, str)]
    grouped = any(scheme in below for scheme in IRRIGATION_SCHEMES)
    group_width = len(IRRIGATION_SCHEMES) if grouped else 1
    first_data_row = header_row + 2 if grouped else header_row + 1

    data_columns = list(range(district_column + 1, sheet.shape[1]))
    year_starts = data_columns[::group_width]
    years = _repair_year_sequence(
        [_normalise_year(sheet.iat[header_row, column], season) for column in year_starts], label
    )

    records: list[dict] = []
    unknown: list[str] = []

    for row in range(first_data_row, len(sheet)):
        raw_name = sheet.iat[row, district_column]
        if raw_name is None or (isinstance(raw_name, float) and pd.isna(raw_name)):
            continue
        cleaned = str(raw_name).strip()
        if not cleaned or cleaned.upper().replace(" ", "") in {
            n.replace(" ", "") for n in NON_DISTRICT_ROWS
        }:
            continue

        try:
            district = standardize_district_name(cleaned)
        except UnknownDistrictError:
            unknown.append(cleaned)
            continue

        for year, start in zip(years, year_starts):
            if year is None:
                continue
            for offset, scheme in enumerate(IRRIGATION_SCHEMES[:group_width] if grouped else ("Total",)):
                column = start + offset
                if column >= sheet.shape[1]:
                    continue
                records.append(
                    {
                        "district": district,
                        "year": year,
                        "season": season,
                        "variable": variable,
                        "scheme": scheme,
                        "value": _to_number(sheet.iat[row, column]),
                    }
                )

    if unknown:
        raise DCSParseError(
            f"{label}: unrecognised row labels {sorted(set(unknown))}. Either add an "
            f"alias in src/districts.py or add them to NON_DISTRICT_ROWS in src/dcs.py."
        )

    frame = pd.DataFrame.from_records(records)
    found = set(frame["district"])
    if found != set(DISTRICT_NAMES):
        raise DCSParseError(f"{label}: expected 25 districts, missing {sorted(set(DISTRICT_NAMES) - found)}")
    return frame


def collect_all(*, force: bool = False, offline: bool = False,
                verbose: bool = True) -> pd.DataFrame:
    """Download and parse all eight workbooks into one long frame.

    With ``offline=True`` only cached workbooks are read (see :func:`download`).
    """
    frames = []
    for variable, seasons in SOURCES.items():
        for season in seasons:
            try:
                content = download(variable, season, force=force, offline=offline)
                frame = parse_sheet(content, variable, season)
            except DCSParseError:
                if variable not in OPTIONAL_VARIABLES:
                    raise
                if verbose:
                    reason = "not in the raw cache" if offline else "UNAVAILABLE at source"
                    print(f"  {variable:<18} {season:<5} {reason} - skipped (see D-06)")
                continue

            frames.append(frame)
            if verbose:
                total = frame[frame["scheme"] == "Total"]
                print(
                    f"  {variable:<18} {season:<5} "
                    f"{frame['year'].min()}-{frame['year'].max()}  "
                    f"{len(total):>5,d} district-seasons  "
                    f"{total['value'].notna().mean():>6.1%} populated"
                )
    return pd.concat(frames, ignore_index=True)


def build_panel(long_frame: pd.DataFrame) -> pd.DataFrame:
    """Long form -> the district x season x year panel.

    Emits the four headline variables plus ``major_irrigation_share``, computed
    per season-year from the sown-extent irrigation split rather than held
    fixed at a single reference year.
    """
    totals = long_frame[long_frame["scheme"] == "Total"]
    panel = totals.pivot_table(
        index=["district", "year", "season"], columns="variable", values="value", aggfunc="first"
    ).reset_index()
    panel.columns.name = None

    extent = long_frame[(long_frame["variable"] == "sown_area_ha") & (long_frame["scheme"] != "Total")]
    if not extent.empty:
        by_scheme = extent.pivot_table(
            index=["district", "year", "season"], columns="scheme", values="value", aggfunc="first"
        )
        denominator = by_scheme[list(IRRIGATION_SCHEMES[:3])].sum(axis=1, min_count=1)
        share = (by_scheme["Major"] / denominator).rename("major_irrigation_share")
        panel = panel.merge(share.reset_index(), on=["district", "year", "season"], how="left")

    ordered = ["district", "year", "season", "yield_kg_ha", "sown_area_ha",
               "harvested_area_ha", "production_000mt", "major_irrigation_share"]
    panel = panel[[c for c in ordered if c in panel.columns]]
    return panel.sort_values(["district", "year", "season"]).reset_index(drop=True)


def _main() -> int:
    print("Downloading and parsing DCS paddy statistics...")
    long_frame = collect_all()

    long_path = resolve("interim") / "dcs_long.csv"
    long_frame.to_csv(long_path, index=False)

    panel = build_panel(long_frame)
    panel_path = resolve("interim") / "dcs_panel.csv"
    panel.to_csv(panel_path, index=False)

    print(f"\nLong form  -> {long_path}  ({len(long_frame):,d} rows)")
    print(f"Panel      -> {panel_path}  ({len(panel):,d} rows)")
    print(f"\nYears {panel['year'].min()}-{panel['year'].max()}, "
          f"{panel['district'].nunique()} districts, {panel['season'].nunique()} seasons")
    print("\nCompleteness by column:")
    for column in panel.columns:
        if panel[column].dtype.kind in "fi" and column != "year":
            print(f"  {column:<24} {panel[column].notna().mean():>6.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
