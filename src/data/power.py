"""Acquisition of the two raw sources: NASA POWER weather and DCS paddy tables.

The NASA POWER client is the only network code in the project. It is cached and
resumable by design: each MERRA-2 grid cell's full daily series is written once
to ``data/raw/power/cell_{lat}_{lon}.csv`` and never re-requested. A clean clone
therefore reproduces every downstream number without touching the network,
which is what makes the reproducibility checklist truthful.

Requests are keyed by *grid cell*, not by district, for two reasons. It is the
finest meaningful unit - POWER cannot resolve anything finer - and it deduplicates: 25
districts overlap only 28 distinct cells, so neighbouring districts share
downloads instead of repeating them. Each district's daily series is then the
area-weighted mean of its overlapping cells (see :mod:`src.spatial`).

Run directly::

    python -m src.data.power power     # fill the cell cache, build district series
"""

from __future__ import annotations

import datetime as dt
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from src.config import CFG, resolve
from src.data.spatial import Cell, all_required_cells, district_cell_weights

# NASA POWER writes this in place of missing observations.
POWER_FILL_VALUE = -999.0
_HEADER_SENTINEL = "-END HEADER-"

WEATHER_VARIABLES: tuple[str, ...] = tuple(CFG["power_api"]["parameters"])


class PowerAPIError(RuntimeError):
    """The POWER API could not be read after the configured number of retries."""


def _cell_cache_path(cell: Cell) -> Path:
    latitude, longitude = cell
    return resolve("raw_power") / f"cell_{latitude:g}_{longitude:g}.csv"


def _request_power_csv(cell: Cell, start: dt.date, end: dt.date) -> str:
    """GET one grid cell's daily series, retrying with linear backoff."""
    api = CFG["power_api"]
    latitude, longitude = cell
    params = {
        "parameters": ",".join(api["parameters"]),
        "community": api["community"],
        "latitude": latitude,
        "longitude": longitude,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "CSV",
    }

    last_error: Exception | None = None
    for attempt in range(1, api["retries"] + 1):
        try:
            response = requests.get(api["base_url"], params=params, timeout=api["request_timeout_s"])
            response.raise_for_status()
            if _HEADER_SENTINEL not in response.text:
                raise PowerAPIError(
                    f"cell {cell}: response missing {_HEADER_SENTINEL!r} "
                    f"(first 200 chars: {response.text[:200]!r})"
                )
            return response.text
        except (requests.RequestException, PowerAPIError) as exc:
            last_error = exc
            if attempt < api["retries"]:
                time.sleep(api["sleep_between_requests_s"] * attempt)

    raise PowerAPIError(f"cell {cell}: failed after {api['retries']} attempts") from last_error


def _parse_power_csv(raw_text: str, label: str) -> pd.DataFrame:
    """Turn a POWER CSV response into a tidy daily frame indexed by date.

    The response begins with a variable-length metadata preamble terminated by
    ``-END HEADER-``; everything after it is ordinary CSV. The daily endpoint
    dates rows as ``YEAR,DOY`` (day of year), though ``YEAR,MO,DY`` is also
    accepted here so a future API change does not silently break the pipeline.
    Sentinel values become NaN at this boundary, so no downstream code ever
    sees -999.
    """
    _, _, body = raw_text.partition(_HEADER_SENTINEL)
    frame = pd.read_csv(io.StringIO(body.lstrip("\r\n")))
    columns = set(frame.columns)

    if {"YEAR", "DOY"} <= columns:
        frame["date"] = pd.to_datetime(frame["YEAR"] * 1000 + frame["DOY"], format="%Y%j")
        frame = frame.drop(columns=["YEAR", "DOY"])
    elif {"YEAR", "MO", "DY"} <= columns:
        frame["date"] = pd.to_datetime(
            dict(year=frame["YEAR"], month=frame["MO"], day=frame["DY"]), errors="raise"
        )
        frame = frame.drop(columns=["YEAR", "MO", "DY"])
    else:
        raise PowerAPIError(f"{label}: POWER response has no recognised date columns; got {sorted(columns)}")

    frame = frame.replace(POWER_FILL_VALUE, pd.NA)
    ordered = ["date"] + [c for c in frame.columns if c != "date"]
    return frame[ordered].sort_values("date").reset_index(drop=True)


def fetch_cell_weather(cell: Cell, *, force: bool = False) -> pd.DataFrame:
    """One grid cell's full daily series, downloading only if not cached."""
    cache_path = _cell_cache_path(cell)
    if cache_path.exists() and not force:
        return pd.read_csv(cache_path, parse_dates=["date"])

    start = dt.date.fromisoformat(CFG["period"]["power_first_date"])
    end = dt.date.today() - dt.timedelta(days=7)  # POWER lags near-real-time slightly

    frame = _parse_power_csv(_request_power_csv(cell, start, end), f"cell {cell}")
    frame.to_csv(cache_path, index=False)
    return frame


def fetch_all_cells(*, force: bool = False, verbose: bool = True) -> dict[Cell, pd.DataFrame]:
    """Populate the cache for every grid cell overlapping any district."""
    api = CFG["power_api"]
    cells = all_required_cells()
    series: dict[Cell, pd.DataFrame] = {}

    for index, cell in enumerate(cells, start=1):
        cached = _cell_cache_path(cell).exists() and not force
        series[cell] = fetch_cell_weather(cell, force=force)

        if verbose:
            state = "cached" if cached else "downloaded"
            print(f"[{index:2d}/{len(cells)}] cell ({cell[0]:g}, {cell[1]:g}) {state:<10} {len(series[cell]):>6,d} days")

        if not cached and index < len(cells):
            time.sleep(api["sleep_between_requests_s"])

    return series


def build_district_weather(*, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Area-weighted daily weather per district, written to ``data/interim``.

    Each district's value on a given day is the mean of its overlapping cells,
    weighted by the share of the district each cell covers.
    """
    cell_series = fetch_all_cells(force=force, verbose=verbose)
    weights = district_cell_weights()

    frames: list[pd.DataFrame] = []
    for district, mapping in weights.items():
        accumulated = None
        for cell, weight in mapping.items():
            contribution = cell_series[cell].set_index("date")[list(WEATHER_VARIABLES)] * weight
            accumulated = contribution if accumulated is None else accumulated.add(contribution)

        frame = accumulated.reset_index()
        frame.insert(0, "district", district)
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True).sort_values(["district", "date"])
    output = resolve("interim") / "weather_daily.csv"
    combined.to_csv(output, index=False)

    if verbose:
        print(f"\nDistrict weather written to {output}")
        print(f"  {combined['district'].nunique()} districts x {len(combined) // combined['district'].nunique():,d} days")
    return combined.reset_index(drop=True)


def weather_coverage_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-district completeness of the weather series.

    Reported rather than assumed - an unnoticed gap becomes a silently wrong
    seasonal aggregate.
    """
    rows = []
    for district, group in frame.groupby("district", sort=True):
        expected = (group["date"].max() - group["date"].min()).days + 1
        row = {
            "district": district,
            "first_date": group["date"].min().date(),
            "last_date": group["date"].max().date(),
            "days_present": len(group),
            "days_expected": expected,
            "missing_dates": expected - len(group),
        }
        for column in WEATHER_VARIABLES:
            row[f"null_{column}"] = int(group[column].isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _main(argv: list[str]) -> int:
    if not argv or argv[0] != "power":
        print(__doc__)
        return 1

    frame = build_district_weather()
    report = weather_coverage_report(frame)
    output = resolve("tables") / "weather_coverage.csv"
    report.to_csv(output, index=False)
    print(f"Coverage report written to {output}")

    problems = report[(report["missing_dates"] != 0) | (report.filter(like="null_").sum(axis=1) != 0)]
    if problems.empty:
        print("All districts: complete series, no missing dates, no null values.")
    else:
        print("Districts with gaps:")
        print(problems.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
