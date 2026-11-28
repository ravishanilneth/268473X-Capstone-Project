"""The NINO3.4 sea-surface temperature anomaly: El Nino and La Nina state.

Why a third data source
-----------------------
D-26 established that weather's effect on this forecast is concentrated in the
tails, and that the tail effects which clear significance all sit in the
**ripening quarter** - the second half of the season, which falls *after* the
forecast cut-off. D-17 reached the same place from a different direction. So
local weather cannot be the route to a better forecast: by the time the
decisive rain falls, the forecast has already been issued.

ENSO is the only serious candidate for seeing that quarter in advance, because
it is the one climate signal over Sri Lanka with multi-month persistence. The
mechanism is documented rather than speculative: El Nino brings a wetter
October-December and a **drier January-March** to Sri Lanka, and a drier
ripening quarter is the benign direction of the very relationship D-17 found to
be harmful when wet. Zubair (2002), *International Journal of Climatology*,
reports Maha production rising in 10 of 15 El Nino seasons and Yala falling in
10 of 14, with October-December NINO3.4 significant at 5%.

Whether that survives contact with this dataset is a separate question, and it
is pre-registered in docs/DECISIONS.md D-29 rather than decided here.

Source and shape
----------------
NOAA Physical Sciences Laboratory publishes the monthly NINO3.4 anomaly as a
fixed-layout text file: a header line carrying the year range, one row per year
with twelve monthly values, then a handful of trailer lines naming the region
and the SST product. Missing months carry ``-99.99``.

The file is **rewritten in place every month**, so two runs weeks apart see
different content. That is why the raw bytes are cached and the download date
recorded - the same reproducibility concern the CHIRPS loader has, made sharper
by the file having no date parameters at all.

Season windows
--------------
``ENSO_WINDOWS`` is declared as data rather than built in code, so a single
generic test can assert that no forecast-legal window reaches past its season's
cut-off - including windows added later. Every ``x_`` window is anchored on the
**cut-off** rather than on the season start. Naming them by month-from-start,
as the rainfall bins are, would make one name legal for Yala and illegal for
Maha, because the cut-off sits at a different point in each season. That is the
class of mistake that produced D-18.

Run directly::

    python -m src.data.enso
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
import requests

from src.config import CFG, resolve, season_window

warnings.filterwarnings("ignore")

NINA34_URL = "https://psl.noaa.gov/data/correlation/nina34.anom.data"

# PSL's no-data marker. Treated the way NASA POWER's -999 is: converted at the
# parse boundary so nothing downstream ever sees a sentinel as a temperature.
MISSING_BELOW = -90.0

# NINO3.4 anomalies have never exceeded roughly 3 degrees. Anything beyond this
# means the file's layout has changed upstream, which should raise rather than
# quietly enter the model.
PLAUSIBLE_ABS_MAX = 6.0

# Conventional ONI thresholds. Used only for reporting and for the analogue-year
# analysis - never as a model feature, since a string column would crash the
# median imputer in models.build_preprocessor.
ELNINO_THRESHOLD, LANINA_THRESHOLD = 0.5, -0.5
STRONG_THRESHOLD = 1.5

REQUEST_TIMEOUT_S = 60
RETRIES = 3

# How far the source is allowed to lag before a cached copy is considered stale.
# PSL publishes a month or so behind, so two months is current, not old.
STALE_AFTER_MONTHS = 2


class EnsoError(RuntimeError):
    """The NINO3.4 series could not be fetched, or is not in the expected shape."""


# --------------------------------------------------------------------------- #
# Season windows
# --------------------------------------------------------------------------- #
#
# Each entry maps a feature name to the months it averages, as
# ``(year_offset, month)`` pairs relative to the season's label year. Maha Y
# runs Oct Y to Mar Y+1 with a 31 December cut-off; Yala Y runs Apr to Sep Y
# with a 31 July cut-off.
#
# ``x_`` windows end on or before the cut-off and are forecast-legal.
# ``xs_`` windows extend past it and exist only to quantify what a perfect
# foreknowledge of ENSO would be worth - the oracle bound, never a feature.
ENSO_WINDOWS: dict[str, dict[str, list[tuple[int, int]]]] = {
    "Maha": {
        "x_enso_cut1": [(0, 12)],
        # Oct-Nov-Dec of the label year: exactly the window Zubair reports as
        # significant against the Maha production anomaly. The primary feature.
        "x_enso_cut3": [(0, 10), (0, 11), (0, 12)],
        "x_enso_cut6": [(0, m) for m in range(7, 13)],
        # Sep-Nov: the same idea as cut3 but one month back, so a result that
        # depends on December's value being published on 31 December can be
        # distinguished from one that does not.
        "x_enso_lag1": [(0, 9), (0, 10), (0, 11)],
        # Entirely before the season opens, for the pre-season regime.
        "x_enso_pre3": [(0, 7), (0, 8), (0, 9)],
        # The previous event's peak. ENSO peaks in boreal winter, so this is
        # the physically meaningful state variable for the preceding event.
        "x_enso_prev_djf": [(-1, 12), (0, 1), (0, 2)],
        # Jan-Mar of the FOLLOWING year: the ripening quarter itself. Illegal
        # as a feature; this is the period whose outcome is being predicted.
        "xs_enso_rest": [(1, 1), (1, 2), (1, 3)],
        "xs_enso_season": [(0, 10), (0, 11), (0, 12), (1, 1), (1, 2), (1, 3)],
    },
    "Yala": {
        "x_enso_cut1": [(0, 7)],
        "x_enso_cut3": [(0, 5), (0, 6), (0, 7)],
        "x_enso_cut6": [(0, m) for m in range(2, 8)],
        "x_enso_lag1": [(0, 4), (0, 5), (0, 6)],
        "x_enso_pre3": [(0, 1), (0, 2), (0, 3)],
        "x_enso_prev_djf": [(-1, 12), (0, 1), (0, 2)],
        "xs_enso_rest": [(0, 8), (0, 9)],
        "xs_enso_season": [(0, m) for m in range(4, 10)],
    },
}


# --------------------------------------------------------------------------- #
# Fetch and parse
# --------------------------------------------------------------------------- #

def parse_nina34(text: str) -> pd.DataFrame:
    """Parse the PSL fixed-layout file into a tidy monthly series.

    Deliberately not ``pd.read_fwf``. The header and the trailer lines have a
    different shape from the data rows, and a width-based reader would turn
    them into rows carrying plausible-looking numbers. Instead the header's
    year range says exactly how many data rows to take, and everything after
    that count is discarded by construction - which is also why the trailing
    ``-99.99`` line is harmless.

    Structure is validated rather than assumed, in the style of
    ``src/dcs.py::_repair_year_sequence``: a row with the wrong field count, or
    a year that is not the next one in sequence, raises rather than silently
    shifting the whole series by one position.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise EnsoError("empty response from the NINO3.4 endpoint")

    header = lines[0].split()
    if len(header) < 2:
        raise EnsoError(f"expected a year range on line 1, got {lines[0]!r}")
    try:
        first_year, last_year = int(header[0]), int(header[1])
    except ValueError as error:
        raise EnsoError(f"unparseable year range {lines[0]!r}") from error

    expected_rows = last_year - first_year + 1
    if not 1 <= expected_rows <= 300:
        raise EnsoError(f"implausible year range {first_year}-{last_year}")
    if len(lines) < 1 + expected_rows:
        raise EnsoError(
            f"header promises {expected_rows} years but only "
            f"{len(lines) - 1} data lines follow")

    records = []
    for offset, line in enumerate(lines[1:1 + expected_rows]):
        tokens = line.split()
        if len(tokens) != 13:
            raise EnsoError(
                f"row {offset} (year {first_year + offset}): expected 13 fields, "
                f"got {len(tokens)} - the file layout has changed")
        year = int(tokens[0])
        if year != first_year + offset:
            raise EnsoError(
                f"row {offset}: expected year {first_year + offset}, found {year} - "
                "the series is not consecutive and would be misaligned")

        for month, token in enumerate(tokens[1:], start=1):
            value = float(token)
            # Sentinel first: the plausibility check below would otherwise
            # trip on -99.99 and reject a perfectly normal missing month.
            if value <= MISSING_BELOW:
                value = np.nan
            elif abs(value) > PLAUSIBLE_ABS_MAX:
                raise EnsoError(
                    f"{year}-{month:02d}: anomaly {value} exceeds anything ever "
                    "observed; the file is not what this parser expects")
            records.append({"year": year, "month": month,
                            "date": pd.Timestamp(year, month, 1),
                            "nino34_anom": value})

    frame = pd.DataFrame.from_records(records)
    observed = frame["nino34_anom"].notna().sum()
    if observed < 600:
        raise EnsoError(f"only {observed} observed months; expected several hundred")
    return frame


def _cache_path():
    return resolve("raw_enso") / "nina34.anom.data"


def fetch(*, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Return the monthly NINO3.4 series, downloading only when necessary.

    "Incremental" means something different here than it does for CHIRPS. The
    endpoint takes no date parameters and serves the whole 1948-present series
    as a single small file, so there is no tail to request: the only saving
    available is skipping the download when the cached copy is already current.
    This is stated explicitly rather than presented as chunking.
    """
    path = _cache_path()
    if path.exists() and not force:
        cached = parse_nina34(path.read_text(encoding="utf-8"))
        latest = cached.dropna(subset=["nino34_anom"])["date"].max()
        cutoff = pd.Timestamp.today().normalize() - pd.DateOffset(months=STALE_AFTER_MONTHS)
        if latest >= cutoff:
            if verbose:
                print(f"  cached NINO3.4 is current to {latest:%Y-%m}")
            return cached
        if verbose:
            print(f"  cached NINO3.4 ends {latest:%Y-%m}; refreshing")

    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            response = requests.get(NINA34_URL, timeout=REQUEST_TIMEOUT_S)
            response.raise_for_status()
            # Parse before writing: a bad download must never overwrite a good
            # cache, which is the failure mode the DCS loader guards with its
            # zip-magic check.
            frame = parse_nina34(response.text)
            path.write_text(response.text, encoding="utf-8")
            if verbose:
                observed = frame.dropna(subset=["nino34_anom"])
                print(f"  fetched NINO3.4 {observed['date'].min():%Y-%m} to "
                      f"{observed['date'].max():%Y-%m} "
                      f"({len(observed):,d} months) -> {path.name}")
            return frame
        except (requests.RequestException, EnsoError) as error:
            last_error = error
            if attempt < RETRIES - 1:
                time.sleep(5 * (attempt + 1))

    if path.exists():
        if verbose:
            print(f"  download failed ({last_error}); using the cached copy")
        return parse_nina34(path.read_text(encoding="utf-8"))
    raise EnsoError(f"could not fetch {NINA34_URL}: {last_error}")


# --------------------------------------------------------------------------- #
# Season aggregation
# --------------------------------------------------------------------------- #

def _window_mean(monthly: dict[tuple[int, int], float], year: int,
                 months: list[tuple[int, int]]) -> float:
    """Mean anomaly over a window, or NaN if any month of it is missing.

    All-or-nothing on purpose. A three-month mean computed from one month looks
    exactly as confident as one computed from three, and the 2026 tail of the
    source file - where the live forecast reads - is precisely where partial
    windows would arise.
    """
    values = [monthly.get((year + offset, month)) for offset, month in months]
    if any(value is None or not np.isfinite(value) for value in values):
        return float("nan")
    return float(np.mean(values))


def classify(anomaly: float) -> tuple[str, str]:
    """ONI phase and strength labels, for reporting only."""
    if not np.isfinite(anomaly):
        return "unknown", "unknown"
    if anomaly >= ELNINO_THRESHOLD:
        return "El Nino", "strong" if anomaly >= STRONG_THRESHOLD else "moderate"
    if anomaly <= LANINA_THRESHOLD:
        return "La Nina", "strong" if anomaly <= -STRONG_THRESHOLD else "moderate"
    return "Neutral", "neutral"


def seasonal(monthly: pd.DataFrame | None = None, *,
             verbose: bool = True) -> pd.DataFrame:
    """One row per (year, season) with every ENSO window.

    National, so there is no district column: the index is a single number for
    the whole tropical Pacific. It joins the panel on ``["year", "season"]``.
    That also means it enters the model as a pure year effect, which bounds
    what it can contribute - year effects account for 11.4% of this project's
    error variance against 85.2% idiosyncratic district-season noise.
    """
    if monthly is None:
        monthly = fetch(verbose=verbose)
    lookup = {(int(r.year), int(r.month)): float(r.nino34_anom)
              for r in monthly.itertuples()}

    first = CFG["period"]["first_year"] - 1
    last = CFG["period"]["last_year"]

    rows = []
    for season, windows in ENSO_WINDOWS.items():
        for year in range(first, last + 1):
            row = {"year": year, "season": season}
            for name, months in windows.items():
                row[name] = _window_mean(lookup, year, months)
            # Derived terms. x_enso_abs carries "how far from neutral" without
            # a sign, because the mechanism flips sign between seasons and a
            # single linear coefficient cannot represent "both extremes matter".
            row["x_enso_trend"] = row["x_enso_cut3"] - row["x_enso_pre3"]
            row["x_enso_abs"] = abs(row["x_enso_cut3"])
            row["x_enso_elnino"] = float(row["x_enso_cut3"] >= ELNINO_THRESHOLD)
            row["x_enso_lanina"] = float(row["x_enso_cut3"] <= LANINA_THRESHOLD)
            # Reporting only - not x_-prefixed, so feature_sets() cannot sweep
            # these strings into a model and crash the numeric imputer.
            phase, strength = classify(row["x_enso_cut3"])
            row["enso_state"], row["enso_strength"] = phase, strength
            peak_phase, peak_strength = classify(row["x_enso_prev_djf"])
            row["enso_peak_state"], row["enso_peak_strength"] = peak_phase, peak_strength
            rows.append(row)

    frame = pd.DataFrame(rows).sort_values(["year", "season"]).reset_index(drop=True)
    output = resolve("interim") / "enso_seasonal.csv"
    frame.to_csv(output, index=False)
    if verbose:
        usable = frame["x_enso_cut3"].notna().sum()
        print(f"  {len(frame):,d} season-rows {first}-{last}, "
              f"{usable:,d} with a usable cut-off window -> {output.name}")
    return frame


def _main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    force = "--force" in argv

    print("NOAA PSL NINO3.4 sea-surface temperature anomaly")
    print("=" * 78)
    monthly = fetch(force=force)
    monthly.to_csv(resolve("interim") / "enso_monthly.csv", index=False)

    seasons = seasonal(monthly)

    latest = monthly.dropna(subset=["nino34_anom"]).tail(8)
    print(f"\nMost recent observed months:")
    for row in latest.itertuples():
        phase, strength = classify(row.nino34_anom)
        print(f"  {row.date:%Y-%m}  {row.nino34_anom:+.2f}  {phase} ({strength})")

    print(f"\nSeasons now forecastable or recently published:")
    recent = seasons[seasons["year"] >= CFG["period"]["last_year"] - 2]
    show = recent[["year", "season", "x_enso_cut3", "x_enso_prev_djf",
                   "enso_state", "enso_strength"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))

    print("\nWhether any of this improves the forecast is pre-registered in "
          "docs/DECISIONS.md\nD-29 and tested by `python -m src.experiments.enso_study`. "
          "Fetching it proves nothing yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
