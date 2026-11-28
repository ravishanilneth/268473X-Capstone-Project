"""Agronomically-informed weather features.

Why this module exists
----------------------
The first weather feature set - season totals and means - showed no benefit in
rolling-origin backtesting. That result misrepresented the underlying relationship, and the
diagnosis is in the residuals: errors from the agriculture-only model still
correlate significantly with weather (rain_total r = -0.155, temp_max r =
+0.154, both p < 0.0001). Signal is present; the features were not extracting
it.

Three reasons, each addressed here.

**The response is not monotonic.** Both too little and too much water reduce
yield, so a single linear coefficient on seasonal rainfall averages the two
halves of an inverted-U toward zero. Note the sign of the residual correlation:
*more* rain predicts *lower* yield than expected, i.e. within this dataset the
binding constraint is usually excess water and flooding, not drought. Squared
terms let a linear model represent the turning point.

**Totals destroy timing.** 1,200 mm spread evenly and 1,200 mm falling in two
weeks are the same number and completely different agronomically. Monthly bins
within the season, plus dry-spell and heavy-rain counts, restore what the total
throws away.

**The effect is conditional.** Sri Lankan paddy is largely irrigated, so
rainfall matters far less where major irrigation dominates - EDA measured the
rainfall-yield correlation at r = +0.07 in the dry zone against +0.25 in the
intermediate zone. A single global slope cannot represent that; explicit
interactions with irrigation share can.

Everything here is computed from the daily series already cached, so no new
data is required. All features respect the scenario cut-off: anything suffixed
``_cutoff`` uses only days up to the mid-season forecast point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG, SEASONS, resolve, season_window

# A dry day for spell purposes. 1 mm/day is the conventional wet-day threshold.
DRY_DAY_MM = 1.0
# Daily totals at or above this are damaging-rain events for lowland paddy.
HEAVY_RAIN_MM = 50.0
# Paddy suffers spikelet sterility above roughly this daytime maximum.
HEAT_STRESS_C = 35.0
# Growing-degree-day base and cap for rice.
GDD_BASE_C, GDD_CAP_C = 10.0, 30.0


def _max_dry_spell(rainfall: np.ndarray) -> float:
    """Longest run of consecutive days below the wet-day threshold."""
    longest = current = 0
    for value in rainfall:
        if value < DRY_DAY_MM:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest)


def _window_features(days: pd.DataFrame, prefix: str) -> dict[str, float]:
    """Aggregate one district's daily rows for one window into features."""
    rain = days["PRECTOTCORR"].to_numpy(dtype=float)
    tmax = days["T2M_MAX"].to_numpy(dtype=float)
    tmin = days["T2M_MIN"].to_numpy(dtype=float)
    tavg = days["T2M"].to_numpy(dtype=float)

    gdd = np.clip((np.clip(tmax, None, GDD_CAP_C) + tmin) / 2.0 - GDD_BASE_C, 0, None)

    features = {
        f"{prefix}rain_total": float(rain.sum()),
        f"{prefix}rain_days": float((rain >= DRY_DAY_MM).sum()),
        f"{prefix}max_dry_spell": _max_dry_spell(rain),
        f"{prefix}heavy_rain_days": float((rain >= HEAVY_RAIN_MM).sum()),
        f"{prefix}rain_max_daily": float(rain.max()) if len(rain) else np.nan,
        # Concentration of rainfall in time: high means it arrived in bursts.
        f"{prefix}rain_cv": float(rain.std() / rain.mean()) if rain.mean() > 0 else np.nan,
        f"{prefix}temp_avg": float(tavg.mean()),
        f"{prefix}temp_max": float(tmax.mean()),
        f"{prefix}temp_min": float(tmin.mean()),
        f"{prefix}diurnal_range": float((tmax - tmin).mean()),
        f"{prefix}heat_stress_days": float((tmax >= HEAT_STRESS_C).sum()),
        f"{prefix}gdd": float(gdd.sum()),
        f"{prefix}humidity_avg": float(days["RH2M"].mean()),
        # Soil wetness (fraction of saturation), added after Munasinghe et al.
        # (2024) used profile soil moisture as a predictor. For irrigated paddy
        # this is arguably closer to what the crop experiences than rainfall,
        # since it reflects irrigation as well as rain.
        f"{prefix}soil_prof": float(days["GWETPROF"].mean()),
        f"{prefix}soil_root": float(days["GWETROOT"].mean()),
        f"{prefix}soil_top": float(days["GWETTOP"].mean()),
        f"{prefix}soil_prof_min": float(days["GWETPROF"].min()),
        f"{prefix}soil_root_min": float(days["GWETROOT"].min()),
        # Days the root zone sat below 50% of saturation - a water-stress count.
        f"{prefix}soil_stress_days": float((days["GWETROOT"] < 0.5).sum()),
    }

    # Monthly bins within the window restore the timing that a total discards.
    # Six months covers the whole cultivation window, not just the part
    # observable by the cut-off. This matters: a window sweep found the
    # strongest weather-yield relationship in the project at months +3 to +6 of
    # the Maha season (r = -0.161), the ripening and harvest quarter, where rain
    # causes lodging and grain damage. Binning only the first three months left
    # that signal with no feature of its own - it was averaged into the season
    # total, where an early-positive and a late-negative effect cancel.
    # Bins beyond the window's length simply come out NaN and are imputed.
    start = days["date"].min()
    for month in range(1, 7):
        lower = start + pd.DateOffset(months=month - 1)
        upper = start + pd.DateOffset(months=month)
        block = days[(days["date"] >= lower) & (days["date"] < upper)]
        features[f"{prefix}rain_m{month}"] = float(block["PRECTOTCORR"].sum()) if len(block) else np.nan
        features[f"{prefix}tmax_m{month}"] = float(block["T2M_MAX"].mean()) if len(block) else np.nan

    # The two halves of the window as explicit quarters, so a model does not
    # have to reconstruct them by summing monthly bins. Early rain establishes
    # the crop; late rain arrives during ripening and is harmful.
    mid = start + pd.DateOffset(months=3)
    early = days[days["date"] < mid]
    late = days[days["date"] >= mid]
    features[f"{prefix}rain_early"] = float(early["PRECTOTCORR"].sum()) if len(early) else np.nan
    features[f"{prefix}rain_late"] = float(late["PRECTOTCORR"].sum()) if len(late) else np.nan
    features[f"{prefix}rain_late_share"] = (
        float(late["PRECTOTCORR"].sum() / days["PRECTOTCORR"].sum())
        if days["PRECTOTCORR"].sum() > 0 else np.nan
    )
    features[f"{prefix}heavy_rain_late"] = (
        float((late["PRECTOTCORR"] >= HEAVY_RAIN_MM).sum()) if len(late) else np.nan
    )

    return features


def load_daily(rain_source: str = "chirps") -> pd.DataFrame:
    """Daily weather per district, with a choice of rainfall product.

    ``chirps`` substitutes CHIRPS rainfall for POWER's while keeping POWER's
    temperature and humidity. CHIRPS is a precipitation product only, and the
    coarse POWER grid matters far less for temperature, whose fields are smooth
    over tens of kilometres in a way rainfall's are not.

    Validated across all 25 districts against the Department of Agriculture's
    figures: regressing each product on official rainfall gives a slope of
    **0.916 for CHIRPS against 0.246 for POWER** (1.0 is unbiased), with
    correlations of 0.978 and 0.799. CHIRPS runs high by a roughly constant
    multiplier (1.19x wet zone to 1.59x dry), which a district effect can
    absorb; POWER's bias *reverses sign* between zones, which nothing can.
    """
    daily = pd.read_csv(resolve("interim") / "weather_daily.csv", parse_dates=["date"])
    if rain_source == "power":
        return daily
    if rain_source != "chirps":
        raise ValueError(f"unknown rain_source {rain_source!r}; expected 'chirps' or 'power'")

    chirps = pd.read_csv(resolve("interim") / "chirps_daily.csv", parse_dates=["date"])
    merged = daily.merge(chirps, on=["district", "date"], how="left")

    # Fall back to POWER on any day CHIRPS lacks, so the series stays complete.
    merged["PRECTOTCORR"] = merged["CHIRPS_RAIN"].fillna(merged["PRECTOTCORR"])
    return merged.drop(columns=["CHIRPS_RAIN"])


def build(verbose: bool = True, rain_source: str = "chirps") -> pd.DataFrame:
    """Enriched weather features per district x season x year, both windows."""
    daily = load_daily(rain_source)
    first_year = CFG["period"]["first_year"] - 1
    last_year = CFG["period"]["last_year"]

    by_district = {name: group.sort_values("date") for name, group in daily.groupby("district")}

    records: list[dict] = []
    for season in SEASONS:
        for year in range(first_year, last_year + 1):
            full_start, full_end = season_window(season, year)
            _, cutoff_end = season_window(season, year, to_cutoff=True)

            for district, frame in by_district.items():
                window = frame[(frame["date"] >= pd.Timestamp(full_start))
                               & (frame["date"] <= pd.Timestamp(full_end))]
                if window.empty:
                    continue
                cutoff = window[window["date"] <= pd.Timestamp(cutoff_end)]
                if cutoff.empty:
                    continue

                record = {"district": district, "year": year, "season": season}
                record.update(_window_features(cutoff, "x_"))       # observable at forecast time
                record.update(_window_features(window, "xs_"))      # full season
                records.append(record)

        if verbose:
            print(f"  {season}: done")

    features = pd.DataFrame.from_records(records)
    features = attach_enso(features, verbose=verbose)

    suffix = "" if rain_source == "chirps" else f"_{rain_source}"
    output = resolve("interim") / f"weather_features{suffix}.csv"
    features.to_csv(output, index=False)
    if verbose:
        print(f"  {len(features):,d} rows, {features.shape[1]} columns -> {output}")
    return features


def attach_enso(features: pd.DataFrame, *, verbose: bool = True) -> pd.DataFrame:
    """Join the national ENSO windows onto the district-season weather table.

    Folded into this file rather than applied at each point of use, and that
    choice is deliberate. Five modules read ``weather_features.csv`` and
    re-derive from it - ``search.load_frame``, ``forecast.build_forecast_rows``,
    ``forecast.forecast_ahead``, ``horizon_study.chain_from_origin`` and
    ``investigate.enriched_panel``. Attaching ENSO in one of those and not the
    others produces a particularly severe class of bug: the backtest works, the live
    forecast silently median-imputes the missing column, and nothing raises.
    Putting it in the file every one of them reads makes that impossible.

    The join is on ``["year", "season"]`` alone, because NINO3.4 is a single
    Pacific-wide number. That is also its limitation: it enters the model as a
    pure year effect, and year effects account for 11.4% of this project's
    error variance against 85.2% idiosyncratic district-season noise.
    """
    path = resolve("interim") / "enso_seasonal.csv"
    if not path.exists():
        if verbose:
            print("  ENSO not attached - run `python -m src.data.enso` "
                  "(weather features are still complete without it)")
        return features

    enso = pd.read_csv(path)
    # Only the numeric windows. The state labels are strings and would crash
    # the median imputer in models.build_preprocessor if any feature set ever
    # picked them up.
    columns = ["year", "season"] + [c for c in enso.columns
                                    if c.startswith(("x_enso", "xs_enso"))]
    merged = features.merge(enso[columns], on=["year", "season"],
                            how="left", validate="many_to_one")

    # Per-season interactions, and these are load-bearing rather than
    # decoration. The mechanism reverses sign between seasons - the gate found
    # ENSO predicts Maha's ripening quarter at r = -0.516 and Yala's at only
    # -0.141 - so a single coefficient on x_enso_cut3 would be asked to serve
    # two different relationships at once and would settle near their average.
    # Two of the four deployed members are linear (Huber, BayesianRidge) and
    # so are structurally incapable of splitting it themselves. This is the
    # same cancellation D-17 diagnosed for early versus late rain, one level up.
    if "x_enso_cut3" in merged.columns:
        is_maha = (merged["season"] == "Maha").astype(float)
        merged["x_enso_maha"] = merged["x_enso_cut3"] * is_maha
        merged["x_enso_yala"] = merged["x_enso_cut3"] * (1.0 - is_maha)

    if verbose:
        attached = merged["x_enso_cut3"].notna().mean() if "x_enso_cut3" in merged else 0
        print(f"  ENSO attached: {len(columns) - 2} windows + 2 season "
              f"interactions, {attached:.0%} of rows with a cut-off value")
    return merged


def add_nonlinear_and_interaction_terms(panel: pd.DataFrame) -> pd.DataFrame:
    """Squared rainfall and irrigation interactions, for both windows.

    A linear model cannot express "too little and too much are both bad", nor
    "rainfall matters less where irrigation dominates", without being given the
    terms explicitly. Tree models can in principle learn both, but with ~1,600
    rows they demonstrably do not.
    """
    frame = panel.copy()
    for prefix in ("x_", "xs_"):
        rain = f"{prefix}rain_total"
        if rain not in frame.columns:
            continue
        # Centred before squaring so the quadratic term is not collinear with
        # the linear one, which would destabilise the linear model's coefficients.
        centred = frame[rain] - frame[rain].mean()
        frame[f"{prefix}rain_sq"] = centred**2
        frame[f"{prefix}rain_x_irrigation"] = frame[rain] * frame["major_irrigation_share"].fillna(
            frame["major_irrigation_share"].median()
        )
        dry_spell = f"{prefix}max_dry_spell"
        if dry_spell in frame.columns:
            frame[f"{prefix}dryspell_x_irrigation"] = frame[dry_spell] * frame[
                "major_irrigation_share"
            ].fillna(frame["major_irrigation_share"].median())
    return frame


def _main() -> int:
    for source in ("chirps", "power"):
        print(f"Building enriched weather features from {source} rainfall...")
        build(rain_source=source)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
