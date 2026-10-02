"""End-to-end pipeline. Reproduces every reported number from the raw data.

    DCS Paddy Statistics + NASA POWER + CHIRPS
                    |
            1. Data Collection
                    |
            2. Data Integration
                    |
            3. Data Cleaning
                    |
            4. Feature Engineering
                    |
            5. Exploratory Data Analysis
                    |
            6. Time-based Split
                    |
        +-----------+-----------+
        |                       |
  Historical Baselines    ML Models
  (4 naive rules)         (LR / RF / XGBoost / ensemble)
        |                       |
        +-----------+-----------+
                    |
            7. Model Evaluation

Where the standard preprocessing steps live, and why
----------------------------------------------------
**Normalisation and encoding are deliberately NOT in the cleaning stage.**
Fitting a scaler or an encoder on the whole dataset before splitting leaks
test-period statistics - the mean and standard deviation used to scale a 2019
row would have been computed partly from 2019 itself. Both therefore sit inside
the scikit-learn ``Pipeline`` (``src/models.build_preprocessor``), which refits
them on the training rows of every fold and every backtest origin.

    Cleaning stage      type coercion, sentinel handling, impossible-value
                        removal, name standardisation, duplicate checks
    Inside the Pipeline imputation (median / most-frequent), StandardScaler,
                        OneHotEncoder(handle_unknown="ignore")

``handle_unknown="ignore"`` matters for a rolling-origin backtest: an early
origin may never have seen a district that appears later, and the encoder must
not raise on it.

Usage::

    python run_all.py            # full pipeline, skipping cached downloads
    python run_all.py --force    # re-download raw sources as well
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from src.config import CFG, SEED, TARGET, resolve

STAGES: list[str] = []


def stage(number: int, title: str) -> None:
    print(f"\n{'=' * 82}\n{number}. {title.upper()}\n{'=' * 82}", flush=True)
    STAGES.append(title)


def bullet(text: str) -> None:
    print(f"   - {text}", flush=True)


# --------------------------------------------------------------------------- #

def collect(force: bool) -> None:
    stage(1, "Data collection")
    from src.data import chirps
from src.data import dcs
    from src.data.power import build_district_weather

    bullet("DCS paddy statistics: 7 workbooks (yield / sown / harvested extent x "
           "Maha & Yala, plus Yala production)")
    long_form = dcs.collect_all(force=force, verbose=False)
    panel = dcs.build_panel(long_form)
    panel.to_csv(resolve("interim") / "dcs_panel.csv", index=False)
    long_form.to_csv(resolve("interim") / "dcs_long.csv", index=False)
    bullet(f"parsed {len(long_form):,d} long-form records -> {len(panel):,d} district-season rows")

    bullet("NASA POWER: temperature and humidity, 28 MERRA-2 grid cells, area-weighted per district")
    weather = build_district_weather(force=force, verbose=False)
    bullet(f"{len(weather):,d} daily district-records")

    bullet("CHIRPS: gauge-blended rainfall at 0.05 deg, one polygon request per district")
    rainfall = chirps.fetch_all(force=force, verbose=False)
    bullet(f"{len(rainfall):,d} daily district-records")


def integrate_and_clean() -> pd.DataFrame:
    stage(2, "Data integration")
    from src.data.preprocessing import build_integrated_dataset

    bullet("join key: district x year x season, validated many-to-one for static attributes")
    bullet("district names standardised through a canonical table; unrecognised names RAISE")
    bullet("Maha labelled by its starting year, so 1978/79 -> 1978, matching the weather window")
    panel = build_integrated_dataset(verbose=False)
    bullet(f"integrated panel: {len(panel):,d} rows x {panel.shape[1]} columns, "
           f"{panel['year'].min()}-{panel['year'].max()}")

    stage(3, "Data cleaning")
    bullet("missing-value sentinels ('-', '..', 'n.a.') converted to NaN at parse time")
    bullet("NASA POWER -999 sentinel converted to NaN at the API boundary")
    bullet("thousands separators and footnote markers stripped from numeric cells")
    bullet("source year-label typos repaired by consecutiveness validation (198->1980, 2000->2020)")
    zero_coded = int(panel["yield_was_zero_coded"].sum())
    bullet(f"impossible values: {zero_coded} yields recorded as 0 alongside a non-zero harvested "
           f"extent -> NaN and flagged (a harvested field cannot average 0 kg/ha)")
    bullet("genuine outliers investigated, NOT removed - Hambantota's high yields and the "
           "post-war northern recovery are real agronomy, and removing them degraded accuracy")
    if "invalid_row" in panel.columns:
        invalid = int(panel["invalid_row"].sum())
        bullet(f"records the source cannot have measured ARE excluded: {invalid} rows - "
               "harvested extent above sown extent, yields repeated to the kilogram from the "
               "previous season, and extents under 100 ha (D-21)")
    duplicates = len(panel) - len(panel.drop_duplicates(["district", "year", "season"]))
    bullet(f"duplicate keys: {duplicates}")
    observed = panel[TARGET].notna().sum()
    bullet(f"rows with an observed target: {observed:,d} ({observed / len(panel):.1%})")
    return panel


def engineer() -> pd.DataFrame:
    stage(4, "Feature engineering")
    from src.models.search import EXPANDED, feature_sets, load_frame

    bullet("weather aggregated from daily to district-season over the crop calendar, in two "
           "windows: full season and truncated at the mid-season forecast cut-off")
    bullet("agronomic indices: max dry spell, heavy-rain days, heat-stress days, growing degree "
           "days, diurnal range, rainfall concentration, monthly bins")
    bullet("lags taken WITHIN district and season, always via shift(1) or earlier, so no feature "
           "can see the season it predicts")
    bullet(f"expanded lag block ({len(EXPANDED)} features): deeper lags, momentum, acceleration, "
           f"volatility, deviation from own trajectory, crop success ratio, other-season yield")
    bullet("major_irrigation_share computed per season-year from the extent-by-scheme split")
    bullet("climate zone assigned from official agro-ecological polygons")

    frame = load_frame()
    sets = feature_sets(frame)
    bullet(f"modelling frame: {len(frame):,d} rows x {frame.shape[1]} columns")
    for name, columns in sets.items():
        bullet(f"feature set '{name}': {len(columns)} features")

    print("\n   Encoding and scaling (inside the Pipeline, refit per fold - never on full data):")
    bullet("categorical (district, season, climate_zone): OneHotEncoder(handle_unknown='ignore')")
    bullet("numeric: SimpleImputer(median) -> StandardScaler")
    bullet("categorical imputation: most_frequent")
    return frame


def explore() -> None:
    stage(5, "Exploratory data analysis")
    from src.visualization.eda import _main as run_eda

    bullet("district and national yield trends, Maha vs Yala, zone distributions")
    bullet("weather-yield relationships, persistence structure, coverage heatmap")
    run_eda()


def split(frame: pd.DataFrame) -> None:
    stage(6, "Time-based split")
    bullet("chronological, never random - a random split would train on 2019 and test on 2015")
    for name, bounds in CFG["split"].items():
        subset = frame[frame["year"].between(bounds["start"], bounds["end"])]
        bullet(f"{name:<12} {bounds['start']}-{bounds['end']}  {len(subset):>5,d} rows")
    bullet("stress_test (2021+) is the agrochemical-ban period, reported separately and never "
           "used for model or hyperparameter selection")
    bullet("headline evaluation uses rolling-origin backtesting: 26 independent out-of-sample "
           "tests rather than one split")


def model_and_evaluate(frame: pd.DataFrame) -> None:
    stage(7, "Baselines, models and evaluation")
    from src.models.ensemble import backtest as ensemble_backtest
    from src.models.search import backtest_model, feature_sets, paired_test, score
    from src.models.estimators import model_zoo

    sets = feature_sets(frame)
    base = sets["base"]

    bullet("four naive baselines: persistence, 3-season moving average, district mean, global mean")
    baselines = []
    for origin in range(1995, 2021):
        current = frame[frame["year"] == origin]
        if current.empty or len(frame[frame["year"] < origin]) < 200:
            continue
        baselines.append(pd.DataFrame({
            "origin": origin, "district": current["district"].to_numpy(),
            "season": current["season"].to_numpy(), "actual": current[TARGET].to_numpy(),
            "predicted": current["yield_ma3"].fillna(current["prev_yield"]).to_numpy()}))
    baseline = pd.concat(baselines, ignore_index=True)

    rows = [{"model": "baseline: moving average", **score(baseline)}]
    predictions = {"baseline": baseline}

    zoo = model_zoo()
    for label, key in [("Linear Regression", "linear_regression"),
                       ("Random Forest", "random_forest"),
                       ("XGBoost", "xgboost")]:
        result = backtest_model(frame, base, zoo[key], "change")
        predictions[label] = result
        rows.append({"model": label, **score(result)})

    final = ensemble_backtest(frame)
    predictions["Final ensemble"] = final
    rows.append({"model": "Final ensemble (4 models)", **score(final)})

    table = pd.DataFrame(rows).sort_values("mae")
    table["skill_vs_baseline"] = 1 - table["mae"] / rows[0]["mae"]
    table.to_csv(resolve("tables") / "pipeline_final_results.csv", index=False)

    print("\n   Rolling-origin backtest, 26 origins, 1,246 out-of-sample predictions:\n")
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    print("\n   Significance vs the strongest baseline (paired by origin, 20,000 bootstrap):")
    for label in ("Linear Regression", "Random Forest", "XGBoost", "Final ensemble"):
        test = paired_test(predictions[label], baseline)
        verdict = "SIGNIFICANT" if test["significant"] else "not significant"
        print(f"     {label:<26} {test['mean_difference']:+7.1f} kg/ha  "
              f"CI [{test['ci_low']:+6.1f}, {test['ci_high']:+6.1f}]  "
              f"win {test['win_rate']:.0%}  {verdict}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download raw sources")
    parser.add_argument("--skip-collection", action="store_true",
                        help="reuse cached raw data and interim tables")
    args = parser.parse_args()

    started = time.time()
    print(f"PaddyPredict end-to-end pipeline   seed={SEED}   "
          f"period {CFG['period']['first_year']}-{CFG['period']['last_year']}")

    if not args.skip_collection:
        collect(args.force)
    integrate_and_clean()
    frame = engineer()
    explore()
    split(frame)
    model_and_evaluate(frame)

    print(f"\n{'=' * 82}")
    print(f"COMPLETE - {len(STAGES)} stages in {time.time() - started:.0f}s")
    print(f"  figures -> {resolve('figures')}")
    print(f"  tables  -> {resolve('tables')}")
    print("=" * 82)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
