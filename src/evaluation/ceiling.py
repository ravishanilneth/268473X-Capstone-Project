"""How low can the error go? Tests built to detect a defect, not to reassure.

Written to test whether the error magnitude is implausibly high. A model
can look fine on every summary statistic and still be broken, so these tests are
designed to *fail loudly* if something is wrong rather than confirm what is
already believed.

Four tests, each capable of exposing a specific class of defect:

1. **Alignment sweep** - correlate yield against weather shifted by -2..+2
   years. An off-by-one in the season-year mapping would put the peak at +/-1.
   It does not: adjacent offsets sit near zero while offset 0 is the local peak.
2. **Oracle bound** - give a predictor perfect foreknowledge of the national
   good-year/bad-year signal, which no real forecast could have. If the model
   were badly fitted, the oracle would beat it comfortably.
3. **Source consistency** - the published Total yield should equal the
   extent-weighted average of the Major/Minor/Rainfed scheme yields. A mismatch
   would mean the raw numbers are internally incoherent.
4. **Noise decomposition** - how much year-on-year movement is shared across
   districts (potentially predictable from common drivers) versus idiosyncratic.

Run directly::

    python -m src.evaluation.ceiling
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import TARGET, resolve

warnings.filterwarnings("ignore")

SCHEMES = ["Major", "Minor", "Rainfed"]


def _panel() -> pd.DataFrame:
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    return panel[panel[TARGET].notna()].copy()


def _detrend(panel: pd.DataFrame, column: str) -> pd.Series:
    """Residual after removing a linear time trend within each district-season."""
    pieces = []
    for _, group in panel.groupby(["district", "season"]):
        group = group.sort_values("year")
        values = group[column].to_numpy(dtype=float)
        years = group["year"].to_numpy(dtype=float)
        ok = ~np.isnan(values)
        residual = np.full(len(values), np.nan)
        if ok.sum() > 5:
            fit = np.polyfit(years[ok], values[ok], 1)
            residual[ok] = values[ok] - np.polyval(fit, years[ok])
        pieces.append(pd.Series(residual, index=group.index))
    return pd.concat(pieces).reindex(panel.index)


def alignment_sweep() -> pd.DataFrame:
    """Yield-weather correlation at year offsets -2..+2, each series detrended.

    Detrending matters: yield roughly doubled over the period, so without it any
    offset that happens to align the two trends scores well and the test says
    nothing about alignment.
    """
    panel = _panel()
    for column in (TARGET, "rain_total_season", "temp_max_season"):
        panel[column + "_d"] = _detrend(panel, column)

    rows = []
    for season in ("Maha", "Yala"):
        base = panel[panel["season"] == season][
            ["district", "year", f"{TARGET}_d", "rain_total_season_d", "temp_max_season_d"]
        ]
        for offset in (-2, -1, 0, 1, 2):
            shifted = base.copy()
            shifted["year"] = shifted["year"] + offset
            merged = base[["district", "year", f"{TARGET}_d"]].merge(
                shifted[["district", "year", "rain_total_season_d", "temp_max_season_d"]],
                on=["district", "year"],
                how="inner",
            ).dropna()
            if len(merged) < 50:
                continue
            rows.append({
                "season": season,
                "offset": offset,
                "n": len(merged),
                "r_rain": round(float(merged[f"{TARGET}_d"].corr(merged["rain_total_season_d"])), 3),
                "r_tmax": round(float(merged[f"{TARGET}_d"].corr(merged["temp_max_season_d"])), 3),
            })
    return pd.DataFrame(rows)


def oracle_bound() -> pd.DataFrame:
    """Best achievable error given perfect foreknowledge of the national signal.

    For each district-season-year, predicts that district's own long-run mean
    plus the mean deviation of *all other* districts in the same season and
    year. Two parameters, so it cannot overfit, and it uses information no
    forecast could possess - both the district's future mean and the national
    outcome for the very season being predicted.

    Scored on exactly the rows the production backtest scored, so the comparison
    is like for like.
    """
    panel = _panel()
    backtest = pd.read_csv(resolve("tables") / "final_ensemble_backtest.csv")
    scored = set(zip(backtest["origin"], backtest["district"], backtest["season"]))

    rows = []
    for season in ("Maha", "Yala"):
        wide = panel[panel["season"] == season].pivot_table(
            index="year", columns="district", values=TARGET
        )
        deviation = wide - wide.mean()
        for district in wide.columns:
            others = deviation.drop(columns=[district]).mean(axis=1)
            own = wide[district]
            for year in wide.index:
                if (year, district, season) not in scored:
                    continue
                if pd.isna(own[year]) or pd.isna(others[year]):
                    continue
                rows.append({
                    "district": district, "season": season, "year": year,
                    "actual": float(own[year]),
                    "oracle": float(own.mean() + others[year]),
                    "own_mean": float(own.mean()),
                })

    oracle = pd.DataFrame(rows)
    merged = backtest.merge(
        oracle, left_on=["origin", "district", "season"],
        right_on=["year", "district", "season"], how="inner",
    )
    actual = merged["actual_x"] if "actual_x" in merged else merged["actual"]

    results = []
    for label, column in [
        ("ORACLE: perfect foreknowledge of the national signal", "oracle"),
        ("district long-run mean (also uses future information)", "own_mean"),
        ("THIS MODEL'S FORECAST (no future information)", "predicted"),
    ]:
        error = actual - merged[column]
        results.append({
            "method": label, "n": len(merged),
            "mae": round(float(error.abs().mean()), 1),
            "rmse": round(float(np.sqrt((error ** 2).mean())), 1),
        })
    return pd.DataFrame(results)


def source_consistency() -> dict:
    """Published Total yield vs the extent-weighted average of scheme yields."""
    long_form = pd.read_csv(resolve("interim") / "dcs_long.csv")
    yields = long_form[long_form["variable"] == "yield_kg_ha"].pivot_table(
        index=["district", "year", "season"], columns="scheme", values="value")
    areas = long_form[long_form["variable"] == "sown_area_ha"].pivot_table(
        index=["district", "year", "season"], columns="scheme", values="value")
    joined = yields.join(areas, lsuffix="_y", rsuffix="_a").dropna(subset=["Total_y"])

    numerator = sum(joined[f"{s}_y"].fillna(0) * joined[f"{s}_a"].fillna(0) for s in SCHEMES)
    denominator = sum(joined[f"{s}_a"].fillna(0) for s in SCHEMES)
    joined["recomputed"] = np.where(denominator > 0, numerator / denominator, np.nan)

    usable = joined.dropna(subset=["recomputed"])
    usable = usable[usable["recomputed"] > 0]
    relative = (usable["recomputed"] - usable["Total_y"]) / usable["Total_y"] * 100
    return {
        "rows": len(usable),
        "median_abs_pct_diff": round(float(relative.abs().median()), 3),
        "within_1pct": round(float((relative.abs() < 1).mean() * 100), 1),
        "within_5pct": round(float((relative.abs() < 5).mean() * 100), 1),
    }


def noise_decomposition() -> pd.DataFrame:
    """Shared vs idiosyncratic share of year-on-year movement.

    The mean pairwise correlation of year-on-year changes across districts is
    the share attributable to common drivers - weather, policy, input supply.
    Whatever is left is district-specific and includes the crop-cutting survey's
    own sampling error, which no model can predict.
    """
    panel = _panel()
    rows = []
    for season in ("Maha", "Yala"):
        wide = panel[panel["season"] == season].pivot_table(
            index="year", columns="district", values=TARGET)
        correlations = wide.diff().corr().to_numpy()
        upper = correlations[np.triu_indices_from(correlations, 1)]
        upper = upper[~np.isnan(upper)]
        rows.append({
            "season": season,
            "mean_pairwise_corr": round(float(upper.mean()), 3),
            "common_pct": round(float(upper.mean() * 100), 1),
            "idiosyncratic_pct": round(float(100 - upper.mean() * 100), 1),
        })
    return pd.DataFrame(rows)


def _main() -> int:
    print("=" * 84)
    print("1. ALIGNMENT SWEEP - an off-by-one season mapping would peak at offset +/-1")
    print("=" * 84)
    sweep = alignment_sweep()
    print(sweep.to_string(index=False))
    sweep.to_csv(resolve("tables") / "ceiling_alignment_sweep.csv", index=False)

    print("\n" + "=" * 84)
    print("2. ORACLE BOUND - scored on exactly the rows the production backtest scored")
    print("=" * 84)
    oracle = oracle_bound()
    print(oracle.to_string(index=False))
    oracle.to_csv(resolve("tables") / "ceiling_oracle.csv", index=False)

    print("\n" + "=" * 84)
    print("3. SOURCE CONSISTENCY - Total yield vs extent-weighted scheme yields")
    print("=" * 84)
    for key, value in source_consistency().items():
        print(f"   {key:<24} {value}")

    print("\n" + "=" * 84)
    print("4. NOISE DECOMPOSITION - shared vs idiosyncratic year-on-year movement")
    print("=" * 84)
    noise = noise_decomposition()
    print(noise.to_string(index=False))
    noise.to_csv(resolve("tables") / "ceiling_noise.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
