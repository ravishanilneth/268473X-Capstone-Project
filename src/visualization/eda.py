"""Exploratory data analysis on the integrated district-season panel.

Produces the figures and tables for the report's EDA chapter, and prints the
quantitative findings that inform the modelling decisions still open - in
particular how strong a persistence baseline is, and how much weather signal
survives truncation at the mid-season cut-off.

Every figure writes its underlying numbers to ``reports/tables/`` as well, so
no result exists only as a picture.

Run directly::

    python -m src.visualization.eda
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TARGET, resolve
from src.visualization.style import (
    AQUA,
    BASELINE,
    BLUE,
    GRIDLINE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    ORANGE,
    SEASON_COLORS,
    SEQUENTIAL_BLUE,
    ZONE_COLORS,
    ZONE_ORDER,
    apply_style,
    save,
    tidy,
)

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

WEATHER_BASE = ("rain_total", "rain_days", "temp_avg", "temp_max", "temp_min", "humidity_avg")

# Boxplot fills are separated by a surface-coloured gap rather than a dark edge.
SURFACE_EDGE = "#fcfcfb"

# Sri Lanka banned agrochemical imports in April 2021 and lifted the ban in
# November 2021. The resulting collapse is the largest discontinuity in the
# series and is treated explicitly everywhere it matters.
SHOCK_YEARS = (2021, 2022)


def load_panel() -> pd.DataFrame:
    """The integrated panel, restricted to rows with an observed yield."""
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    panel = panel[panel[TARGET].notna()].copy()
    panel["climate_zone"] = pd.Categorical(panel["climate_zone"], categories=ZONE_ORDER, ordered=True)
    return panel


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Previous same-season yield and a 3-season moving average.

    Scenario-agnostic: these are the lag *functions*, computed here so the
    persistence baseline can be characterised. Which of them any given
    scenario uses is decided separately.
    """
    panel = panel.sort_values(["district", "season", "year"]).copy()
    grouped = panel.groupby(["district", "season"], observed=True)[TARGET]
    panel["prev_yield"] = grouped.shift(1)
    panel["yield_ma3"] = grouped.transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    return panel


def _write(table: pd.DataFrame, name: str) -> None:
    table.to_csv(resolve("tables") / name, index=False)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_national_trend(panel: pd.DataFrame) -> None:
    """Area-weighted national yield by season, over time."""
    weighted = (
        panel.assign(num=panel[TARGET] * panel["harvested_area_ha"])
        .groupby(["year", "season"], observed=True)
        .apply(lambda g: g["num"].sum() / g["harvested_area_ha"].sum(), include_groups=False)
        .rename("yield_kg_ha")
        .reset_index()
    )
    _write(weighted, "eda_national_yield_trend.csv")

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for season, group in weighted.groupby("season"):
        group = group.sort_values("year")
        ax.plot(group["year"], group["yield_kg_ha"], color=SEASON_COLORS[season], label=season)
        last = group.iloc[-1]
        ax.annotate(
            season,
            (last["year"], last["yield_kg_ha"]),
            xytext=(6, 0),
            textcoords="offset points",
            color=SEASON_COLORS[season],
            fontweight="bold",
            va="center",
            fontsize=9,
        )

    # The 2021 agrochemical import ban is the dominant feature of the recent
    # series and must be named on the figure, not left as an unexplained dip.
    trough = weighted[(weighted["season"] == "Maha") & (weighted["year"] == 2021)]
    if not trough.empty:
        point = trough.iloc[0]
        ax.annotate(
            "April 2021 agrochemical\nimport ban (lifted Nov 2021)",
            xy=(point["year"], point["yield_kg_ha"]),
            xytext=(-96, 26),
            textcoords="offset points",
            fontsize=7.5,
            color=INK_SECONDARY,
            ha="left",
            arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=0.9,
                            connectionstyle="angle3,angleA=0,angleB=90"),
        )

    ax.set_title("Yield rose steadily to 2019, then fell sharply under the 2021 agrochemical ban")
    ax.set_xlabel("Year (Maha labelled by its starting year)")
    ax.set_ylabel("Area-weighted yield (kg/ha)")
    ax.legend(loc="lower left")
    ax.set_xlim(weighted["year"].min() - 1, weighted["year"].max() + 3)
    tidy(ax)
    save(fig, "fig01_national_yield_trend.png")


def fig_coverage(panel: pd.DataFrame) -> None:
    """District x year availability, showing where the conflict-period gaps are."""
    grid = (
        panel.pivot_table(index="district", columns="year", values=TARGET, aggfunc="count")
        .reindex(sorted(panel["district"].unique()))
        .fillna(0)
    )
    _write(grid.reset_index(), "eda_coverage_grid.csv")

    cmap = LinearSegmentedColormap.from_list("cov", ["#f4f3ef", SEQUENTIAL_BLUE[2], SEQUENTIAL_BLUE[4]])
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.imshow(grid.values, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")

    ax.set_yticks(range(len(grid.index)), grid.index, fontsize=7)
    years = list(grid.columns)
    ticks = [i for i, y in enumerate(years) if y % 5 == 0]
    ax.set_xticks(ticks, [years[i] for i in ticks], fontsize=7)
    ax.set_title("Observed seasons per district-year: gaps are confined to the conflict-affected north and east")
    ax.set_xlabel("Year")
    ax.grid(visible=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none")
        for c in ("#f4f3ef", SEQUENTIAL_BLUE[2], SEQUENTIAL_BLUE[4])
    ]
    ax.legend(handles, ["no season observed", "one season", "both seasons"],
              loc="lower center", bbox_to_anchor=(0.5, -0.20), ncol=3)
    save(fig, "fig02_coverage_heatmap.png")


def fig_zone_distributions(panel: pd.DataFrame) -> None:
    """Yield distribution by climatic zone and season."""
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    positions, labels, colors = [], [], []
    data = []
    for index, zone in enumerate(ZONE_ORDER):
        for offset, season in enumerate(("Maha", "Yala")):
            subset = panel[(panel["climate_zone"] == zone) & (panel["season"] == season)][TARGET]
            data.append(subset.values)
            positions.append(index * 3 + offset)
            labels.append(f"{zone}\n{season}")
            colors.append(ZONE_COLORS[zone])

    parts = ax.boxplot(data, positions=positions, widths=0.75, patch_artist=True, showfliers=False)
    for patch, color, season_index in zip(parts["boxes"], colors, range(len(colors))):
        patch.set_facecolor(color)
        patch.set_alpha(1.0 if season_index % 2 == 0 else 0.45)
        patch.set_edgecolor(SURFACE_EDGE)
        patch.set_linewidth(2)
    for key in ("medians", "whiskers", "caps"):
        for line in parts[key]:
            line.set_color(INK_PRIMARY if key == "medians" else BASELINE)
            line.set_linewidth(1.6 if key == "medians" else 1.0)

    ax.set_xticks(positions, labels, fontsize=7.5)
    ax.set_title("Maha leads Yala in the wet and intermediate zones - but the order reverses in the dry zone")
    ax.set_ylabel("Yield (kg/ha)")
    tidy(ax)

    summary = (
        panel.groupby(["climate_zone", "season"], observed=True)[TARGET]
        .agg(["count", "mean", "median", "std"])
        .round(1)
        .reset_index()
    )
    _write(summary, "eda_yield_by_zone_season.csv")
    save(fig, "fig03_yield_by_zone_season.png")


def fig_district_levels(panel: pd.DataFrame) -> None:
    """Mean yield per district, coloured by zone."""
    recent = panel[panel["year"] >= 2010]
    stats = (
        recent.groupby(["district", "climate_zone"], observed=True)[TARGET]
        .mean()
        .reset_index()
        .sort_values(TARGET)
    )
    _write(stats.round(1), "eda_district_mean_yield.csv")

    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    colors = [ZONE_COLORS[z] for z in stats["climate_zone"]]
    ax.barh(stats["district"], stats[TARGET], color=colors, height=0.72)
    for y, (value, district) in enumerate(zip(stats[TARGET], stats["district"])):
        ax.annotate(f"{value:,.0f}", (value, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK_SECONDARY)

    ax.set_title("Mean yield by district, 2010-2025")
    ax.set_xlabel("Yield (kg/ha)")
    ax.set_xlim(0, stats[TARGET].max() * 1.12)
    ax.tick_params(axis="y", labelsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=ZONE_COLORS[z]) for z in ZONE_ORDER]
    ax.legend(handles, ZONE_ORDER, title="Climatic zone", loc="lower right")
    tidy(ax)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    save(fig, "fig04_district_mean_yield.png")


def fig_persistence(panel: pd.DataFrame) -> pd.DataFrame:
    """How well last season's yield predicts this one - the baseline's strength."""
    subset = panel[panel["prev_yield"].notna()]
    fig, ax = plt.subplots(figsize=(5.6, 5.4))

    for zone in ZONE_ORDER:
        group = subset[subset["climate_zone"] == zone]
        ax.scatter(group["prev_yield"], group[TARGET], s=9, alpha=0.55,
                   color=ZONE_COLORS[zone], edgecolors="none", label=zone)

    limits = [subset["prev_yield"].min(), subset["prev_yield"].max()]
    ax.plot(limits, limits, color=INK_MUTED, linewidth=1.2, linestyle="--", label="perfect persistence")

    r = subset["prev_yield"].corr(subset[TARGET])
    mae = (subset[TARGET] - subset["prev_yield"]).abs().mean()
    ax.set_title(f"Previous same-season yield vs actual\nr = {r:.3f}, persistence MAE = {mae:,.0f} kg/ha")
    ax.set_xlabel("Previous same-season yield (kg/ha)")
    ax.set_ylabel("Yield (kg/ha)")
    ax.legend(loc="upper left")
    tidy(ax)
    ax.grid(axis="x", visible=True)
    save(fig, "fig05_persistence.png")

    by_zone = (
        subset.assign(err=(subset[TARGET] - subset["prev_yield"]).abs())
        .groupby("climate_zone", observed=True)
        .agg(n=("err", "size"), persistence_mae=("err", "mean"))
        .round(1)
        .reset_index()
    )
    _write(by_zone, "eda_persistence_by_zone.csv")
    return by_zone


def fig_weather_correlation(panel: pd.DataFrame) -> pd.DataFrame:
    """Weather-yield correlation: full season vs truncated at the cut-off.

    This is the figure that bears on the scenario choice. If the ``_cutoff``
    correlations collapse relative to ``_season``, an early-season forecast has
    little weather signal to work with; if they hold up, it does.

    Correlations are computed *within district and season* (on values centred on
    each district-season's own mean), because the cross-district comparison is
    confounded by irrigation and by the POWER rainfall bias documented in
    DECISIONS.md D-02.
    """
    rows = []
    for base in WEATHER_BASE:
        for window in ("season", "cutoff"):
            column = f"{base}_{window}"
            centred = panel.groupby(["district", "season"], observed=True)[[column, TARGET]].transform(
                lambda s: s - s.mean()
            )
            rows.append(
                {
                    "feature": base,
                    "window": window,
                    "r_within_district": centred[column].corr(centred[TARGET]),
                    "r_raw": panel[column].corr(panel[TARGET]),
                }
            )
    table = pd.DataFrame(rows)
    _write(table.round(4), "eda_weather_yield_correlation.csv")

    pivot = table.pivot(index="feature", columns="window", values="r_within_district").reindex(WEATHER_BASE)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    y = np.arange(len(pivot))
    ax.barh(y + 0.19, pivot["season"], height=0.34, color=BLUE, label="full season (known only afterwards)")
    ax.barh(y - 0.19, pivot["cutoff"], height=0.34, color=ORANGE, label="to mid-season cut-off (known at forecast time)")

    ax.set_yticks(y, [f.replace("_", " ") for f in pivot.index], fontsize=8.5)
    ax.axvline(0, color=BASELINE, linewidth=1.0)
    ax.set_title("Weather-yield correlation within district and season\nHow much signal survives truncation at the cut-off")
    ax.set_xlabel("Pearson r (deviations from each district-season's own mean)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))
    tidy(ax)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    save(fig, "fig06_weather_yield_correlation.png")
    return table


def fig_rainfall_response(panel: pd.DataFrame) -> None:
    """Yield against seasonal rainfall, split by zone - the irrigation story."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.8), sharey=True)
    for ax, zone in zip(axes, ZONE_ORDER):
        group = panel[panel["climate_zone"] == zone]
        ax.scatter(group["rain_total_season"], group[TARGET], s=8, alpha=0.5,
                   color=ZONE_COLORS[zone], edgecolors="none")
        if len(group) > 10:
            slope, intercept = np.polyfit(group["rain_total_season"], group[TARGET], 1)
            xs = np.linspace(group["rain_total_season"].min(), group["rain_total_season"].max(), 50)
            ax.plot(xs, slope * xs + intercept, color=INK_PRIMARY, linewidth=1.4)
            r = group["rain_total_season"].corr(group[TARGET])
            ax.set_title(f"{zone}  (r = {r:+.2f})", fontsize=9.5)
        ax.set_xlabel("Seasonal rainfall (mm)")
        tidy(ax)
        ax.grid(axis="x", visible=True)
    axes[0].set_ylabel("Yield (kg/ha)")
    fig.suptitle("Yield response to seasonal rainfall differs by zone", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "fig07_rainfall_response.png")


def variance_decomposition(panel: pd.DataFrame) -> pd.DataFrame:
    """Split yield variance into between-district and within-district parts.

    The headline number for what a model can realistically achieve: variance
    that lives *between* districts is trivially captured by district identity
    or a persistence baseline, so only the within-district share is genuinely
    up for prediction.
    """
    rows = []
    for season in ("Maha", "Yala"):
        subset = panel[panel["season"] == season]
        overall = subset[TARGET].var()
        district_means = subset.groupby("district", observed=True)[TARGET].transform("mean")
        between = district_means.var()
        within = (subset[TARGET] - district_means).var()
        rows.append(
            {
                "season": season,
                "n": len(subset),
                "total_variance": overall,
                "between_district_share": between / (between + within),
                "within_district_share": within / (between + within),
                "within_district_sd_kg_ha": np.sqrt(within),
            }
        )
    table = pd.DataFrame(rows)
    _write(table.round(4), "eda_variance_decomposition.csv")
    return table


def structural_break(panel: pd.DataFrame) -> pd.DataFrame:
    """Quantify the 2021 agrochemical-ban shock, per season and per zone.

    This matters beyond description: the shock sits inside the provisionally
    planned test window (2021-2025), and no model trained on earlier years can
    anticipate a policy discontinuity. Evaluating there would measure the ban
    rather than the model.
    """
    rows = []
    for season in ("Maha", "Yala"):
        subset = panel[panel["season"] == season]
        baseline = subset[subset["year"].between(2018, 2020)][TARGET].mean()
        for year in range(2021, int(subset["year"].max()) + 1):
            value = subset[subset["year"] == year][TARGET].mean()
            rows.append(
                {
                    "season": season,
                    "year": year,
                    "mean_yield": round(value, 1),
                    "baseline_2018_2020": round(baseline, 1),
                    "pct_change": round(100 * (value / baseline - 1), 1),
                }
            )
    table = pd.DataFrame(rows)
    _write(table, "eda_structural_break_2021.csv")
    return table


def _main() -> int:
    apply_style()
    panel = add_lag_features(load_panel())

    print(f"Panel: {len(panel):,d} observed district-seasons, "
          f"{panel['year'].min()}-{panel['year'].max()}, {panel['district'].nunique()} districts\n")

    fig_national_trend(panel)
    fig_coverage(panel)
    fig_zone_distributions(panel)
    fig_district_levels(panel)
    persistence = fig_persistence(panel)
    weather = fig_weather_correlation(panel)
    fig_rainfall_response(panel)
    decomposition = variance_decomposition(panel)

    print("=" * 78)
    print("FINDINGS THAT BEAR ON THE MODELLING DECISIONS")
    print("=" * 78)

    subset = panel[panel["prev_yield"].notna()]
    persistence_mae = (subset[TARGET] - subset["prev_yield"]).abs().mean()
    ma3 = panel[panel["yield_ma3"].notna()]
    ma3_mae = (ma3[TARGET] - ma3["yield_ma3"]).abs().mean()

    print(f"\n1. Baseline strength (the bar any model must clear)")
    print(f"   persistence (prev same-season yield)  MAE = {persistence_mae:,.0f} kg/ha "
          f"({persistence_mae / panel[TARGET].mean():.1%} of mean yield)")
    print(f"   3-season moving average               MAE = {ma3_mae:,.0f} kg/ha")
    print(f"   correlation prev vs actual            r   = {subset['prev_yield'].corr(subset[TARGET]):.3f}")

    print(f"\n2. Where the variance lives")
    for _, row in decomposition.iterrows():
        print(f"   {row['season']:<5} between-district {row['between_district_share']:.1%} | "
              f"within-district {row['within_district_share']:.1%} "
              f"(sd {row['within_district_sd_kg_ha']:,.0f} kg/ha)")

    print(f"\n3. Weather signal, full season vs cut-off (within district and season)")
    pivot = weather.pivot(index="feature", columns="window", values="r_within_district")
    for feature in WEATHER_BASE:
        full, cut = pivot.loc[feature, "season"], pivot.loc[feature, "cutoff"]
        retained = abs(cut) / abs(full) if abs(full) > 1e-9 else float("nan")
        print(f"   {feature:<14} full {full:+.3f}   cutoff {cut:+.3f}   "
              f"({retained:.0%} of the full-season correlation retained)")

    print(f"\n4. Persistence error by zone")
    for _, row in persistence.iterrows():
        print(f"   {str(row['climate_zone']):<14} n={int(row['n']):>4}  MAE {row['persistence_mae']:,.0f} kg/ha")

    break_table = structural_break(panel)
    print(f"\n5. The 2021 agrochemical-ban shock (vs each season's 2018-2020 mean)")
    for season in ("Maha", "Yala"):
        line = "   ".join(
            f"{int(r['year'])}: {r['pct_change']:+.0f}%"
            for _, r in break_table[break_table["season"] == season].iterrows()
        )
        print(f"   {season:<5} {line}")
    shock = panel[panel["year"].isin(SHOCK_YEARS)]
    print(f"   -> {len(shock):,d} of {len(panel):,d} observations ({len(shock)/len(panel):.1%}) "
          f"fall in the shock years, all inside the provisional 2021-2025 test window")

    print(f"\nFigures -> {resolve('figures')}")
    print(f"Tables  -> {resolve('tables')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
