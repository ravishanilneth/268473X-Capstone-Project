"""Renders the component-level system architecture diagram.

Figure 12 gives the layered overview of the method. This figure shows how the
implemented system runs: the data sources, the modules of the
pipeline, the data stores through which those modules communicate, the model
and report artefacts they produce, and the Streamlit application that reads
those artefacts to serve forecasts.

Writes ``reports/figures/fig13_system_architecture.png`` (300 dpi) and a vector
PDF of the same figure.

Run directly::

    python -m src.visualization.system_architecture
"""

from __future__ import annotations

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from src.config import resolve
from src.visualization.style import apply_style

PAGE = "#ffffff"
INK = "#1b1f24"
INK_SOFT = "#4a5058"
INK_FAINT = "#7b828b"
EDGE = "#c9ced4"
ARROW = "#5d646d"
MONO = "DejaVu Sans Mono"

SOURCE = ("#3b6ea5", "#eef3f9")
PIPELINE = ("#2f8a7a", "#f3f8f7")
STORE = ("#6a5aa8", "#f2f0f9")
MODEL = ("#c0692b", "#fbf2eb")
SERVE = ("#1f3b5c", "#eef1f5")

FIG_W, FIG_H = 20.0, 11.2

# Five shared rows; every column places its boxes on these centres.
ROWS = [8.05, 7.0, 5.95, 4.9, 3.85]
BOX_H = 0.80
STORE_TOP, STORE_BOTTOM = 8.45, 3.45

# Column left edges and widths.
COL = {
    "sources": (0.45, 2.25),
    "ingest": (3.25, 1.95),
    "store_a": (5.65, 1.30),
    "process": (7.40, 2.15),
    "store_b": (10.00, 1.30),
    "model": (11.75, 2.35),
    "store_c": (14.55, 1.40),
    "serve": (16.50, 3.05),
}


def _right(col: str) -> float:
    x, w = COL[col]
    return x + w


def _box(ax, col, y, name, desc, colours, mono=True, highlight=False, x=None, w=None):
    x0, width = COL[col] if x is None else (x, w)
    accent, _ = colours
    ax.add_patch(patches.FancyBboxPatch(
        (x0, y - BOX_H / 2), width, BOX_H, boxstyle="round,pad=0,rounding_size=0.06",
        linewidth=1.5 if highlight else 0.9, edgecolor=accent if highlight else EDGE,
        facecolor="#ffffff", zorder=3))
    ax.add_patch(patches.Rectangle((x0, y - BOX_H / 2 + 0.06), 0.05, BOX_H - 0.12,
                                   linewidth=0, facecolor=accent, zorder=4))
    cx = x0 + width / 2 + 0.03
    ax.text(cx, y + 0.15, name, ha="center", va="center", fontsize=9.2,
            fontweight="bold", color=accent if highlight else INK,
            family=MONO if mono else None, zorder=5)
    ax.text(cx, y - 0.16, desc, ha="center", va="center", fontsize=7.7,
            color=INK_SOFT, linespacing=1.25, zorder=5)


def _cylinder(ax, x, w, y0, y1, title, lines, colours):
    accent, tint = colours
    eh = 0.32
    cx = x + w / 2
    ax.add_patch(patches.Ellipse((cx, y0 + eh / 2), w, eh, facecolor=tint,
                                 edgecolor=accent, linewidth=1.0, zorder=3))
    ax.add_patch(patches.Rectangle((x, y0 + eh / 2), w, y1 - y0 - eh, facecolor=tint,
                                   linewidth=0, zorder=3))
    for xs in (x, x + w):
        ax.plot([xs, xs], [y0 + eh / 2, y1 - eh / 2], color=accent, linewidth=1.0, zorder=4)
    ax.add_patch(patches.Ellipse((cx, y1 - eh / 2), w, eh, facecolor="#ffffff",
                                 edgecolor=accent, linewidth=1.0, zorder=4))
    mid = (y0 + y1) / 2 - 0.05
    ax.text(cx, mid + 0.28, title, ha="center", va="center", fontsize=9,
            fontweight="bold", color=accent, family=MONO, zorder=5)
    ax.text(cx, mid - 0.12, lines, ha="center", va="top", fontsize=7.5,
            color=INK_SOFT, linespacing=1.35, zorder=5)


def _arrow(ax, start, end, dashed=False, both=False, colour=ARROW, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="<|-|>" if both else "-|>", mutation_scale=11,
        linewidth=1.1, color=colour, linestyle=(0, (4, 3)) if dashed else "-",
        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1, zorder=6))


def _group(ax, x0, y0, x1, y1, label, colours, dashed=False):
    accent, tint = colours
    ax.add_patch(patches.FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
        linewidth=1.0, edgecolor=accent, facecolor=tint,
        linestyle=(0, (5, 3)) if dashed else "-", zorder=1))
    ax.text(x0 + 0.2, y1 - 0.26, label, ha="left", va="center", fontsize=10.5,
            fontweight="bold", color=accent, zorder=2)


def _header(ax, col, text):
    x, w = COL[col]
    ax.text(x + w / 2, 8.95, text, ha="center", va="center", fontsize=8.4,
            color=INK_FAINT, fontweight="bold", linespacing=1.2, zorder=2)


def build() -> None:
    apply_style()
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAGE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")

    ax.text(0.45, 10.72, "PaddyPredict — System Architecture (component view)",
            ha="left", va="center", fontsize=17, fontweight="bold", color=INK)
    ax.text(0.45, 10.35,
            "How the implemented system runs: a pipeline turns public records into a "
            "trained ensemble and report tables, which the web application reads to serve forecasts",
            ha="left", va="center", fontsize=10, color=INK_SOFT)

    # Groups.
    _group(ax, 0.25, 3.15, 2.9, 9.75, "Data sources", SOURCE)
    _group(ax, 3.05, 3.15, 16.15, 9.75,
           "Processing pipeline", PIPELINE)
    _group(ax, 16.3, 3.15, 19.75, 9.75, "Online serving", SERVE)

    for col, text in [("ingest", "INGESTION\nsrc/data"), ("store_a", "RAW AND\nINTERIM DATA"),
                      ("process", "PREPROCESSING AND\nFEATURES"),
                      ("store_b", "PROCESSED\nDATA"), ("model", "MODELLING AND\nEVALUATION"),
                      ("store_c", "ARTEFACTS")]:
        _header(ax, col, text)

    # Data sources and their ingestion modules, row by row.
    sources = [
        ("DCS Sri Lanka", "Paddy statistics,\nExcel tables"),
        ("CHIRPS", "ClimateSERV API,\ndaily rainfall"),
        ("NASA POWER", "REST API, daily\ntemperature, humidity"),
        ("NOAA PSL", "NINO3.4 anomaly,\nmonthly text file"),
        ("Reference layers", "District boundaries,\nagro-ecological zones"),
    ]
    ingest = [
        ("dcs.py", "Parse and reshape\nyield tables"),
        ("chirps.py", "Fetch district\nrainfall series"),
        ("power.py", "Fetch grid-cell\nweather series"),
        ("enso.py", "Parse NINO3.4,\nseasonal windows"),
        ("spatial.py", "Area weights\nper district"),
    ]
    store_a_left = COL["store_a"][0]
    for y, (s_name, s_desc), (i_name, i_desc) in zip(ROWS, sources, ingest):
        _box(ax, "sources", y, s_name, s_desc, SOURCE, mono=False)
        _box(ax, "ingest", y, i_name, i_desc, PIPELINE)
        _arrow(ax, (_right("sources"), y), (COL["ingest"][0], y))
        _arrow(ax, (_right("ingest"), y), (store_a_left, y))

    _cylinder(ax, *COL["store_a"], STORE_BOTTOM, STORE_TOP, "data/raw",
              "cached\ndownloads", STORE)
    ax.text(COL["store_a"][0] + COL["store_a"][1] / 2, 5.05, "data/interim", ha="center",
            va="center", fontsize=9, fontweight="bold", color=STORE[0], family=MONO, zorder=5)
    ax.text(COL["store_a"][0] + COL["store_a"][1] / 2, 4.8,
            "daily weather,\nDCS panel,\nENSO series,\nintegrated panel", ha="center",
            va="top", fontsize=7.5, color=INK_SOFT, linespacing=1.35, zorder=5)

    # Preprocessing and feature modules.
    process = [
        ("preprocessing.py", "Integrate and clean the\ndistrict-season panel"),
        ("audit.py", "Independent re-check of\nparsing, joins and lags"),
        ("weather.py", "Rainfall, heat and dry-spell\nindices to the cut-off"),
        ("build.py", "Yield lags, trends,\nleakage control"),
        ("outliers.py", "Outlier investigation\nand removal experiment"),
    ]
    store_b_left = COL["store_b"][0]
    for y, (name, desc) in zip(ROWS, process):
        _box(ax, "process", y, name, desc, PIPELINE)
        _arrow(ax, (_right("store_a"), y), (COL["process"][0], y))
        if name not in ("audit.py", "outliers.py"):
            _arrow(ax, (_right("process"), y), (store_b_left, y))
        else:
            _arrow(ax, (_right("process"), y), (store_b_left, y), dashed=True, colour=INK_FAINT)

    _cylinder(ax, *COL["store_b"], STORE_BOTTOM, STORE_TOP, "data/\nprocessed",
              "\nmodelling_\nframe.csv\n\none row per\ndistrict,\nseason, year",
              STORE)

    # Modelling and evaluation.
    model = [
        ("estimators.py", "Huber, Bayesian ridge,\nXGBoost, LightGBM", False),
        ("ensemble.py", "Equal-weight ensemble;\nrefit and save", True),
        ("backtest.py · metrics.py", "Rolling-origin backtest,\npaired bootstrap", False),
        ("uncertainty.py · horizon.py", "Conformal intervals,\npublish horizon", False),
        ("explain.py", "SHAP and permutation\nimportance", False),
    ]
    for y, (name, desc, hl) in zip(ROWS, model):
        _box(ax, "model", y, name, desc, MODEL, highlight=hl)
        _arrow(ax, (_right("store_b"), y), (COL["model"][0], y))

    # Artefact stores: the model bundle and the report tables.
    mx, mw = COL["store_c"]
    models_bottom, tables_top = 6.45, 6.15
    _cylinder(ax, mx, mw, models_bottom, STORE_TOP, "models/",
              "final_ensemble\n.joblib\nmetrics.json", MODEL)
    _cylinder(ax, mx, mw, STORE_BOTTOM, tables_top, "reports/",
              "tables/ (76)\nforecasts,\nintervals,\nimportance\nfigures/", MODEL)
    _arrow(ax, (_right("model"), ROWS[1]), (mx, ROWS[1]))
    _arrow(ax, (COL["model"][0] + COL["model"][1] / 2, ROWS[0] - BOX_H / 2),
           (COL["model"][0] + COL["model"][1] / 2, ROWS[1] + BOX_H / 2))
    for y in ROWS[2:]:
        _arrow(ax, (_right("model"), y), (mx, y))

    # Online serving.
    sx, sw = COL["serve"]
    ax.add_patch(patches.FancyBboxPatch(
        (sx, 7.55), sw, 1.15, boxstyle="round,pad=0,rounding_size=0.08",
        linewidth=0.9, edgecolor=EDGE, facecolor="#ffffff", zorder=3))
    ax.text(sx + sw / 2, 8.33, "User", ha="center", va="center", fontsize=9.6,
            fontweight="bold", color=INK, zorder=5)
    ax.text(sx + sw / 2, 7.93, "Planner or analyst,\nin a web browser", ha="center",
            va="center", fontsize=7.9, color=INK_SOFT, linespacing=1.25, zorder=5)

    app_y0, app_y1 = 4.75, 6.95
    ax.add_patch(patches.FancyBboxPatch(
        (sx, app_y0), sw, app_y1 - app_y0, boxstyle="round,pad=0,rounding_size=0.08",
        linewidth=1.5, edgecolor=SERVE[0], facecolor="#ffffff", zorder=3))
    ax.text(sx + sw / 2, 6.66, "streamlit_app.py", ha="center", va="center", fontsize=9.6,
            fontweight="bold", color=SERVE[0], family=MONO, zorder=5)
    ax.text(sx + sw / 2, 6.38, "Streamlit web application", ha="center", va="center",
            fontsize=8, color=INK_SOFT, zorder=5)
    for i, tab in enumerate(["National forecast", "District forecast", "About the model"]):
        ty = 5.98 - i * 0.36
        ax.add_patch(patches.FancyBboxPatch(
            (sx + 0.3, ty - 0.14), sw - 0.6, 0.28, boxstyle="round,pad=0,rounding_size=0.05",
            linewidth=0, facecolor=SERVE[1], zorder=4))
        ax.text(sx + sw / 2, ty, tab, ha="center", va="center", fontsize=7.9,
                color=SERVE[0], zorder=5)
    ax.text(sx + sw / 2, 4.97, "cached loaders for model and tables", ha="center",
            va="center", fontsize=7.2, color=INK_FAINT, style="italic", zorder=5)

    half = (sw - 0.15) / 2
    _box(ax, "serve", ROWS[4], "forecast.py", "Forecast seasons\nnot yet published",
         SERVE, x=sx, w=half)
    _box(ax, "serve", ROWS[4], "explain.py", "Per-forecast\nexplanation",
         SERVE, x=sx + half + 0.15, w=half)

    _arrow(ax, (sx + sw / 2, 7.55), (sx + sw / 2, app_y1), both=True)
    ax.text(sx + sw / 2 + 0.1, 7.25, "HTTP · select district,\nseason, year", ha="left",
            va="center", fontsize=7, color=INK_FAINT, linespacing=1.2, zorder=6)
    for cx in (sx + half / 2, sx + half + 0.15 + half / 2):
        _arrow(ax, (cx, app_y0), (cx, ROWS[4] + BOX_H / 2), both=True)

    # Artefacts are read by the application at runtime (dashed).
    _arrow(ax, (mx + mw, 7.3), (sx, 6.65), dashed=True, colour=SERVE[0])
    _arrow(ax, (mx + mw, 5.0), (sx, 5.25), dashed=True, colour=SERVE[0])

    # Processed and interim data are also read at start-up, routed beneath the pipeline.
    bus_y = 2.85
    for col in ("store_a", "store_b"):
        x, w = COL[col]
        ax.plot([x + w / 2, x + w / 2], [STORE_BOTTOM, bus_y], color=SERVE[0],
                linewidth=1.1, linestyle=(0, (4, 3)), zorder=6)
    target_x = sx + half / 2
    ax.plot([COL["store_a"][0] + COL["store_a"][1] / 2, target_x], [bus_y, bus_y],
            color=SERVE[0], linewidth=1.1, linestyle=(0, (4, 3)), zorder=6)
    _arrow(ax, (target_x, bus_y), (target_x, ROWS[4] - BOX_H / 2), dashed=True,
           colour=SERVE[0])
    ax.text(11.4, bus_y - 0.2, "integrated panel and modelling frame, read by the application",
            ha="center", va="center", fontsize=7.6, color=SERVE[0], style="italic")

    # Cross-cutting foundations.
    foundations = [
        ("config.yaml · src/config.py", "Every path, season boundary,\ncut-off date and seed"),
        ("run_all.py", "Runs stages 1–12 in order\nfrom the committed raw data"),
        ("tests/  (pytest)", "179 tests, including\n18 leakage guards"),
        ("notebooks/ 01–09", "Analysis narrative using\nthe same src modules"),
        ("docs/DECISIONS.md", "29 recorded design\ndecisions"),
    ]
    fx0, fx1, fgap = 0.25, 19.75, 0.2
    fw = (fx1 - fx0 - fgap * (len(foundations) - 1)) / len(foundations)
    ax.text(0.25, 2.22, "SHARED FOUNDATIONS", ha="left", va="center", fontsize=8.4,
            color=INK_FAINT, fontweight="bold")
    for i, (name, desc) in enumerate(foundations):
        x = fx0 + i * (fw + fgap)
        ax.add_patch(patches.FancyBboxPatch(
            (x, 1.05), fw, 0.92, boxstyle="round,pad=0,rounding_size=0.06",
            linewidth=0.9, edgecolor=EDGE, facecolor="#f7f8fa", zorder=3))
        ax.text(x + fw / 2, 1.68, name, ha="center", va="center", fontsize=9,
                fontweight="bold", color=INK, family=MONO, zorder=5)
        ax.text(x + fw / 2, 1.33, desc, ha="center", va="center", fontsize=7.7,
                color=INK_SOFT, linespacing=1.25, zorder=5)

    # Legend.
    handles = [
        Line2D([0], [0], color=ARROW, linewidth=1.2, label="Batch data flow (pipeline run)"),
        Line2D([0], [0], color=SERVE[0], linewidth=1.2, linestyle=(0, (4, 3)),
               label="Read by the application at runtime"),
        Line2D([0], [0], color=INK_FAINT, linewidth=1.2, linestyle=(0, (4, 3)),
               label="Check or experiment (writes report tables)"),
        patches.Patch(facecolor=STORE[1], edgecolor=STORE[0], label="Data store (CSV files)"),
        patches.Patch(facecolor="#ffffff", edgecolor=MODEL[0], linewidth=1.5,
                      label="Deployed component"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.25 / FIG_W, 0.45 / FIG_H),
              ncol=5, frameon=False, fontsize=8, handlelength=2.6, columnspacing=2.2)

    figures = resolve("figures")
    fig.savefig(figures / "fig13_system_architecture.png", dpi=300, facecolor=PAGE)
    fig.savefig(figures / "fig13_system_architecture.pdf", facecolor=PAGE)
    plt.close(fig)


if __name__ == "__main__":
    build()
    print(f"written -> {resolve('figures') / 'fig13_system_architecture.png'} (and .pdf)")
