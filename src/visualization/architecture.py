"""Renders the system architecture diagram required for Milestone 2.

Drawn in code rather than a drawing tool so it regenerates with the project and
cannot drift out of date. Every box names the module that implements it, so the
diagram doubles as a map of the repository.

Run directly::

    python -m src.visualization.architecture
"""

from __future__ import annotations

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from src.visualization.style import ACCENT_DARK, apply_style, save  # noqa: F401  (style side-effect)
from src.visualization.style import BLUE, CLAY, INK_MUTED, INK_PRIMARY, INK_SECONDARY, RULE, SURFACE

BOX_W, BOX_H = 2.55, 0.62
GAP_Y = 0.95


def _box(ax, x, y, title, subtitle, *, fill=SURFACE, edge=RULE, accent=None, w=BOX_W):
    ax.add_patch(patches.FancyBboxPatch(
        (x - w / 2, y - BOX_H / 2), w, BOX_H,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.1, edgecolor=edge, facecolor=fill, zorder=2))
    if accent:
        ax.add_patch(patches.Rectangle(
            (x - w / 2, y - BOX_H / 2), 0.045, BOX_H,
            linewidth=0, facecolor=accent, zorder=3))
    ax.text(x, y + 0.10, title, ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=INK_PRIMARY, zorder=4)
    ax.text(x, y - 0.13, subtitle, ha="center", va="center",
            fontsize=6.6, color=INK_SECONDARY, zorder=4, family="monospace")


def _arrow(ax, x1, y1, x2, y2, *, style="-|>", color=INK_MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
        linewidth=1.0, color=color, zorder=1,
        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=3))


def build() -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(11.6, 8.4))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    ax.set_facecolor(SURFACE)

    def band(y, label):
        ax.text(0.18, y, label, fontsize=6.8, color=INK_MUTED, family="monospace",
                rotation=90, va="center", ha="center")

    source_x = (2.25, 4.75, 7.25, 9.75)
    narrow = 2.3

    # ---- sources -----------------------------------------------------------
    y = 7.9
    band(y, "SOURCES")
    _box(ax, source_x[0], y, "DCS Sri Lanka", "yield · extent 1979-2025", accent=BLUE, w=narrow)
    _box(ax, source_x[1], y, "CHIRPS", "0.05° daily rainfall", accent=BLUE, w=narrow)
    _box(ax, source_x[2], y, "NASA POWER", "temp · humidity · soil", accent=BLUE, w=narrow)
    _box(ax, source_x[3], y, "NOAA PSL", "NINO3.4 anomaly (ENSO)", accent=BLUE, w=narrow)

    # ---- collection --------------------------------------------------------
    y -= GAP_Y
    band(y, "COLLECT")
    _box(ax, source_x[0], y, "data/dcs.py", "parse · repair · validate", w=narrow)
    _box(ax, source_x[1], y, "data/chirps.py", "district polygons", w=narrow)
    _box(ax, source_x[2], y, "data/power.py", "28 cells · area-weighted", w=narrow)
    _box(ax, source_x[3], y, "data/enso.py", "seasonal windows", w=narrow)
    for x in source_x:
        _arrow(ax, x, 7.9 - BOX_H / 2, x, y + BOX_H / 2)

    # ---- integrate & clean -------------------------------------------------
    y -= GAP_Y
    band(y, "INTEGRATE")
    _box(ax, 5.2, y, "data/preprocessing.py · data/audit.py",
         "join district × season × year · flag invalid rows · audit", w=6.0)
    _box(ax, 10.35, y, "data/spatial.py", "boundaries · zones", w=1.8, accent=CLAY)
    for x in source_x[:3]:
        _arrow(ax, x, y + GAP_Y - BOX_H / 2, min(max(x, 2.6), 7.8), y + BOX_H / 2)
    _arrow(ax, 9.45, y, 8.2, y, rad=0.0)

    # ---- features ----------------------------------------------------------
    y -= GAP_Y
    band(y, "FEATURES")
    _box(ax, 3.0, y, "features/build.py", "within-district lags · leakage rule", w=3.1)
    _box(ax, 7.2, y, "features/weather.py", "agronomic indices · ENSO · cut-off", w=3.1)
    _arrow(ax, 4.0, y + GAP_Y - BOX_H / 2, 3.0, y + BOX_H / 2, rad=0.1)
    _arrow(ax, 6.4, y + GAP_Y - BOX_H / 2, 7.2, y + BOX_H / 2, rad=-0.1)
    # ENSO bypasses integration: it is national, attached as a feature.
    _arrow(ax, 8.95, y + 2 * GAP_Y - BOX_H / 2, 8.45, y + BOX_H / 2, rad=0.0)

    # ---- split -------------------------------------------------------------
    y -= GAP_Y
    band(y, "SPLIT")
    _box(ax, 5.2, y, "Rolling-origin backtest",
         "26 origins 1995-2020 · 2021+ ban years as stress test", w=5.6, accent=CLAY)
    _arrow(ax, 3.0, y + GAP_Y - BOX_H / 2, 4.2, y + BOX_H / 2, rad=-0.1)
    _arrow(ax, 7.2, y + GAP_Y - BOX_H / 2, 6.2, y + BOX_H / 2, rad=0.1)

    # ---- models ------------------------------------------------------------
    y -= GAP_Y
    band(y, "MODEL")
    _box(ax, 2.3, y, "Baselines", "persistence · 3-season MA", w=2.6)
    _box(ax, 5.2, y, "LR · RF · XGBoost", "models/search.py", w=2.6)
    _box(ax, 8.1, y, "Final ensemble", "models/ensemble.py · 4 members", w=2.6, accent=BLUE)
    for x in (2.3, 5.2, 8.1):
        _arrow(ax, 5.2, y + GAP_Y - BOX_H / 2, x, y + BOX_H / 2,
               rad=0.0 if x == 5.2 else (0.1 if x < 5.2 else -0.1))

    # ---- evaluation --------------------------------------------------------
    y -= GAP_Y
    band(y, "EVALUATE")
    _box(ax, 2.4, y, "evaluation/metrics.py", "MAE 306 · R² 0.720 · +7.3%", w=2.7, accent=BLUE)
    _box(ax, 5.2, y, "evaluation/uncertainty.py", "conformal intervals · horizon", w=2.7)
    _box(ax, 8.0, y, "explain.py", "permutation · SHAP", w=2.7)
    for x0, x1 in ((2.3, 2.4), (5.2, 2.4), (8.1, 5.2), (8.1, 8.0)):
        _arrow(ax, x0, y + GAP_Y - BOX_H / 2, x1, y + BOX_H / 2,
               rad=0.0 if x0 == x1 else (0.08 if x1 < x0 else -0.08))

    # ---- serve -------------------------------------------------------------
    y -= GAP_Y
    band(y, "SERVE")
    _box(ax, 5.2, y, "app/streamlit_app.py  ←  forecast.py",
         "district & national forecasts · intervals · explanations", w=6.4, accent=BLUE)
    for x in (2.4, 5.2, 8.0):
        _arrow(ax, x, y + GAP_Y - BOX_H / 2, x if x == 5.2 else (3.6 if x < 5.2 else 6.8),
               y + BOX_H / 2)

    # ---- side rail: guards -------------------------------------------------
    ax.add_patch(patches.FancyBboxPatch(
        (0.42, 1.05), 0.62, 5.35, boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.0, edgecolor=CLAY, facecolor="none", linestyle=(0, (3, 2)), zorder=1))
    ax.text(0.73, 3.7, "179 tests  ·  18 leakage guards  ·  run_all.py rebuilds offline",
            rotation=90, ha="center", va="center", fontsize=6.8, color=CLAY, family="monospace")
    ax.text(11.45, 0.42, "module paths under src/", ha="right", fontsize=6.4,
            color=INK_MUTED, family="monospace")

    ax.text(5.8, 0.42, "PaddyPredict — system architecture",
            ha="center", fontsize=10.5, fontweight="bold", color=INK_PRIMARY)
    ax.text(5.8, 0.15,
            "Scenario A: forecast issued at the mid-season cut-off, using only information available then",
            ha="center", fontsize=7.2, color=INK_SECONDARY)

    save(fig, "fig12_architecture.png")


if __name__ == "__main__":
    build()
    from src.config import resolve
    print(f"written -> {resolve('figures') / 'fig12_architecture.png'}")
