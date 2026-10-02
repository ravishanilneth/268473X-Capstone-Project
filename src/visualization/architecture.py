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

    # ---- sources -----------------------------------------------------------
    y = 7.9
    band(y, "SOURCES")
    _box(ax, 2.2, y, "DCS Sri Lanka", "7 xlsx · yield, extent 1979-2025", accent=BLUE)
    _box(ax, 5.2, y, "CHIRPS", "0.05° rainfall · ClimateSERV", accent=BLUE)
    _box(ax, 8.2, y, "NASA POWER", "temp · humidity · soil wetness", accent=BLUE)

    # ---- collection --------------------------------------------------------
    y -= GAP_Y
    band(y, "COLLECT")
    _box(ax, 2.2, y, "src/dcs.py", "parse · repair typos · validate")
    _box(ax, 5.2, y, "src/chirps.py", "polygon request · cached")
    _box(ax, 8.2, y, "src/data_collection.py", "28 grid cells · area-weighted")
    for x in (2.2, 5.2, 8.2):
        _arrow(ax, x, 7.9 - BOX_H / 2, x, y + BOX_H / 2)

    # ---- reference ---------------------------------------------------------
    _box(ax, 10.5, y, "src/spatial.py", "polygons · zones", w=1.8, accent=CLAY)

    # ---- integrate & clean -------------------------------------------------
    y -= GAP_Y
    band(y, "INTEGRATE")
    _box(ax, 5.2, y, "src/preprocessing.py", "join district × season × year · clean", w=5.6)
    for x in (2.2, 5.2, 8.2):
        _arrow(ax, x, y + GAP_Y - BOX_H / 2, 5.2 if x != 5.2 else x, y + BOX_H / 2,
               rad=0.0 if x == 5.2 else (0.12 if x < 5.2 else -0.12))
    _arrow(ax, 10.5, y + GAP_Y - BOX_H / 2, 7.6, y + BOX_H / 2, rad=-0.18)

    # ---- features ----------------------------------------------------------
    y -= GAP_Y
    band(y, "FEATURES")
    _box(ax, 3.0, y, "src/features.py", "lags · scenarios · leakage guard", w=3.1)
    _box(ax, 7.2, y, "src/weather_features.py", "agronomic indices · windows", w=3.1)
    _arrow(ax, 5.2, y + GAP_Y - BOX_H / 2, 3.0, y + BOX_H / 2, rad=0.1)
    _arrow(ax, 5.2, y + GAP_Y - BOX_H / 2, 7.2, y + BOX_H / 2, rad=-0.1)

    # ---- split -------------------------------------------------------------
    y -= GAP_Y
    band(y, "SPLIT")
    _box(ax, 5.2, y, "Rolling-origin backtest", "26 origins · 2021+ held out", w=5.6, accent=CLAY)
    _arrow(ax, 3.0, y + GAP_Y - BOX_H / 2, 4.2, y + BOX_H / 2, rad=-0.1)
    _arrow(ax, 7.2, y + GAP_Y - BOX_H / 2, 6.2, y + BOX_H / 2, rad=0.1)

    # ---- models ------------------------------------------------------------
    y -= GAP_Y
    band(y, "MODEL")
    _box(ax, 2.3, y, "4 baselines", "persistence · MA3 · means", w=2.6)
    _box(ax, 5.2, y, "LR · RF · XGBoost", "src/models.py · src/train.py", w=2.6)
    _box(ax, 8.1, y, "Final ensemble", "src/final_model.py · 4 members", w=2.6, accent=BLUE)
    for x in (2.3, 5.2, 8.1):
        _arrow(ax, 5.2, y + GAP_Y - BOX_H / 2, x, y + BOX_H / 2,
               rad=0.0 if x == 5.2 else (0.1 if x < 5.2 else -0.1))

    # ---- evaluation --------------------------------------------------------
    y -= GAP_Y
    band(y, "EVALUATE")
    _box(ax, 3.0, y, "src/evaluate.py", "RQ1-RQ3 · SHAP · error analysis", w=3.1)
    _box(ax, 7.2, y, "src/metrics_report.py", "MAE 306 · R² 0.721 · 91.5%", w=3.1, accent=BLUE)
    for x0 in (2.3, 5.2, 8.1):
        _arrow(ax, x0, y + GAP_Y - BOX_H / 2, 3.0 if x0 < 5.2 else 7.2, y + BOX_H / 2,
               rad=0.08 if x0 < 5.2 else -0.08)

    # ---- serve -------------------------------------------------------------
    y -= GAP_Y
    band(y, "SERVE")
    _box(ax, 5.2, y, "app/streamlit_app.py", "district forecast · national outlook", w=5.6, accent=BLUE)
    _arrow(ax, 7.2, y + GAP_Y - BOX_H / 2, 5.2, y + BOX_H / 2, rad=-0.1)

    # ---- side rail: guards -------------------------------------------------
    ax.add_patch(patches.FancyBboxPatch(
        (0.42, 1.05), 0.62, 5.35, boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.0, edgecolor=CLAY, facecolor="none", linestyle=(0, (3, 2)), zorder=1))
    ax.text(0.73, 3.7, "83 tests  ·  16 leakage guards  ·  run_all.py reproduces in 91s",
            rotation=90, ha="center", va="center", fontsize=6.8, color=CLAY, family="monospace")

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
