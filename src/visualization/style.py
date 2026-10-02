"""Shared matplotlib styling for every figure in the report.

One style, applied once, so figures read as a set rather than as eight
separately-styled plots. Colours are the validated categorical palette; the
three-slot subset used for climatic zones passes the all-pairs colour-vision
gates, which matters because several figures are scatters where any two series
can end up adjacent.

Note ``AQUA`` sits below 3:1 contrast against the surface, so every chart using
it carries a legend *and* its underlying table is written to
``reports/tables/`` - identity is never left to colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

# Non-interactive backend, set before pyplot is imported. Without this a batch
# run opens a Tk window and crashes on teardown ("main thread is not in main
# loop"), which makes the pipeline non-reproducible on a headless machine.
mpl.use("Agg")

import matplotlib.pyplot as plt

from src.config import resolve

# Categorical slots, in fixed order. Never cycled, never reassigned by rank.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
YELLOW, MAGENTA, GREEN, VIOLET, RED = "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"
SERIES = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED)

# Used by the architecture diagram, which needs a second accent for the
# reference and guard elements that sit outside the main data flow.
ACCENT_DARK = "#1d6b5a"
CLAY = ORANGE
RULE = "#dcdcd2"

# Chrome and ink.
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Colour follows the entity: a zone keeps its hue in every figure.
ZONE_COLORS = {"Wet": BLUE, "Intermediate": ORANGE, "Dry": AQUA}
ZONE_ORDER = ("Wet", "Intermediate", "Dry")

# Season is a two-level split; it takes the first two slots.
SEASON_COLORS = {"Maha": BLUE, "Yala": ORANGE}

SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def apply_style() -> None:
    """Install the report style globally."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlepad": 10,
            "axes.labelsize": 9,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.7,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "figure.dpi": 140,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def tidy(ax) -> None:
    """Recessive chrome: drop the top/right spines, keep a horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", visible=False)


def save(fig, name: str) -> Path:
    """Write a figure to ``reports/figures`` and close it."""
    path = resolve("figures") / name
    fig.savefig(path)
    plt.close(fig)
    return path
