"""Shared chart style for the notebooks.

- Each context label has ONE fixed colour everywhere (colour follows the
  label, never its rank). Colours come from a palette validated for
  colour-blind separation; charts carry direct labels and a table is shown
  next to every chart, so colour is never the only cue.
- One quantity per chart; comparisons go in side-by-side panels.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
LABEL_COLOR = {"present": "#2a78d6", "absent": "#eb6834", "uncertain": "#1baf7a"}
LABELS = list(LABEL_COLOR)
SEQ = "#2a78d6"


def setup() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "figure.dpi": 110,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 10, "legend.frameon": False,
    })


def barh(values: pd.Series, title: str, xlabel: str = "", color: str = SEQ,
         fmt: str = "{:,.0f}", ax=None, height_per_bar: float = 0.26):
    """Horizontal bars, largest on top, value labelled at the bar end."""
    values = values.sort_values()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(1.6, height_per_bar * len(values) + 0.8)))
    ax.barh(values.index.astype(str), values.values, color=color, height=0.62)
    ax.grid(axis="y", visible=False)
    span = values.max() if len(values) and values.max() > 0 else 1
    for y, v in enumerate(values.values):
        ax.text(v + span * 0.01, y, fmt.format(v), va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, span * 1.15)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return ax
