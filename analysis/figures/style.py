"""Shared figure style: colorblind-safe palette, fonts, sizes, deterministic PDF/PNG output and
the "insufficient data" panel.

Palette: Okabe–Ito hues in an order validated for adjacent-pair CVD separation (deutan ΔE ≥ 9.6,
normal-vision ΔE ≥ 20 on white). Series identity is never color-alone: every series also gets
its own marker and line style. Colors follow the entity (``Palette.color(label)`` is fixed for a
label across all figures of one invocation), never its rank.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CATEGORICAL = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7"]
NEUTRAL = "#4D4D4D"  # reference lines (all-on-demand, zero)
MUTED = "#9A9A9A"  # dominated / context points
BAND = "#BDBDBD"
INK = "#1A1A1A"
INK_2 = "#555555"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1))]

COL_W = 3.4  # in, single column
FULL_W = 7.0  # in, double column


def apply() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E3E3E3",
        "grid.linewidth": 0.5,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "errorbar.capsize": 2,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "svg.hashsalt": "spotlab",
        "path.simplify": False,
    })


class Palette:
    """Stable label → (color, marker, linestyle). Labels beyond the 6 hues reuse hues with a
    different marker/linestyle (composite encoding), never generated hues."""

    def __init__(self, labels: Sequence[str] = ()):
        self._m: Dict[str, int] = {}
        for lab in sorted(set(map(str, labels))):
            self.index(lab)

    def index(self, label: str) -> int:
        label = str(label)
        if label not in self._m:
            self._m[label] = len(self._m)
        return self._m[label]

    def color(self, label: str) -> str:
        return CATEGORICAL[self.index(label) % len(CATEGORICAL)]

    def marker(self, label: str) -> str:
        return MARKERS[self.index(label) % len(MARKERS)]

    def linestyle(self, label: str):
        i = self.index(label)
        return LINESTYLES[(i // len(CATEGORICAL) + i) % len(LINESTYLES)] if i >= len(CATEGORICAL) else "-"

    def style(self, label: str) -> dict:
        return {"color": self.color(label), "marker": self.marker(label), "linestyle": self.linestyle(label)}


def insufficient(ax, message: str, title: str = None) -> None:
    """Replace a panel's content with a clear "insufficient data" notice."""
    ax.cla()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#CCCCCC")
        s.set_linestyle((0, (3, 2)))
    if title:
        ax.set_title(title, loc="left")
    ax.text(0.5, 0.56, "insufficient data", ha="center", va="center", fontsize=9, color=INK_2,
            fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.42, _wrap(message, 40), ha="center", va="top", fontsize=5.8, color=INK_2,
            transform=ax.transAxes)


def _wrap(s: str, n: int) -> str:
    import textwrap

    lines = textwrap.wrap(s, n)
    return "\n".join(lines[:6] + (["…"] if len(lines) > 6 else []))


def plain_log(ax, axis: str = "y") -> None:
    """Log axis with plain-number tick labels (also on minor ticks when the range is < 1 decade)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    a.set_major_formatter(fmt)
    a.set_minor_formatter(fmt if lo > 0 and hi / lo < 10 else NullFormatter())


def panel_label(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left")


def save(fig, out_dir: Path, name: str) -> List[str]:
    """Write ``name``.pdf and ``name``.png deterministically (no timestamps in metadata)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, meta in (("pdf", {"CreationDate": None, "ModDate": None, "Creator": "spotlab analysis", "Producer": None}),
                      ("png", {"Software": None})):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, metadata=meta)
        paths.append(p.name)
    plt.close(fig)
    return paths


def legend_below(fig, handles, labels, ncol: int = 3) -> None:
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.02),
                   handlelength=2.4, columnspacing=1.2)


def unique_legend(axes) -> tuple:
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l and not l.startswith("_") and l not in seen:
                seen[l] = h
    return list(seen.values()), list(seen.keys())


__all__ = ["apply", "Palette", "insufficient", "save", "panel_label", "legend_below", "unique_legend",
           "CATEGORICAL", "NEUTRAL", "MUTED", "BAND", "INK", "INK_2", "COL_W", "FULL_W", "itertools"]
