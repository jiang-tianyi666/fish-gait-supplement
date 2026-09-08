#!/usr/bin/env python
"""
Self-contained journal-quality matplotlib style for the intermittent-gait paper.

Design references: Zhu et al. (Tunabot, Sci. Robot. 2019) and White et al.
(Tunabot Flex, Bioinspir. Biomim. 2021) -- clean Helvetica, four-sided frame,
inward major+minor ticks, colour-blind-safe Okabe-Ito palette, vector PDF + PNG.

No external dependencies beyond numpy/matplotlib.  Import and call apply_style().
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---- colour-blind-safe palette (Okabe & Ito, 2008) ------------------------
PALETTE = {
    "blue":      "#0072B2",   # terminal-speed / no-idle envelope
    "vermillion":"#D55E00",   # with-idle envelope (the corrected curve)
    "green":     "#009E73",   # duty cycle
    "orange":    "#E69F00",   # peak highlight
    "purple":    "#CC79A7",
    "sky":       "#56B4E9",
    "ink":       "#1A1A1A",   # axis / text colour
    "cloud":     "#B8BEC6",   # reconstructed-window scatter (recedes)
}

def _pick_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Helvetica", "Arial", "Helvetica Neue", "DejaVu Sans"):
        if name in have:
            return name
    return "sans-serif"

def apply_style(base=8.0):
    """Apply the house style. `base` is the base font size in points."""
    fam = _pick_font()
    plt.rcParams.update({
        # typography
        "font.family":        fam,
        "font.size":          base,
        "axes.labelsize":     base,
        "axes.titlesize":     base,
        "xtick.labelsize":    base - 0.5,
        "ytick.labelsize":    base - 0.5,
        "legend.fontsize":    base - 1.0,
        "mathtext.fontset":   "dejavusans",
        "axes.unicode_minus": False,
        # colour
        "text.color":         PALETTE["ink"],
        "axes.labelcolor":    PALETTE["ink"],
        "axes.edgecolor":     PALETTE["ink"],
        "xtick.color":        PALETTE["ink"],
        "ytick.color":        PALETTE["ink"],
        # frame: four sides, thin
        "axes.linewidth":     0.8,
        "axes.spines.top":    True,
        "axes.spines.right":  True,
        # ticks: inward, on all relevant sides, with minors
        "xtick.direction":    "in",
        "ytick.direction":    "in",
        "xtick.top":          True,
        "ytick.right":        True,
        "xtick.major.size":   3.2,
        "ytick.major.size":   3.2,
        "xtick.minor.size":   1.8,
        "ytick.minor.size":   1.8,
        "xtick.major.width":  0.8,
        "ytick.major.width":  0.8,
        "xtick.minor.width":  0.6,
        "ytick.minor.width":  0.6,
        "xtick.minor.visible":True,
        "ytick.minor.visible":True,
        "xtick.major.pad":    3.0,
        "ytick.major.pad":    3.0,
        # lines / legend
        "lines.solid_capstyle":"round",
        "legend.frameon":     False,
        "legend.handlelength":1.6,
        "legend.handletextpad":0.5,
        "legend.labelspacing":0.35,
        "legend.borderaxespad":0.3,
        # output
        "figure.dpi":         140,
        "savefig.dpi":        400,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype":       42,   # embed TrueType (editable text in Illustrator)
        "ps.fonttype":        42,
    })

def panel_label(ax, text, dx=-0.16, dy=1.02, size=10):
    """Bold panel tag (A, B, ...) in axes-fraction coords, top-left."""
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=size,
            fontweight="bold", va="bottom", ha="right", color=PALETTE["ink"])

def save(fig, name, outdir):
    import os
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
