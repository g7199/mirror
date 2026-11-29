"""Shared plotting style for the paper figures: vector output, serif type matching the
ACM template, restrained colour, and no chart junk. Import and call `use()` first."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One palette for the whole paper, colour-blind safe, ordered by how much the method
# is meant to stand out.
C = {"poisoned": "#9E9E9E", "retrain": "#4878A8", "signed": "#D08A3E",
     "mirror": "#B03A48", "alt": "#6A9E6A", "grey": "#666666"}
STYLE = {"poisoned": (C["poisoned"], (0, (1, 1.6)), "no repair"),
         "retrain": (C["retrain"], (0, (5, 2)), "retrain-partial"),
         "signed": (C["signed"], (0, (3, 1.4, 1, 1.4)), "signed-HT"),
         "mirror": (C["mirror"], "-", "MIRROR")}


def use():
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embed real glyphs, not type-3
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "grid.linewidth": 0.4, "lines.linewidth": 1.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#D8D8D8", "grid.alpha": 1.0,
        "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def finish(fig, path):
    fig.savefig(path, format="pdf")
    print("wrote", path)
