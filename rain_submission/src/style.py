"""Shared chart style for the rain notebooks (report figures, 300 dpi PNG)."""
import matplotlib.pyplot as plt
from pathlib import Path

BLUE, ORANGE, TEAL = "#2563B8", "#D45A13", "#0E9AA0"     # HKO / JMA / GFS, or main / second / third series
GREY, LIGHT, INK, MUTED = "#8a8f98", "#d9dde3", "#222222", "#666666"
SUMMER, WINTER = ORANGE, BLUE
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
RES = Path("results"); RES.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b5b9bf", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#eceef1", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
})

def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.show()
