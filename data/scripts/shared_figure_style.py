"""Style of the paper's figures: seaborn "ticks" theme, muted tab10 colours, no titles (the captions are in the paper).

The colours are already at seaborn's 0.75 saturation, so seaborn's bar, box and violin plots are called with saturation=1.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# matplotlib's tab10 at seaborn's default 0.75 saturation
BLUE, ORANGE, GREEN, RED, PURPLE, BROWN, PINK, GRAY = (
    "#3274A1", "#E1812C", "#3A923A", "#C03D3E", "#9372B2", "#845B53", "#D684BD", "#7F7F7F")
PALETTE = [BLUE, ORANGE, GREEN, RED, PURPLE, BROWN, PINK, GRAY]
EDGE = "#3F3F3F"  # box, whisker and median lines

CATEGORY_COLOURS = {"Code Generation": BLUE, "Debug & Analysis": ORANGE, "Version Control": GREEN, "Infrastructure": RED, "Other": PURPLE}

SAT = 1  # seaborn saturation: the palette above is already desaturated

sns.set_theme(context="paper", style="ticks", palette=PALETTE, font="DejaVu Sans", rc={
    "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "legend.fontsize": 10.5, "legend.title_fontsize": 11,
    "axes.edgecolor": "#4D4D4D", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "legend.frameon": True, "legend.framealpha": 1.0, "legend.edgecolor": "#D9D9D9",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save_figure(fig, script: str, name: str) -> Path:
    """Write figures/<name>.pdf next to the scripts folder of the calling script."""
    path = Path(script).resolve().parents[1] / "figures" / f"{name}.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"-> {path.relative_to(path.parents[2])}")
    return path


def panel_name(ax, text: str, y: float = -0.15) -> None:
    """Name a panel under its axes, like a LaTeX subcaption: '(a) Output tokens per session'."""
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top", fontsize=13)


def thousands(x, _pos=None) -> str:
    """Compact tick labels for counts on a log axis: 500, 1k, 20k, 1M."""
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}k"
    return f"{x:g}"


COMPACT = FuncFormatter(thousands)


def log_axis(ax) -> None:
    """Log-scaled y axis with 1-2-5 ticks and compact labels (1k, 2k, 5k, 10k ...)."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(COMPACT)
    ax.yaxis.set_minor_formatter(NullFormatter())
