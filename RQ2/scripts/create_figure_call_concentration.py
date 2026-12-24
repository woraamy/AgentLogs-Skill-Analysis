"""Figure 6 (call_concentration_violin.pdf): each skill's share of its side's calls in human-started and automated sessions.

One violin per side: density of log10(share), cut at the data range. Dots: skills. Solid line: median; dashed lines:
quartiles. Reads automation_calls_per_skill.csv, written by compute_stats_automation.py.
Run:  python RQ2/scripts/create_figure_call_concentration.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import LogLocator  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from shared_figure_style import BLUE, EDGE, ORANGE, SAT, log_axis, panel_name, plt, save_figure, sns  # noqa: E402
from shared_tables import output_folder  # noqa: E402

SIDES = {"human": "Human-started", "automated": "Automated"}
PANELS = {"all repositories": "(a) All repositories", "github/gh-aw": "(b) github/gh-aw"}
HALF_WIDTH = 0.36


def dots(ax, x: float, percent: np.ndarray, seed: int = 20261106) -> None:
    """The skills, jittered inside the violin."""
    logs = np.log10(percent)
    density = gaussian_kde(logs, "scott")
    width = density(logs) * HALF_WIDTH / density(np.linspace(logs.min(), logs.max(), 400)).max()
    jitter = np.random.default_rng(seed).uniform(-0.8, 0.8, len(logs)) * width
    sns.scatterplot(x=x + jitter, y=percent, s=4, color=EDGE, alpha=0.45, linewidth=0, zorder=1.5, ax=ax)


def main() -> None:
    shares = pd.read_csv(output_folder(__file__) / "automation_calls_per_skill.csv")
    shares["label"] = shares.side.map(SIDES)
    labels = list(SIDES.values())
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (scope, name) in zip(axes, PANELS.items()):
        mine = shares[shares.scope == scope]
        sns.violinplot(data=mine, x="label", y="percent_of_side", hue="label", order=labels, hue_order=labels, palette=[BLUE, ORANGE], saturation=SAT,
                       log_scale=True, cut=0, bw_method="scott", density_norm="width", width=2 * HALF_WIDTH, inner="quart", linecolor=EDGE,
                       linewidth=0.8, legend=False, ax=ax)
        for i, line in enumerate(line for line in ax.lines if len(line.get_xdata()) == 2):    # first quartile, median, third quartile
            line.set(linestyle="-" if i % 3 == 1 else (0, (3, 2)), linewidth=1.4 if i % 3 == 1 else 1.0, zorder=3)
        for x, side in enumerate(SIDES):
            dots(ax, x, mine[mine.side == side].sort_values("calls", ascending=False, kind="stable").percent_of_side.to_numpy())
        ax.set_xlim(-0.6, 1.6)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", length=0)
        panel_name(ax, name)
    log_axis(axes[0])
    axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    axes[0].set_ylim(0.003, 100)
    axes[0].set_ylabel("Share of the side's calls (%)")
    save_figure(fig, __file__, "call_concentration_violin")


if __name__ == "__main__":
    main()
