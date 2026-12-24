"""Figure 9 (timing_all_and_length_bands.pdf): mean position of skill calls by category, over all sessions and inside the
session-length bands, with 95% bootstrap intervals over repositories. Dashed line: all categories of the panel.

Reads category_timing.csv, written by compute_stats_category_timing.py.
Run:  python RQ2/scripts/create_figure_category_timing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared_figure_style import CATEGORY_COLOURS, EDGE, GRAY, panel_name, plt, save_figure, sns  # noqa: E402
from shared_tables import CATEGORIES, output_folder  # noqa: E402

PANELS = {"all": "(a) All lengths", "<100": "(b) Under 100 entries", "100-499": "(c) 100–499 entries", "500-999": "(d) 500–999 entries",
          "1000+": "(e) 1,000+ entries"}


def main() -> None:
    table = pd.read_csv(output_folder(__file__) / "category_timing.csv").query("measure == 'position'")
    y = np.arange(len(CATEGORIES))[::-1].astype(float)
    fig = plt.figure(figsize=(14.0, 3.6))
    grid = fig.add_gridspec(1, 6, width_ratios=[1, 0.06, 1, 1, 1, 1], wspace=0.16)
    axes = [fig.add_subplot(grid[0, 0])]
    axes += [fig.add_subplot(grid[0, column], sharey=axes[0]) for column in range(2, 6)]
    for ax, (band, name) in zip(axes, PANELS.items()):
        rows = table[table.band == band].set_index("category")
        plot = rows.loc[CATEGORIES].assign(y=y).reset_index()
        ax.axvline(rows.value["all"], color=GRAY, linewidth=0.9, linestyle="--", zorder=1)
        ax.errorbar(plot.value, plot.y, xerr=[plot.value - plot.low, plot.high - plot.value], fmt="none", ecolor=EDGE, elinewidth=1.0,
                    capsize=3, capthick=1.0, zorder=2)
        sns.scatterplot(data=plot, x="value", y="y", hue="category", hue_order=CATEGORIES, palette=CATEGORY_COLOURS, s=49, edgecolor=EDGE,
                        linewidth=0.7, legend=False, zorder=3, ax=ax)
        ax.set_xlim(0, 0.53)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5], ["0", "", "0.2", "", "0.4", ""])
        ax.set_xlabel("Mean position")
        ax.set_ylabel("")
        ax.tick_params(axis="y", length=0, labelleft=ax is axes[0])
        panel_name(ax, name, y=-0.27)
    axes[0].set_yticks(y, CATEGORIES)
    axes[0].set_ylim(-0.6, len(CATEGORIES) - 0.4)
    save_figure(fig, __file__, "timing_all_and_length_bands")


if __name__ == "__main__":
    main()
