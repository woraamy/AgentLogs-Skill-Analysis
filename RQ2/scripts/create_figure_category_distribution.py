"""Figure 5 (category_dot_plot.pdf): each category's share of distinct skills, calls, sessions and repositories.

Shares of calls and sessions are averaged over repositories. A session or repository can use several categories. Reads
category_shares.csv, written by compute_stats_categories.py.
Run:  python RQ2/scripts/create_figure_category_distribution.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from shared_figure_style import CATEGORY_COLOURS, EDGE, GRAY, plt, save_figure, sns  # noqa: E402
from shared_tables import CATEGORIES, output_folder  # noqa: E402

MEASURES = [("skills_%", "Distinct skills", "o", False, 70), ("calls_%", "Calls", "o", True, 70),       # column, label, marker, filled, size
            ("sessions_%", "Sessions", "s", True, 62), ("repositories_%", "Repositories", "D", True, 56)]


def main() -> None:
    table = pd.read_csv(output_folder(__file__) / "category_shares.csv").set_index("category").loc[CATEGORIES]
    columns = [m[0] for m in MEASURES]
    y, colours = np.arange(len(CATEGORIES))[::-1], [CATEGORY_COLOURS[c] for c in CATEGORIES]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.hlines(y, table[columns].min(axis=1), table[columns].max(axis=1), color="#D9D9D9", linewidth=3, zorder=1)
    for column, _, marker, filled, size in MEASURES:
        plot = pd.DataFrame({"percent": table[column].to_numpy(), "y": y, "colour": colours})
        if filled:
            sns.scatterplot(data=plot, x="percent", y="y", hue="colour", palette={c: c for c in colours}, marker=marker, s=size,
                            edgecolor=EDGE, linewidth=0.7, legend=False, zorder=3, ax=ax)
        else:
            sns.scatterplot(data=plot, x="percent", y="y", marker=marker, s=size, color="white", edgecolor=colours, linewidth=1.8, zorder=2, ax=ax)
    handles = [Line2D([], [], marker=marker, linestyle="", markersize=np.sqrt(size), markerfacecolor=GRAY if filled else "white",
                      markeredgecolor=EDGE if filled else GRAY, markeredgewidth=0.7 if filled else 1.8, label=label)
               for _, label, marker, filled, size in MEASURES]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, columnspacing=1.0, handletextpad=0.2, borderaxespad=0.2)
    ax.set_yticks(y, CATEGORIES)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(CATEGORIES) - 0.4)
    ax.set_xlim(0, 56)
    ax.set_xlabel("Share (%)")
    ax.set_ylabel("")
    save_figure(fig, __file__, "category_dot_plot")


if __name__ == "__main__":
    main()
