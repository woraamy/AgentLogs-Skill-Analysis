"""Figure 4 (intent_skill_use_ratio.pdf): how often each request type uses skills, relative to all requests in the same
repositories (sessions), with 95% bootstrap intervals over repositories, on a log axis.

Reads request_type_skill_use.csv, written by compute_stats_request_types.py.
Run:  python RQ1/scripts/create_figure_request_type_skill_use.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402
from matplotlib.ticker import NullFormatter, NullLocator  # noqa: E402

from shared_figure_style import BLUE, EDGE, GRAY, plt, save_figure, sns  # noqa: E402
from shared_tables import output_folder  # noqa: E402


def main() -> None:
    plot = pd.read_csv(output_folder(__file__) / "request_type_skill_use.csv").query("unit == 'sessions'")
    plot = plot.sort_values("ratio").assign(y=range(len(plot)))   # lowest at the bottom
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.axvline(1, color=GRAY, linewidth=0.9, linestyle="--", zorder=1)
    ax.errorbar(plot.ratio, plot.y, xerr=[plot.ratio - plot.ratio_low, plot.ratio_high - plot.ratio], fmt="none", ecolor=EDGE,
                elinewidth=1.0, capsize=3, capthick=1.0, zorder=2)
    sns.scatterplot(data=plot, x="ratio", y="y", marker="o", s=49, color=BLUE, edgecolor=EDGE, linewidth=0.7, zorder=3, ax=ax)
    ax.set_yticks(plot.y, plot.request_type)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(plot) - 0.4)
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 1.5, 2]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.22, 2.2)
    ax.set_xlabel("Skill use relative to all requests")
    ax.set_ylabel("")
    save_figure(fig, __file__, "intent_skill_use_ratio")


if __name__ == "__main__":
    main()
