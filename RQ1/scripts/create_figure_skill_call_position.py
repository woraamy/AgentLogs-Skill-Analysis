"""Figure 3 (rq1_skill_call_position.pdf): share of skill calls in each tenth of the session, first call against every call.

A point is the mean over the repositories with at least five skill sessions, so each line sums to 100%. Reads
call_position_by_tenth.csv, written by compute_stats_timing.py.
Run:  python RQ1/scripts/create_figure_skill_call_position.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_figure_style import BLUE, ORANGE, plt, save_figure, sns  # noqa: E402
from shared_tables import output_folder  # noqa: E402

SERIES = {"first_call": "First skill call per session", "every_call": "Every skill call"}


def main() -> None:
    table = pd.read_csv(output_folder(__file__) / "call_position_by_tenth.csv").rename(columns=SERIES)
    plot = table.melt("tenth", var_name="series", value_name="percent")
    names = list(SERIES.values())
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    sns.lineplot(data=plot, x="tenth", y="percent", hue="series", style="series", hue_order=names, style_order=names,
                 palette=[BLUE, ORANGE], markers=["o", "s"], dashes=False, errorbar=None, lw=1.8, ms=5.5, ax=ax)
    ax.set_xticks(range(1, 11), [f"{10 * (i - 1)}–{10 * i}" for i in range(1, 11)], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 45)
    ax.set_xlabel("Position in the session (% of log entries)")
    ax.set_ylabel("Skill calls (%)")
    sns.move_legend(ax, "upper right", title=None)
    save_figure(fig, __file__, "rq1_skill_call_position")


if __name__ == "__main__":
    main()
