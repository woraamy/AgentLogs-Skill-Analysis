"""Figure 2 (rq1_skill_count_breadth.pdf): share of a repository's skills that agents ever call, by its number of skills.

Bar: median over repositories; error bar: first to third quartile. Reads repository_skill_counts.csv, written by
compute_stats_skill_count.py.
Run:  python RQ1/scripts/create_figure_skill_count_breadth.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_figure_style import BLUE, EDGE, SAT, plt, save_figure, sns  # noqa: E402
from shared_tables import output_folder  # noqa: E402

BANDS = ["1", "2–3", "4–9", "10–24", "25+"]


def main() -> None:
    held = pd.read_csv(output_folder(__file__) / "repository_skill_counts.csv", dtype={"band": str})
    held["band"] = held.band.str.replace("-", "–")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    sns.barplot(data=held, x="band", y="ever_called", order=BANDS, estimator="median", errorbar=("pi", 50), color=BLUE,
                saturation=SAT, width=0.6, edgecolor=EDGE, linewidth=0.8, capsize=0.15, err_kws={"color": EDGE, "linewidth": 1.0}, ax=ax)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Skills in the repository")
    ax.set_ylabel("Skills ever called (%)")
    save_figure(fig, __file__, "rq1_skill_count_breadth")


if __name__ == "__main__":
    main()
