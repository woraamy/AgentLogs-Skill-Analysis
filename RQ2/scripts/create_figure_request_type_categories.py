"""Figure 8 (intent_category_lift.pdf): which skill categories go with which request types.

Number: % of the request type's skill sessions that use the category. Colour: lift, on a log2 scale. Bold: the 95%
interval of the lift excludes 1. Reads request_type_categories.csv, written by compute_stats_request_type_categories.py.
Run:  python RQ2/scripts/create_figure_request_type_categories.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from shared_figure_style import BLUE, RED, plt, save_figure, sns  # noqa: E402
from shared_tables import CATEGORIES, REQUEST_TYPES, output_folder  # noqa: E402

COLOURS = LinearSegmentedColormap.from_list("lift", [BLUE, "#F4F4F4", RED])
TICKS = [0.5, 0.75, 1, 1.5, 2]


def main() -> None:
    table = pd.read_csv(output_folder(__file__) / "request_type_categories.csv").set_index(["request_type", "category"])
    grid = {column: table[column].unstack().reindex(index=REQUEST_TYPES, columns=CATEGORIES) for column in ("percent", "lift", "clear")}
    log_lift = np.log2(grid["lift"])
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    sns.heatmap(log_lift, cmap=COLOURS, vmin=-1, vmax=1, annot=grid["percent"].to_numpy(), fmt=".0f", annot_kws={"fontsize": 10.5},
                cbar_kws={"fraction": 0.05, "pad": 0.03, "ticks": np.log2(TICKS)}, ax=ax)
    for text in ax.texts:   # cell (i, j) is centred at (j + 0.5, i + 0.5)
        j, i = (int(v) for v in text.get_position())
        text.set_color("white" if abs(log_lift.iat[i, j]) > 0.6 else "#1A1A1A")
        text.set_fontweight("bold" if grid["clear"].iat[i, j] else "normal")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(length=0)
    bar = ax.collections[0].colorbar
    bar.ax.set_yticklabels([f"{t:g}" for t in TICKS])
    bar.set_label("Lift over all requests")
    bar.outline.set(edgecolor="#4D4D4D", linewidth=0.8)
    save_figure(fig, __file__, "intent_category_lift")


if __name__ == "__main__":
    main()
