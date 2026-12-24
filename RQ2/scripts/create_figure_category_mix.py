"""Figure 7 (category_mix_by_trigger.pdf): category mix of classified skill calls in human-started and automated sessions.

Reads automation_category_mix.csv, written by compute_stats_automation.py.
Run:  python RQ2/scripts/create_figure_category_mix.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_figure_style import CATEGORY_COLOURS, EDGE, panel_name, plt, save_figure, sns  # noqa: E402
from shared_tables import CATEGORIES, output_folder  # noqa: E402

SIDES = {"human": "Human-started", "automated": "Automated"}
PANELS = {"all repositories": "(a) All repositories", "github/gh-aw": "(b) github/gh-aw", "other repositories": "(c) Other repositories"}


def main() -> None:
    mix = pd.read_csv(output_folder(__file__) / "automation_category_mix.csv").query("percent > 0")
    mix["side"] = pd.Categorical(mix.side.map(SIDES), list(SIDES.values()))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (scope, name) in zip(axes, PANELS.items()):
        sns.histplot(data=mix[mix.scope == scope], x="side", weights="percent", hue="category", hue_order=CATEGORIES[::-1], palette=CATEGORY_COLOURS,
                     multiple="stack", discrete=True, shrink=0.6, alpha=1, edgecolor=EDGE, linewidth=0.8, legend=ax is axes[-1], ax=ax)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", length=0)
        panel_name(ax, name)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Share of classified calls (%)")
    sns.move_legend(axes[-1], "center left", bbox_to_anchor=(1.03, 0.5), title="Skill category")
    save_figure(fig, __file__, "category_mix_by_trigger")


if __name__ == "__main__":
    main()
