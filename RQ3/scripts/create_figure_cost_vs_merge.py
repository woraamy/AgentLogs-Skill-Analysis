"""Figure 10 (cost_vs_merge.pdf): (a) output and (b) input tokens per session, and (c) merge rate per task.

RQ3 discusses panel c and RQ4 panels a and b, so the figure is saved in the figures folder of both.

A box holds one value per repository (its median token count, or its merge rate) for the repositories with at least five
skill-using and five non-skill sessions with token counts (a, b) or tasks with a merged or closed PR (c). Boxes:
quartiles; line: median; diamond: mean (c only); whiskers: 5th and 95th percentiles.
Run:  python RQ3/scripts/create_figure_cost_vs_merge.py
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_figure_style import BLUE, EDGE, ORANGE, SAT, log_axis, panel_name, plt, save_figure, sns  # noqa: E402
from shared_statistics import per_repository  # noqa: E402
from shared_tables import outcome_sessions, outcome_tasks, output_folder  # noqa: E402

GROUPS = {"a": "Skill-using", "b": "Non-skill"}


def main() -> None:
    s = outcome_sessions()
    t = outcome_tasks(s).query("main")
    s = s[s.main & s.has_tokens]
    panels = [(s, "tokens_out", "ratio", "Output tokens", "(a) Output tokens per session"), (s, "tokens_in", "ratio", "Input tokens", "(b) Input tokens per session"),
              (t, "merged", "rate", "Merge rate (%)", "(c) Merge rate per task")]
    names, values = list(GROUPS.values()), []
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"wspace": 0.38})
    for ax, (frame, metric, how, label, name) in zip(axes, panels):
        data = per_repository(frame, metric, how)[["a", "b"]].rename(columns=GROUPS).melt(var_name="group", value_name="value", ignore_index=False)
        values.append(data.assign(metric=metric).reset_index())
        sns.boxplot(data=data, x="group", y="value", hue="group", order=names, hue_order=names, palette=[BLUE, ORANGE], saturation=SAT, width=0.55,
                    whis=(5, 95), showfliers=False, legend=False, ax=ax, linecolor=EDGE, linewidth=0.9, medianprops={"linewidth": 1.4}, showmeans=how == "rate",
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": EDGE, "markersize": 6})
        if how == "ratio":
            log_axis(ax)
        else:
            ax.set_ylim(0, 105)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xlabel("")
        ax.set_ylabel(label)
        panel_name(ax, name)
    pd.concat(values)[["metric", "repository", "group", "value"]].to_csv(output_folder(__file__) / "cost_vs_merge.csv", index=False, float_format="%.6g")
    pdf = save_figure(fig, __file__, "cost_vs_merge")
    copy = pdf.parents[2] / "RQ4" / "figures" / pdf.name
    copy.parent.mkdir(exist_ok=True)
    shutil.copy(pdf, copy)


if __name__ == "__main__":
    main()
