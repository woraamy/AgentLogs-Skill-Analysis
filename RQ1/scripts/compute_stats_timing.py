"""RQ1, Finding 3: when agents call skills in a session, and which tools they call around them (numbers behind Figure 3).

Position = entry index of the call / last entry index of the session. Work step = any tool call other than environment
setup and skill calls. Medians are over the repositories with at least five skill sessions.
Writes timing.json, call_position_by_tenth.csv and nearest_tools.csv.
Run:  python RQ1/scripts/compute_stats_timing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from shared_statistics import MIN_UNITS, summary  # noqa: E402
from shared_tables import LENGTH_BANDS, SETUP_TOOLS, first_call_and_work, output_folder, read, save_results, study_calls, study_sessions  # noqa: E402


def nearest_tools(calls: pd.DataFrame) -> pd.DataFrame:
    """The tools called at the nearest earlier and nearest later log entry with a tool call. Parallel tools at one entry share
    the call's weight; the result is the mean over repositories of the % of the repository's skill calls."""
    tools = read("tool_calls.parquet", columns=["session_id", "entry_index", "tool_name"])
    tools = tools[tools.session_id.isin(calls.session_id)].astype({"entry_index": "int64"})
    entries = tools[["session_id", "entry_index"]].drop_duplicates().sort_values("entry_index", kind="stable")
    focal = calls[["session_id", "repository", "entry_index"]].reset_index(names="call").astype({"entry_index": "int64"})
    focal = focal.sort_values("entry_index", kind="stable")
    entries["neighbour"] = entries.entry_index
    rows = []
    for side, direction in (("before", "backward"), ("after", "forward")):
        near = pd.merge_asof(focal, entries, on="entry_index", by="session_id", direction=direction, allow_exact_matches=False)
        near = near.merge(tools.rename(columns={"entry_index": "neighbour"}), on=["session_id", "neighbour"], how="left")
        near["tool_name"] = near.tool_name.fillna("<none>")
        near["weight"] = 1 / near.groupby("call").tool_name.transform("size")
        share = near.pivot_table(index="repository", columns="tool_name", values="weight", aggfunc="sum", fill_value=0)
        share = 100 * share.div(focal.groupby("repository").size(), axis=0).mean()
        rows.append(share.sort_values(ascending=False).rename("percent").rename_axis("tool").reset_index().assign(side=side))
    return pd.concat(rows)[["side", "tool", "percent"]]


def by_tenth(frame: pd.DataFrame, position: str) -> np.ndarray:
    """Mean over repositories of the % of the repository's calls in each tenth of the session."""
    tenth = np.minimum((10 * frame[position]).astype(int), 9)
    return 100 * pd.crosstab(frame.repository, tenth, normalize="index").reindex(columns=range(10), fill_value=0).mean().to_numpy()


def main() -> None:
    s = study_sessions()
    calls = study_calls(s)
    first = first_call_and_work(s, calls)
    size = first.groupby("repository").size()
    enough = size.index[size >= MIN_UNITS]
    active, active_calls = first[first.repository.isin(enough)], calls[calls.repository.isin(enough)]
    g = active.groupby("repository")

    results = {
        "position of the first skill call, % of the session (median session of each repository)": summary(100 * g.first_position.median()),
        "% of first skill calls in the first third": summary(100 * g.first_third.mean()),
        "% of first skill calls before any work step": summary(100 * g.before_work.mean()),
        "% of first skill calls before any work step, repositories with 50+ sessions": summary(
            100 * g.before_work.mean()[lambda v: v.index.isin(s.repository.value_counts().loc[lambda c: c >= 50].index)]),
        "% of skill calls in the last third": summary(
            100 * active_calls.assign(last=active_calls.relative_position >= 2 / 3).groupby("repository")["last"].mean()),
        "% of first skill calls in the first third, by session length": {}}
    for band in LENGTH_BANDS:
        h = active[active.length_band == band].groupby("repository").first_third
        results["% of first skill calls in the first third, by session length"][band] = summary(100 * h.mean()[h.size() >= MIN_UNITS])

    tools = nearest_tools(active_calls)
    results["nearest tool, % of skill calls"] = {side: h.head(6).set_index("tool").percent.to_dict() for side, h in tools.groupby("side")}

    platform = first[first.skill_source.eq("platform")]
    one = platform[platform.single_call & platform.request_kind.eq("prompt")]
    names = calls[calls.skill_source.eq("platform")].skill_name
    results["repositories with built-in or plugin skills only"] = {
        "skill calls": len(names), "calls to merge-branch": int(names.eq("merge-branch").sum()),
        "% of skill sessions with a single call": 100 * platform.single_call.mean(),
        "% of these single-call sessions labelled dev_operation": 100 * one.request_types.map(lambda v: "dev_operation" in v).mean()}
    results["% of entries in skill sessions without a timestamp"] = 100 * (1 - first.entries_with_timestamp.sum() / first.log_entries.sum())

    work = read("tool_calls.parquet", columns=["session_id", "tool_name"])
    others = work[~work.tool_name.isin([*SETUP_TOOLS, "skill"])].groupby("session_id").size()
    per_session = s.assign(others=s.session_id.map(others).fillna(0), calls=s.session_id.map(calls.groupby("session_id").size()))
    skill = per_session[per_session.skill]
    results["other tool calls per session"] = {
        "skill sessions (median session of each repository)": summary(skill.groupby("repository").others.median()[lambda v: v.index.isin(enough)]),
        "non-skill sessions (median session of each repository)": summary(per_session[~per_session.skill].groupby("repository").others.median()[lambda v: v.index.isin(enough)]),
        "Spearman, skill calls and other tool calls within skill sessions": float(spearmanr(skill.calls, skill.others).statistic)}

    out = output_folder(__file__)
    pd.DataFrame({"tenth": range(1, 11), "first_call": by_tenth(active, "first_position"),
                  "every_call": by_tenth(active_calls, "relative_position")}).to_csv(out / "call_position_by_tenth.csv", index=False)
    tools[tools.percent >= 0.05].to_csv(out / "nearest_tools.csv", index=False)
    save_results(__file__, results)


if __name__ == "__main__":
    main()
