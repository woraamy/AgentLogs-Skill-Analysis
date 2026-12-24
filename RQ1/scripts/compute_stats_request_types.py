"""RQ1, Finding 4: for which requests agents use skills (numbers behind Figure 4).

A session counts under each of its request types; a task takes the types of its first session. Tests use the first
(dominant) type of a session. Ratio = the rate of the request type / the rate of all requests in the same repositories,
both averaged over repositories.
Writes request_types.json, request_type_skill_use.csv, first_skill_by_request_type.csv and skill_pairs.csv.
Run:  python RQ1/scripts/compute_stats_request_types.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from compute_stats_prevalence import study_tasks  # noqa: E402
from shared_statistics import MIN_UNITS, RepositoryBootstrap, cramers_v, summary  # noqa: E402
from shared_tables import REQUEST_TYPES, first_call_and_work, output_folder, read, save_results, study_calls, study_sessions  # noqa: E402


def skill_use(units: pd.DataFrame) -> pd.DataFrame:
    """Skill use of each request type; units (sessions or tasks) have the columns repository, skill, request_types."""
    boot = RepositoryBootstrap(units.repository)
    rows = units.explode("request_types")
    out = []
    for kind in REQUEST_TYPES:
        mine = rows[rows.request_types == kind]
        same = units[units.repository.isin(mine.repository)]
        rate = boot.mean(mine, mine.skill)
        ratio, low, high = boot.ratio(rate, boot.mean(same, same.skill))
        out.append({"request_type": kind, "units": len(mine), "repositories": mine.repository.nunique(), "rate_%": 100 * rate[0],
                    "ratio": ratio, "ratio_low": low, "ratio_high": high})
    return pd.DataFrame(out).set_index("request_type")


def direct_successions(calls: pd.DataFrame) -> pd.DataFrame:
    """Sessions in which one skill is called directly after a different one (A -> B)."""
    c = calls.sort_values(["session_id", "call_number"])
    c["next"] = c.groupby("session_id").skill_name.shift(-1)
    c = c[c.next.notna() & (c.next != c.skill_name)]
    pairs = c.groupby(["skill_name", "next"]).agg(sessions=("session_id", "nunique"), repositories=("repository", "nunique"))
    return pairs.sort_values(["sessions", "repositories"], ascending=False).reset_index().rename(columns={"skill_name": "skill", "next": "next_skill"})


def main() -> None:
    s = study_sessions()
    calls = study_calls(s)
    labelled = s[s.request_kind.eq("prompt")].copy()
    every = read("sessions.parquet", columns=["session_id", "task_id", "repository", "created_at", "request_kind", "request_types", "observable"])
    first_session = every[every.observable].sort_values(["created_at", "session_id"]).drop_duplicates("task_id")
    tasks = study_tasks(s).reset_index().merge(first_session[first_session.request_kind.eq("prompt")][["task_id", "session_id", "request_types"]], on="task_id")
    tasks = tasks[tasks.session_id.isin(labelled.session_id)]

    sessions_table, tasks_table = skill_use(labelled), skill_use(tasks)
    bands = {b: skill_use(labelled[labelled.length_band == b]).ratio.to_dict() for b in ("<100", "100-499")}
    creation = labelled[labelled.request_types.map(lambda v: "code_creation" in v)]
    results = {
        "labelled": {"sessions": len(labelled), "tasks": len(tasks)},
        "% of tasks that call a skill": tasks_table["rate_%"].to_dict(),
        "Figure 4: skill use relative to all requests in the same repositories": sessions_table.ratio.to_dict(),
        "the same within session-length bands": bands,
        "% of labelled sessions in these two bands": 100 * labelled.length_band.isin(["<100", "100-499"]).mean(),
        "% of code_creation sessions with 100-499 entries": 100 * creation.length_band.eq("100-499").mean()}

    dominant = labelled.assign(kind=labelled.request_types.str[0])
    group = dominant.groupby("repository").skill.agg(["sum", "size"])
    enough = group.index[(group["sum"] >= MIN_UNITS) & (group["size"] - group["sum"] >= MIN_UNITS)]
    v = dominant[dominant.repository.isin(enough)].groupby("repository")[["kind", "skill"]].apply(lambda g: cramers_v(g.kind, g.skill, corrected=True))
    results["Cramér's V, request type and skill use, per repository (bias-corrected)"] = summary(v)

    skill = first_call_and_work(s, calls).merge(dominant[["session_id", "kind"]], on="session_id")
    results["within skill sessions, by dominant request type"] = {
        "median skill calls": skill.groupby("kind").calls.median().to_dict(),
        **{f"Kruskal-Wallis, {name}": {"H": (h := stats.kruskal(*[g[column] for _, g in skill.groupby("kind")]))[0], "p": h[1],
                                       "epsilon squared": h[0] / (len(skill) - 1), "sessions": len(skill)}
           for name, column in (("skill calls", "calls"), ("distinct skills", "distinct_skills"))},
        "Cramér's V, request type and first call before any work step": cramers_v(skill.kind, skill.before_work)}

    out = output_folder(__file__)
    pd.concat({"sessions": sessions_table, "tasks": tasks_table}, names=["unit"]).to_csv(out / "request_type_skill_use.csv", float_format="%.6g")
    first_skill = calls[calls.call_number == 1].merge(dominant[["session_id", "kind"]], on="session_id")
    counts = first_skill.groupby(["kind", "skill_name"]).agg(sessions=("session_id", "size"), repositories=("repository", "nunique")).reset_index()
    counts["percent"] = 100 * counts.sessions / counts.groupby("kind").sessions.transform("sum")
    (counts.sort_values(["kind", "sessions"], ascending=[True, False]).groupby("kind").head(10)
     .rename(columns={"kind": "request_type", "skill_name": "skill"}).to_csv(out / "first_skill_by_request_type.csv", index=False, float_format="%.4g"))
    direct_successions(calls).query("sessions >= 5").to_csv(out / "skill_pairs.csv", index=False)
    save_results(__file__, results)


if __name__ == "__main__":
    main()
