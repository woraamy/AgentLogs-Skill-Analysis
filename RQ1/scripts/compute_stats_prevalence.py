"""RQ1, Finding 1: how often agents call skills (Table 2, the RQ1 rows of Table 4, and the model shares in Section 6).

Writes prevalence.json and repository_prevalence.csv (one row per repository).
Run:  python RQ1/scripts/compute_stats_prevalence.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_statistics import MIN_UNITS, summary  # noqa: E402
from shared_tables import first_call_and_work, output_folder, read, save_results, study_calls, study_sessions  # noqa: E402


def study_tasks(sessions: pd.DataFrame) -> pd.DataFrame:
    """Tasks whose first session was created while skills were available; a skill task has at least one skill session."""
    s = read("sessions.parquet", columns=["task_id", "repository", "task_window", "skill_session"])
    s = s[s.repository.isin(sessions.repository) & s.task_window.eq("available")]
    return s.groupby("task_id").agg(repository=("repository", "first"), skill=("skill_session", "any"))


def model_shares(s: pd.DataFrame) -> dict:
    """Skill use by model family. A few model names carry a "sweagent-capi:" prefix."""
    name = s.model.str.replace("sweagent-capi:", "", regex=False).str.lower()
    s = s.assign(family=name.str.extract(r"^(gpt|claude)", expand=False))
    out = {}
    for family in ("gpt", "claude"):
        mine = s.family.eq(family)
        out[family] = {"% of skill sessions": 100 * mine[s.skill].mean(), "% of non-skill sessions": 100 * mine[~s.skill].mean(),
                       "% of its sessions that call a skill": 100 * s.skill[mine].mean()}
    g = s.dropna(subset=["family"]).groupby(["repository", "family"]).skill
    both = g.size().unstack(fill_value=0).ge(20).all(axis=1)
    both = both.index[both]
    rate = 100 * g.mean().unstack().loc[both]
    out["repositories with 20+ sessions of each"] = {"repositories": len(both), "gpt, mean %": rate.gpt.mean(), "claude, mean %": rate.claude.mean()}
    return out


def main() -> None:
    s = study_sessions()
    calls = study_calls(s)
    tasks = study_tasks(s)
    first = first_call_and_work(s, calls)
    n = s.groupby("repository").size()
    source = s.groupby("repository").skill_source.first()
    rate, task_rate = 100 * s.groupby("repository").skill.mean(), 100 * tasks.groupby("repository").skill.mean()
    results = {"study dataset": {"repositories": len(n), "sessions": len(s), "skill sessions": int(s.skill.sum()), "tasks": len(tasks),
                                 "skill calls": len(calls)}}

    groups = {"all repositories": n.index, "repository-stored skills": source.index[source == "repository"],
              "built-in or plugin skills only": source.index[source == "platform"], "50+ sessions": n.index[n >= 50]}
    results["% of a repository's sessions that call a skill"] = {k: summary(rate[v]) for k, v in groups.items()}
    results["% of a repository's tasks that call a skill"] = {k: summary(task_rate.reindex(v)) for k, v in groups.items()}
    results["% of repositories that call a skill in fewer than 10% of their sessions"] = 100 * (rate < 10).mean()

    # within skill sessions, over repositories with at least five of them
    results["within skill sessions"] = {}
    for name, repos in (("all repositories", n.index), ("50+ sessions", groups["50+ sessions"])):
        g = first[first.repository.isin(repos)].groupby("repository")
        enough = g.size().index[g.size() >= MIN_UNITS]
        results["within skill sessions"][name] = {
            "repositories with 5+ skill sessions": len(enough), "% with a single skill call": summary(100 * g.single_call.mean()[enough]),
            "mean skill calls": summary(g.calls.mean()[enough]), "mean distinct skills": summary(g.distinct_skills.mean()[enough]),
            "median skill calls": summary(g.calls.median()[enough]), "median distinct skills": summary(g.distinct_skills.median()[enough])}

    by_repository, by_skill = calls.repository.value_counts(), calls.skill_name.value_counts()
    reach = calls.groupby("skill_name").repository.nunique()
    results["concentration of skill calls"] = {
        "% by the top 10 repositories": 100 * by_repository[:10].sum() / len(calls), "% by the top 10 skills": 100 * by_skill[:10].sum() / len(calls),
        "top repository": by_repository.index[0], "% by the top repository": 100 * by_repository.iloc[0] / len(calls),
        "repositories calling the skill": {k: int(reach[k]) for k in ("pr-finisher", "copilot-review", "merge-branch")}}
    results["Table 2: without the repositories with the most skill calls"] = {
        f"top {k} excluded": {"session prevalence, median repository %": rate.drop(by_repository.index[:k]).median(),
                              "skill calls retained": int(by_repository[k:].sum()), "% retained": 100 * by_repository[k:].sum() / len(calls)}
        for k in (0, 1, 5, 10)}
    results["models"] = model_shares(s)

    pd.DataFrame({"skill_source": source, "sessions": n, "skill_sessions": s.groupby("repository").skill.sum(),
                  "tasks": tasks.groupby("repository").size(), "skill_tasks": tasks.groupby("repository").skill.sum(),
                  "skill_calls": by_repository}).rename_axis("repository").to_csv(output_folder(__file__) / "repository_prevalence.csv")
    save_results(__file__, results)


if __name__ == "__main__":
    main()
