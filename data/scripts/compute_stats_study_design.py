"""Study Design: the counts of Section 3.2 (data collection), with Table 1, and the size and skew of the study dataset.

Writes data/extracted_data/study_design.json and table_1.csv.
Run:  python data/scripts/compute_stats_study_design.py
"""
import pandas as pd

from shared_tables import GH_AW, output_folder, read, save_results

MIN_SKILL_SESSIONS, ACTIVE_SESSIONS = 5, 50


def main() -> None:
    repos, every, calls = read("repositories.parquet"), read("sessions.parquet"), read("skill_calls.parquet")
    observable = every[every.observable].merge(repos[["repository", "skill_source", "in_study"]], on="repository")
    skill = observable[observable.skill_session]
    traced = repos[repos.skill_source.notna()].set_index("repository")
    source = calls.repository.map(traced.skill_source)

    corpora = {}
    for name in ("repository", "platform"):
        mine = calls[source.eq(name) & calls.session_id.isin(skill.session_id)]
        corpora[name] = {"repositories": int(traced.skill_source.eq(name).sum()), "skill sessions": int(skill.skill_source.eq(name).sum()),
                         "% of skill calls to built-in or plugin skills": 100 * mine.stored.isin(["builtin", "plugin"]).mean()}
    platform = calls[source.eq("platform") & calls.stored.isin(["builtin", "plugin"])]
    corpora["platform"]["repositories that called only built-in skills"] = int(platform.groupby("repository").stored.agg(lambda v: v.eq("builtin").all()).sum())

    folders = read("skill_introductions.csv", parse_dates=["folder_supported_from"])
    own = traced[traced.skill_source.eq("repository")]
    before = observable[observable.skill_source.notna()]
    kept = before[before.window.eq("available")]
    study = kept[kept.in_study]

    def row(s: pd.DataFrame) -> dict:
        return {"repositories": s.repository.nunique(), "sessions": len(s), "skill sessions": int(s.skill_session.sum()), "non-skill sessions": int((~s.skill_session).sum())}

    table = {"Before filtering": row(before), "Filter 1: skills were available": row(kept), "Filter 2: at least ten sessions left (study dataset)": row(study),
             "Repository-stored": row(study[study.skill_source.eq("repository")]), "Plugin/built-in": row(study[study.skill_source.eq("platform")])}
    pd.DataFrame(table).T.to_csv(output_folder(__file__) / "table_1.csv")

    study_calls = calls[calls.session_id.isin(study.session_id)]
    per_repo = study.groupby("repository").skill_session.agg(["size", "sum"])
    save_results(__file__, {
        "AgentLogs": {"observable sessions": len(observable), "repositories": observable.repository.nunique(),
                      "sessions with an empty log": int((every.log_found.fillna(False).astype(bool) & ~every.observable).sum())},
        "skill use": {"log records of skill calls": int(calls.log_records.sum()), "skill calls": len(calls), "skill sessions": len(skill),
                      "repositories": skill.repository.nunique(), "log entries of these sessions": int(skill.log_entries.sum())},
        "corpora": corpora,
        "calls without a known source": {"calls": int(source.isna().sum()), "sessions": calls[source.isna()].session_id.nunique(), "repositories": calls[source.isna()].repository.nunique()},
        "calls with a known source": {"calls": int(source.notna().sum()), "skill sessions": int(before.skill_session.sum()), "repositories": len(traced)},
        "availability of repository-stored skills": {
            "repository-folder pairs searched": len(folders), "first folder support": str(folders.folder_supported_from.min().date()),
            "last folder support": str(folders.folder_supported_from.max().date()), **{f"repositories dated by {k}": int(v) for k, v in own.date_source.value_counts().items()}},
        "Table 1": table,
        "filters": {"sessions before availability": int(before.window.eq("before").sum()), "sessions after removal": int(before.window.eq("removed").sum()),
                    "skill sessions dropped by filter 1": int(before.skill_session.sum() - kept.skill_session.sum()),
                    "repositories dropped by filter 2": kept.repository.nunique() - study.repository.nunique(), "% of sessions dropped by filter 2": 100 * (1 - len(study) / len(kept))},
        "study dataset": {
            "tasks (whose first session is in the study dataset)": study.task_id[study.task_window.eq("available")].nunique(), "skill calls": len(study_calls), "% skill sessions": 100 * study.skill_session.mean(),
            "% of skill calls in github/gh-aw": 100 * study_calls.repository.eq(GH_AW).mean(), "first session": str(study.created_at.min().date()),
            "last session": str(study.created_at.max().date()), "repositories with 5+ skill sessions": int((per_repo["sum"] >= MIN_SKILL_SESSIONS).sum()),
            "repositories with 50+ sessions": int((per_repo["size"] >= ACTIVE_SESSIONS).sum())}})


if __name__ == "__main__":
    main()
