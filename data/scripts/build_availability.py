"""Date from which each repository had a skill, and the window of each session around it.

Repositories that call a skill fall in two groups.
  repository   an agent called a skill stored in the repository. Skills are available from the commit that introduced them
               (collect_skill_introductions.py), but not before the agent platform first loaded a skill from that kind of
               folder. If a session loaded a repository skill earlier than that (the skill was on a branch), or no commit was
               found, the first load is used. If all skill folders were emptied again, skills are available until then.
  platform     agents called only plugin or built-in skills. Skills are available from the first call to one of the
               repository's skills by any repository in the logs. Two older names of a renamed built-in skill count as one.
Repositories whose calls all have an unknown source are in neither group.

Windows: a session is "before", "available" or "removed" by its start time. A task takes the window of its first session.

Output (data/interim): availability.parquet, session_windows.parquet
Run:   python data/scripts/build_availability.py   (after collect_skill_introductions.py)
"""
import re

import pandas as pd

from shared_paths import INTERIM

RENAMED = {"customizing-copilot-cloud-agents-environment": "customize-cloud-agent",
           "customizing-copilot-coding-agents-environment": "customize-cloud-agent"}


def folder_kind(path: str | None) -> str:
    found = re.search(r"(\.(?:github|agents|claude)/(?:skills|commands))(?:/|$)", path or "")
    return found.group(1) if found else "other"


def platform_support(sessions: pd.DataFrame) -> tuple[pd.Series, pd.Timestamp]:
    """First load of a repository skill from each kind of folder, in any repository."""
    facts = pd.read_parquet(INTERIM / "skill_version_facts.parquet").set_index("version_id").location
    blocks = pd.read_parquet(INTERIM / "skill_blocks.parquet", columns=["session_id", "version_id"])
    blocks = blocks[blocks.version_id.map(facts).eq("repository")]
    paths = pd.read_parquet(INTERIM / "skill_versions.parquet", columns=["version_id", "file_path"]).set_index("version_id").file_path
    loads = pd.DataFrame({"kind": blocks.version_id.map(paths).map(folder_kind),
                          "at": blocks.session_id.map(sessions.set_index("session_id").created_at)})
    return loads.groupby("kind")["at"].min().drop("other", errors="ignore"), loads["at"].min()


def repository_group(calls: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    commits = pd.read_parquet(INTERIM / "skill_introductions.parquet")
    support, first_any = platform_support(sessions)
    print("first load by folder:", {k: str(v.date()) for k, v in support.items()})
    commits = commits[commits.status.eq("ok")].copy()
    commits["from"] = pd.concat([commits.introduced_at, commits.root.map(folder_kind).map(support).fillna(first_any)], axis=1).max(axis=1)
    roots = commits.groupby("repository").agg(commit_from=("from", "min"), roots=("root", "size"), removed=("removed_at", "count"),
                                              last_removal=("removed_at", "max"))
    first_load = calls[calls.stored.isin(["repository", "mixed"])].groupby("repository").created_at.min().rename("first_load")
    out = first_load.to_frame().join(roots)
    earlier = out.first_load < out.commit_from
    out["available_from"] = out.commit_from.where(out.commit_from.notna() & ~earlier, out.first_load)
    out["available_until"] = out.last_removal.where(out.removed.eq(out.roots))
    out["date_source"] = "introduction commit"
    out.loc[earlier, "date_source"] = "first load, before the commit"
    out.loc[out.commit_from.isna(), "date_source"] = "first load, no commit found"
    return out[["available_from", "available_until", "date_source"]].assign(skill_source="repository")


def platform_group(calls: pd.DataFrame, exclude: pd.Index) -> pd.DataFrame:
    platform = calls[calls.stored.isin(["builtin", "plugin"])]
    skill = platform.skill_name.replace(RENAMED)
    first_call = platform.groupby(skill).created_at.min()
    mine = platform.assign(first=skill.map(first_call))[~platform.repository.isin(exclude)]
    return mine.groupby("repository")["first"].min().to_frame("available_from").assign(
        available_until=pd.NaT, date_source="first call on the platform", skill_source="platform")


def main() -> None:
    sessions = pd.read_parquet(INTERIM / "sessions.parquet", columns=["session_id", "task_id", "repository", "created_at", "observable", "skill_session"])
    calls = pd.read_parquet(INTERIM / "skill_calls.parquet", columns=["session_id", "repository", "skill_name"])
    calls = calls.merge(pd.read_parquet(INTERIM / "skill_pairs.parquet", columns=["skill_name", "repository", "stored"]), on=["skill_name", "repository"])
    calls = calls.merge(sessions.loc[sessions.observable, ["session_id", "created_at"]], on="session_id")
    own = repository_group(calls, sessions)
    availability = pd.concat([own, platform_group(calls, own.index)]).reset_index()
    availability["available_until"] = pd.to_datetime(availability.available_until)
    availability.to_parquet(INTERIM / "availability.parquet", index=False)

    s = sessions[sessions.observable].merge(availability, on="repository")
    s["window"] = "available"
    s.loc[s.created_at >= s.available_until, "window"] = "removed"
    s.loc[s.created_at < s.available_from, "window"] = "before"
    first = s.sort_values(["task_id", "created_at"], kind="stable").drop_duplicates("task_id").set_index("task_id").window
    s["task_window"] = s.task_id.map(first)
    s[["session_id", "window", "task_window"]].to_parquet(INTERIM / "session_windows.parquet", index=False)
    print(availability.groupby(["skill_source", "date_source"]).size().to_string())
    print(s.groupby(["skill_source", "window", "skill_session"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
