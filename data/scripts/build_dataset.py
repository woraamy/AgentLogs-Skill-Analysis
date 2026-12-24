"""Write the study dataset (data/dataset) from the intermediate tables.

  repositories.parquet          every AgentLogs repository: lines of code, and for repositories that call skills, where the
                                skills come from, when they were available, and whether the repository is in the study dataset
  sessions.parquet              every AgentLogs session, with its window around the availability of skills
  tasks.parquet                 every AgentLogs task with the outcome of its pull request
  skill_calls.parquet           every skill call
  skills.csv                    the distinct skills (name and description, the input of the classification in RQ2) and
                                their source: a repository, a Copilot plugin, built into Copilot (builtin), or two of these
  tool_calls.parquet            every tool call of the sessions in the study dataset
  skill_texts.parquet           every skill text logged by the runtime (identifier only) and whether a file was found for it
  skill_introductions.csv       per repository and skill folder, the commit that introduced skills
  gitskills_files.parquet       SKILL.md files that GitSkills holds for the repositories in AgentLogs (path, name, dates)

A session belongs to the study dataset when its repository does (in_study) and its window is "available". A repository is
in the study dataset when it has at least 10 such sessions. The README describes every column.

Run:  python data/scripts/build_dataset.py   (after build_availability.py)
"""
import re

import duckdb
import pandas as pd

from build_availability import folder_kind, platform_support
from shared_paths import DATASET, GITSKILLS, INTERIM, table

MIN_SESSIONS = 10
SKILL_FILE = r"(^|/)[^/]+/SKILL\.md$"
STANDARD_FILE = r"^\.(github|agents|claude)/skills/[^/]+/SKILL\.md$"


def write(frame: pd.DataFrame, name: str) -> None:
    path = DATASET / name
    if name.endswith(".csv"):
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False, compression="zstd", compression_level=19)
    print(f"{name:28} {len(frame):>10,} rows  {path.stat().st_size / 1e6:6.1f} MB")


def repositories(sessions: pd.DataFrame, availability: pd.DataFrame) -> pd.DataFrame:
    code = duckdb.sql(f"""SELECT full_name AS repository, code_lines FROM read_parquet('{table("repositories")}', union_by_name=true)""").df()
    out = sessions[["repository"]].drop_duplicates().merge(code, on="repository", how="left", validate="one_to_one")
    out = out.merge(availability, on="repository", how="left", validate="one_to_one")
    kept = sessions[sessions.window.eq("available")].groupby("repository").size()
    out["in_study"] = out.repository.isin(kept.index[kept >= MIN_SESSIONS])
    return out.sort_values("repository")


def skill_calls() -> pd.DataFrame:
    calls = pd.read_parquet(INTERIM / "skill_calls.parquet")
    versions = pd.read_parquet(INTERIM / "skill_call_versions.parquet", columns=["session_id", "call_id", "entry_index", "skill_name", "reply", "version_id"])
    calls = calls.merge(versions, on=["session_id", "call_id", "entry_index", "skill_name"], validate="one_to_one")
    calls = calls.merge(pd.read_parquet(INTERIM / "skill_pairs.parquet", columns=["skill_name", "repository", "stored", "skill_id", "no_description_because"]),
                        on=["skill_name", "repository"], validate="many_to_one")
    tokens = pd.read_parquet(INTERIM / "skill_version_facts.parquet").set_index("version_id").tokens
    calls["skill_file_tokens"] = calls.version_id.map(tokens)
    return calls.drop(columns="call_id").rename(columns={"version_id": "text_id"})


def skill_texts() -> pd.DataFrame:
    blocks = pd.read_parquet(INTERIM / "skill_blocks.parquet", columns=["session_id", "version_id", "has_header"])
    facts = pd.read_parquet(INTERIM / "skill_version_facts.parquet", columns=["version_id", "matched_github", "matched_gitskills"])
    return blocks.merge(facts, on="version_id").rename(columns={"version_id": "text_id"}).sort_values(["session_id", "text_id"])


def gitskills_files(repos: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("repos", repos.assign(lower=repos.repository.str.lower(), stores=repos.skill_source.eq("repository"))[["repository", "lower", "stores"]])
    files = con.execute(f"""SELECT r.repository, g.path, lower(trim(g.name)) AS name, g.description, g.first_commit_at, g.discovered_at AS snapshot_at
        FROM read_parquet('{GITSKILLS}/data/artifacts/*.parquet') g JOIN repos r ON r.lower = lower(g.repo_full_name)
        WHERE regexp_matches(g.path, CASE WHEN r.stores THEN '{SKILL_FILE}' ELSE '{STANDARD_FILE}' END) ORDER BY ALL""").df()
    files["description_words"] = files.description.fillna("").map(lambda text: len(re.split(r"\s+", text.strip())) if text.strip() else 0)
    for column in ("first_commit_at", "snapshot_at"):
        files[column] = pd.to_datetime(files[column], utc=True, errors="coerce", format="ISO8601").dt.tz_localize(None)
    return files.drop(columns="description")


def main() -> None:
    DATASET.mkdir(exist_ok=True)
    sessions = pd.read_parquet(INTERIM / "sessions.parquet").merge(pd.read_parquet(INTERIM / "session_windows.parquet"), on="session_id", how="left")
    repos = repositories(sessions, pd.read_parquet(INTERIM / "availability.parquet"))
    write(repos, "repositories.parquet")
    columns = ["session_id", "task_id", "repository", "created_at", "session_index", "model", "log_found", "observable", "log_entries",
               "entries_with_timestamp", "output_tokens", "input_tokens", "request_kind", "request_types", "trigger_group", "skill_session",
               "window", "task_window"]
    write(sessions[columns], "sessions.parquet")
    write(pd.read_parquet(INTERIM / "tasks.parquet"), "tasks.parquet")
    write(skill_calls(), "skill_calls.parquet")
    write(pd.read_parquet(INTERIM / "skills.parquet"), "skills.csv")
    write(skill_texts(), "skill_texts.parquet")

    commits = pd.read_parquet(INTERIM / "skill_introductions.parquet")
    support, _ = platform_support(sessions)
    commits["folder_supported_from"] = commits.root.map(folder_kind).map(support)
    write(commits.rename(columns={"root": "folder"}), "skill_introductions.csv")
    write(gitskills_files(repos), "gitskills_files.parquet")

    study = sessions[sessions.repository.isin(repos[repos.in_study].repository) & sessions.window.eq("available")]
    con = duckdb.connect()
    con.register("study", study[["session_id"]].reset_index(names="row"))
    write(con.execute(f"""SELECT t.session_id, t.call_index::INTEGER AS call_index, t.entry_index::INTEGER AS entry_index, t.tool_name FROM read_parquet('{INTERIM}/tool_calls.parquet') t
        JOIN study USING (session_id) ORDER BY study.row, t.call_index""").df(), "tool_calls.parquet")


if __name__ == "__main__":
    main()
