"""Load the study dataset for the RQ scripts.

Study dataset: the sessions of the repositories with in_study = true whose window is "available", that is, created while
the repository had skills (742 repositories, 104,239 sessions). Every RQ uses these sessions. The adoption comparison in
RQ3 and RQ4 also uses the sessions before adoption and the repositories that never called a skill.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared_paths import DATASET

ROOT = DATASET.parents[1]
SKILL_CATEGORIES = ROOT / "RQ2" / "extracted_data" / "skill_categories.csv"

GH_AW = "github/gh-aw"                      # the repository with the most skill calls
CATEGORIES = ["Code Generation", "Debug & Analysis", "Version Control", "Infrastructure", "Other"]
REQUEST_TYPES = ["code_creation", "code_change", "code_unspecified", "failure_log", "failure_symptom", "failure_unspecified",
                 "question_plan", "question_project", "question_general", "review_code", "review_runtime", "documentation",
                 "dev_operation", "other"]
ASK_TYPE = {"code_creation": "Code Authoring", "code_change": "Code Authoring", "code_unspecified": "Code Authoring",
            "failure_log": "Failure Reporting", "failure_symptom": "Failure Reporting", "failure_unspecified": "Failure Reporting",
            "question_plan": "Inquiry", "question_project": "Inquiry", "question_general": "Inquiry",
            "review_code": "Validation", "review_runtime": "Validation",
            "documentation": "Delegation", "dev_operation": "Delegation", "other": "Others"}
LENGTH_BANDS = ["<100", "100-499", "500-999", "1000+"]   # log entries per session
STARTED_BY = {1: "human", 2: "human", 3: "automated", 4: "automated", 5: "unclear"}   # trigger_group
TOKEN_END = pd.Timestamp("2026-06-01")      # the logs hold no token counts for sessions created from this date on
CONTROLS = ["ask_type", "model", "month"]   # with repository fixed effects, the controls of every regression

SETUP_TOOLS = ["run_setup", "run_custom_setup_step"]
FILE_CHANGE_TOOLS = ["edit", "apply_patch", "create"]


def read(name: str, **options) -> pd.DataFrame:
    path = DATASET / name
    return pd.read_csv(path, **options) if name.endswith(".csv") else pd.read_parquet(path, **options)


def length_band(entries: pd.Series) -> pd.Series:
    return pd.cut(entries, [0, 99, 499, 999, np.inf], labels=LENGTH_BANDS).astype(str)


def study_sessions() -> pd.DataFrame:
    """The sessions of the study dataset, with where the repository's skills come from and who started the session."""
    s = read("sessions.parquet").merge(read("repositories.parquet")[["repository", "skill_source", "in_study"]], on="repository")
    s = s[s.in_study & s.window.eq("available")].drop(columns="in_study")
    s["started_by"] = s.trigger_group.map(STARTED_BY)
    s["length_band"] = length_band(s.log_entries)
    return s.rename(columns={"skill_session": "skill"}).reset_index(drop=True)


def all_skill_calls() -> pd.DataFrame:
    """Every skill call with the category of its skill ("unclassified" for skills without a name and description)."""
    category = read_categories().set_index("skill_id").category
    calls = read("skill_calls.parquet")
    return calls.assign(category=calls.skill_id.map(category).fillna("unclassified"))


def study_calls(sessions: pd.DataFrame) -> pd.DataFrame:
    """The skill calls of the study dataset, with the traits of their session."""
    columns = ["session_id", "task_id", "skill_source", "started_by", "log_entries", "length_band"]
    return all_skill_calls().merge(sessions[columns], on="session_id")


def read_categories() -> pd.DataFrame:
    return pd.read_csv(SKILL_CATEGORIES)[["skill_id", "category"]]


def first_call_and_work(sessions: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    """The skill sessions, with their first skill call and whether it comes before any work step (any tool call other than
    environment setup and skill calls)."""
    tools = read("tool_calls.parquet", columns=["session_id", "entry_index", "tool_name"])
    work = tools[~tools.tool_name.isin([*SETUP_TOOLS, "skill"])].groupby("session_id").entry_index.min()
    g = calls.groupby("session_id")
    s = sessions[sessions.skill].copy()
    s["calls"], s["distinct_skills"] = s.session_id.map(g.size()), s.session_id.map(g.skill_name.nunique())
    s["first_position"], first_entry = s.session_id.map(g.relative_position.min()), s.session_id.map(g.entry_index.min())
    s["single_call"] = s.calls == 1
    s["first_third"] = s.first_position < 1 / 3
    s["before_work"] = ~(s.session_id.map(work) < first_entry)
    return s


# ---- RQ3 and RQ4: sessions and tasks with their outcomes and tokens

def outcome_sessions() -> pd.DataFrame:
    """Every AgentLogs session. `main` marks the sessions that RQ3 and RQ4 compare: study dataset, request labelled."""
    s = read("sessions.parquet").merge(read("repositories.parquet")[["repository", "skill_source", "in_study"]], on="repository")
    s = s.rename(columns={"skill_session": "skill", "output_tokens": "tokens_out", "input_tokens": "tokens_in"})
    s["ask_type"] = s.request_types.str[0].map(ASK_TYPE)
    s["automated"] = s.trigger_group.map(STARTED_BY).eq("automated")
    s["month"] = s.created_at.dt.strftime("%Y-%m")
    s[["tokens_out", "tokens_in"]] = s[["tokens_out", "tokens_in"]].astype(float)
    s["has_tokens"] = (s.created_at < TOKEN_END) & (s.tokens_out > 0)
    s["main"] = s.observable & s.request_kind.eq("prompt") & s.in_study & s.window.eq("available")
    calls = all_skill_calls()
    used = pd.crosstab(calls.session_id, calls.category).reindex(columns=CATEGORIES, fill_value=0) > 0
    s = s.join(used, on="session_id")
    s[CATEGORIES] = s[CATEGORIES].fillna(False).astype(bool)
    s["n_categories"] = s[CATEGORIES].sum(axis=1)
    return s


def outcome_tasks(s: pd.DataFrame) -> pd.DataFrame:
    """Every AgentLogs task. A task uses skills when any of its sessions does; `skill_first` looks at the first session only.
    Request, model and month are those of the first session. `merged` is defined for merged or closed pull requests."""
    g = s.groupby("task_id", sort=False)
    follow_up = (s.session_index >= 1) & s.request_kind.isin(["prompt", "direct"])   # a later session with a new request
    t = pd.DataFrame({
        "repository": g.repository.first(), "skill_source": g.skill_source.first(), "in_study": g.in_study.first(),
        "created_at": g.created_at.min(), "n_sessions": g.size(), "skill": g.skill.any(), "observable": g.observable.any(),
        "follow_up": follow_up.groupby(s.task_id).any().astype(float),
        "tokens_out": g.tokens_out.sum().where(g.has_tokens.all()), "tokens_in": g.tokens_in.sum().where(g.has_tokens.all()),
        **{c: g[c].any() for c in CATEGORIES}})
    t["n_categories"] = t[CATEGORIES].sum(axis=1)
    first = s.sort_values(["task_id", "session_index", "created_at", "session_id"], kind="stable").drop_duplicates("task_id")
    t = t.join(first.set_index("task_id")[["automated", "request_kind", "ask_type", "model"]])
    t["skill_first"] = s[first_sessions(s)].set_index("task_id").skill
    t["month"] = t.created_at.dt.strftime("%Y-%m")
    repos = read("repositories.parquet").set_index("repository")
    start, end = t.repository.map(repos.available_from), t.repository.map(repos.available_until)
    available = (t.created_at >= start) & (end.isna() | (t.created_at < end))
    t["main"] = t.observable & t.request_kind.eq("prompt") & t.in_study & available
    t = t.join(read("tasks.parquet").set_index("task_id")[["merge_status", "lines_changed", "files_changed"]])
    t["merged"] = t.merge_status.eq("merged").astype(float).where(t.merge_status.isin(["merged", "closed"]))
    t["lines"], t["files"] = t.lines_changed.astype(float), t.files_changed.astype(float)
    return t.drop(columns=["lines_changed", "files_changed"]).reset_index()


def first_sessions(s: pd.DataFrame) -> pd.Series:
    """True for the first session of each task (all sessions of the tasks must be in s)."""
    first = s.sort_values(["created_at", "session_id"]).drop_duplicates("task_id").session_id
    return s.session_id.isin(first)


# ---- RQ4: tool calls

EXPLORE = ["view", "grep", "rg", "glob", "read_code", "search_dir", "search_code_subagent", "search_file", "list_dir", "read", "find",
           "github-mcp-server-get_file_contents", "github-mcp-server-search_code"]
EXECUTE = ["bash", "read_bash", "write_bash", "stop_bash", "async_bash", "read_async_bash", "list_bash", "bashoutput", "powershell",
           "command_execution", "command"]
WRITE = ["edit", "apply_patch", "create", "str_replace", "file_change"]


def tool_group(name: str) -> str:
    """explore = read or search the repository, execute = shell and browser, write = change files, setup, skill, or other."""
    name = name.strip().lower()
    for group, names in (("explore", EXPLORE), ("execute", EXECUTE), ("write", WRITE), ("setup", SETUP_TOOLS), ("skill", ["skill"])):
        if name in names:
            return group
    return "execute" if name.startswith("playwright-") else "other"


def grouped_tool_calls(sessions: pd.Series) -> pd.DataFrame:
    """The tool calls of these sessions in order, with the group of each tool."""
    tools = read("tool_calls.parquet")
    tools = tools[tools.session_id.isin(sessions)]
    names = tools.tool_name.unique()
    return tools.assign(group=tools.tool_name.map(dict(zip(names, map(tool_group, names)))))


def add_tool_counts(s: pd.DataFrame, tools: pd.DataFrame) -> pd.DataFrame:
    """Tool calls per session. `calls` leaves out environment setup and skill calls, `all_calls` counts everything."""
    counts = pd.crosstab(tools.session_id, tools.group).reindex(columns=["explore", "execute", "write", "other", "setup", "skill"], fill_value=0)
    counts["calls"] = counts[["explore", "execute", "write", "other"]].sum(axis=1)
    s = s.join(counts.drop(columns=["setup", "skill"]), on="session_id").join(tools.groupby("session_id").size().rename("all_calls"), on="session_id")
    s[["explore", "execute", "write", "calls"]] = s[["explore", "execute", "write", "calls"]].fillna(0)
    s["explore_per_write"] = (s.explore / s.write).where(s.write > 0)
    s["tokens_per_call"] = (s.tokens_out / s.calls).where((s.calls > 0) & s.has_tokens)
    return s


# ---- output

def output_folder(script: str, kind: str = "extracted_data") -> Path:
    """extracted_data or figures next to the scripts folder of the calling script."""
    folder = Path(script).resolve().parents[1] / kind
    folder.mkdir(exist_ok=True)
    return folder


def save_results(script: str, results: dict) -> None:
    """Write the results of a compute_stats script as extracted_data/<name>.json and print them."""
    def plain(value):
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [plain(v) for v in value]
        value = value.item() if hasattr(value, "item") else value
        return float(f"{value:.6g}") if isinstance(value, float) else value

    def show(value, depth):
        if isinstance(value, dict) and any(isinstance(v, dict) for v in value.values()):
            return "".join(f"\n{'  ' * depth}{k}: {show(v, depth + 1)}" for k, v in value.items())
        if isinstance(value, dict):
            return ", ".join(f"{k} {show(v, depth)}" for k, v in value.items())
        if isinstance(value, list):
            return "[" + ", ".join(show(v, depth) for v in value) + "]"
        return f"{value:.4g}" if isinstance(value, float) and abs(value) < 1e4 else f"{value:,.0f}" if isinstance(value, float) else str(value)

    results = plain(results)
    path = output_folder(script) / (Path(script).stem.removeprefix("compute_stats_") + ".json")
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(show(results, 0).strip())
    print(f"\n-> {path.relative_to(ROOT)}")
