"""Adoption comparison of RQ3 and RQ4: a repository's tasks before and after the commit that added its skills.

Difference-in-differences: the change from the days before the commit to the days after it, minus the change over the same
calendar weeks in repositories without skills. Every repository counts once on both sides, and needs at least five tasks
with the outcome in each window. Adopters are the repositories of the study dataset that store their own skills. The
control group is the repositories that never called a skill, except in the two scenarios that name another one.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from shared_statistics import MIN_UNITS, boot
from shared_tables import TOKEN_END, outcome_sessions, outcome_tasks, read

DAY = pd.Timedelta(days=1)
SCENARIOS = {   # days per window, days by which the date is moved back, control group
    "main (90-day windows)": (90, 0, "never"), "placebo date 90 days earlier": (90, 90, "never"), "developer-directed tasks": (90, 0, "never"),
    "60-day windows": (60, 0, "never"), "120-day windows": (120, 0, "never"),
    "control: never and not yet adopted": (90, 0, "never and later"), "control: later adopters only": (90, 0, "later")}
MIN_BIN_TASKS, MIN_CONTROLS = 3, 20
BINS = range(-4, 3)     # 30-day bins of the monthly profile
RATES = {"merged", "follow_up"}


def adoption_tasks() -> pd.DataFrame:
    """Tasks of adopters (with their adoption date) and of repositories that never called a skill."""
    s = outcome_sessions()
    t = outcome_tasks(s)
    r = read("repositories.parquet")
    dates = r[r.in_study & r.skill_source.eq("repository")].set_index("repository").available_from
    t = t[t.observable & t.request_kind.eq("prompt") & ~t.repository.isin(set(s.repository[s.skill]) - set(dates.index))].copy()
    t["adoption"] = t.repository.map(dates)
    t["log_lines"], t["log_files"] = np.log1p(t.lines), np.log1p(t.files)
    t["log_tokens"] = np.log(t.tokens_out.astype(float).where(t.created_at < TOKEN_END))
    return t[["repository", "created_at", "adoption", "skill", "automated", *RATES, "log_lines", "log_files", "log_tokens"]]


def week(date: pd.Timestamp) -> pd.Timestamp:
    return date.normalize() - date.weekday() * DAY


def window_means(tasks: pd.DataFrame, start: pd.Timestamp, days: pd.Timedelta, outcome: str, minimum: int) -> pd.Series:
    """Mean outcome per repository in [start, start + days)."""
    i, j = tasks.created_at.searchsorted([start, start + days])
    g = tasks.iloc[i:j].groupby("repository")[outcome].agg(["mean", "size"])
    return g["mean"][g["size"] >= minimum]


def compare(tasks: pd.DataFrame, scenario: str, outcome: str) -> list[dict]:
    days, shift, group = SCENARIOS[scenario]
    W, shift = days * DAY, shift * DAY
    t = tasks.dropna(subset=[outcome])
    if scenario == "developer-directed tasks":
        t = t[~t.automated]
    adopters, never, control = t[t.adoption.notna()], t[t.adoption.isna()], {}
    # every control repository needs enough tasks in both windows, so its group is the same before and after
    for w in {week(d - shift) for d in tasks.adoption.dropna().unique()}:
        pool = never if group == "never" else t[(t.adoption >= w + W + 7 * DAY) | (t.adoption.isna() & (group != "later"))]
        both = pd.concat([window_means(pool, w - W, W, outcome, MIN_UNITS), window_means(pool, w, W, outcome, MIN_UNITS)], axis=1, join="inner")
        if len(both) >= MIN_CONTROLS:
            control[w] = both.mean().to_numpy()
    rows = []
    for _, own in adopters.groupby("repository"):
        date = own.adoption.iloc[0] - shift
        before, after = own[(own.created_at >= date - W) & (own.created_at < date)], own[(own.created_at >= date) & (own.created_at < date + W)]
        if min(len(before), len(after)) >= MIN_UNITS and week(date) in control:
            c0, c1 = control[week(date)]
            other = after[~after.skill][outcome]
            pre, post = before[outcome].mean(), after[outcome].mean()
            rows.append({"pre": pre, "post": post, "control_pre": c0, "control_post": c1, "all tasks": post - pre - (c1 - c0),
                         "non-skill tasks": other.mean() - pre - (c1 - c0) if len(other) >= MIN_UNITS else np.nan})
    d = pd.DataFrame(rows)
    scale = (lambda x: 100 * x) if outcome in RATES else np.exp
    out = []
    for variant in ("all tasks", "non-skill tasks"):
        low, high = boot(d[variant].dropna())
        levels = {c: 100 * d[c].mean() for c in ("pre", "post", "control_pre", "control_post")} if outcome in RATES else {}
        out.append({"scenario": scenario, "outcome": outcome, "tasks_after": variant, "repositories": d[variant].notna().sum(),
                    "measure": "difference in %" if outcome in RATES else "ratio", "estimate": scale(d[variant].mean()), "low": scale(low), "high": scale(high), **levels})
    return out


def monthly_profile(tasks: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Adopters minus control in 30-day bins around the commit, relative to the month before it."""
    t = tasks.dropna(subset=[outcome])
    never, control, rows = t[t.adoption.isna()], {}, []
    for _, own in t[t.adoption.notna()].groupby("repository"):
        gap = {}
        for b in BINS:
            start = own.adoption.iloc[0] + b * 30 * DAY
            if week(start) not in control:
                means = window_means(never, week(start), 30 * DAY, outcome, MIN_BIN_TASKS)
                control[week(start)] = means.mean() if len(means) >= MIN_CONTROLS else np.nan
            mine = own[outcome][(own.created_at >= start) & (own.created_at < start + 30 * DAY)]
            if len(mine) >= MIN_BIN_TASKS and np.isfinite(control[week(start)]):
                gap[b] = mine.mean() - control[week(start)]
        if -1 in gap:
            rows += [{"bin": b, "value": 100 * (v - gap[-1])} for b, v in gap.items()]
    g = pd.DataFrame(rows).groupby("bin").value
    return pd.DataFrame([{"outcome": outcome, "month": b, "repositories": len(v), "estimate": v.mean(), "low": boot(v)[0], "high": boot(v)[1]} for b, v in g])


def run(outcomes: list[str], workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All scenarios for the given outcomes; also returns the tasks."""
    tasks = adoption_tasks().sort_values("created_at", kind="stable").reset_index(drop=True)
    jobs = [(s, o) for s in SCENARIOS for o in outcomes]
    with ProcessPoolExecutor(workers) as pool:
        columns = ["repository", "created_at", "adoption", "skill", "automated"]
        futures = [pool.submit(compare, tasks[[*columns, o]], s, o) for s, o in jobs]
        return pd.DataFrame([row for f in futures for row in f.result()]), tasks


def as_results(table: pd.DataFrame) -> dict:
    """scenario -> tasks -> outcome -> estimate, for the printed report."""
    out = {}
    for r in table.to_dict("records"):
        keep = {k: v for k, v in r.items() if k not in ("scenario", "outcome", "tasks_after", "measure", "low", "high") and pd.notna(v)}
        out.setdefault(r["scenario"], {})[f"{r['outcome']}, {r['tasks_after']}"] = keep | {"ci": [r["low"], r["high"]]}
    return out
