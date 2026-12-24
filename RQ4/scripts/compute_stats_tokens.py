"""RQ4, Finding 13 and Appendix 8.6: token use of skill-using and non-skill sessions and tasks, with Table 3, the RQ4 rows of
Table 4 and the token sample of Section 3.3.4.

Token counts exist only for sessions created before June 2026; a task has one when all of its sessions do. Tasks are
grouped by their first session. Writes tokens.json and table_3.csv.
Run:  python RQ4/scripts/compute_stats_tokens.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared_statistics import adjusted, cliffs_delta, paired  # noqa: E402
from shared_tables import CONTROLS, GH_AW, TOKEN_END, first_sessions, outcome_sessions, outcome_tasks, output_folder, save_results  # noqa: E402

GROUPS = {"skill-using": True, "non-skill": False}


def sample(s: pd.DataFrame, t: pd.DataFrame) -> dict:
    """Which sessions and tasks have token counts."""
    early = s.created_at < TOKEN_END
    new_models = set(s.model[~early].dropna()) - set(s.model[early].dropna())
    out = {}
    for name, skill in GROUPS.items():
        g, k = s[s.skill == skill], t[t.skill == skill]
        tokens = g[g.has_tokens]
        out[name] = {
            "sessions with tokens": len(tokens), "of": len(g), "%": 100 * len(tokens) / len(g), "tasks with tokens": int(k.tokens_out.notna().sum()), "of tasks": len(k),
            "% of tasks": 100 * k.tokens_out.notna().mean(), "% of sessions before June": 100 * (g.created_at < TOKEN_END).mean(),
            "% of these with tokens": 100 * g.has_tokens[g.created_at < TOKEN_END].mean(), "% in gh-aw, with tokens": 100 * tokens.repository.eq(GH_AW).mean(),
            "% in gh-aw, all": 100 * g.repository.eq(GH_AW).mean(), "% automated, with tokens": 100 * tokens.automated.mean(), "% automated, all": 100 * g.automated.mean(),
            "% on models that appear only from June": 100 * g.model.isin(new_models).mean()}
    return out


def tokens(f: pd.DataFrame) -> dict:
    f = f.assign(log_tokens=np.log(f.tokens_out))
    return {"output": paired(f, "tokens_out", "ratio"), "input": paired(f, "tokens_in", "ratio"),
            "output, after controls": adjusted(f, "log_tokens", CONTROLS, "ratio"),
            "output, Cliff's delta": cliffs_delta(f, "tokens_out"), "input, Cliff's delta": cliffs_delta(f, "tokens_in")}


def main() -> None:
    s = outcome_sessions()
    t = outcome_tasks(s)
    n = s[s.observable & s.in_study & s.window.eq("available")].repository.value_counts()
    s["is_first"] = first_sessions(s)
    s, t = s[s.main], t[t.main]
    results = {"sessions and tasks with token counts": sample(s, t)}
    any_session = t[t.tokens_out.notna()].assign(log_tokens=lambda f: np.log(f.tokens_out), log_sessions=lambda f: np.log(f.n_sessions))
    s, t = s[s.has_tokens], t[t.tokens_out.notna()].assign(skill=lambda f: f.skill_first)
    active = n.index[n >= 50]

    pr = t[t.lines.notna()].assign(log_tokens=lambda f: np.log(f.tokens_out), log_lines=lambda f: np.log1p(f.lines))
    per_task, per_session = tokens(t), tokens(s)
    results |= {
        "per task": per_task,
        "per task, single-session tasks": paired(t[t.n_sessions == 1], "tokens_out", "ratio"),
        "per task with a PR": {"output, after controls": adjusted(pr, "log_tokens", CONTROLS, "ratio"),
                               "output, after controls and lines changed": adjusted(pr, "log_tokens", CONTROLS, "ratio", hold={"log_lines": pr.log_lines})},
        "per task, any session decides the group": {
            "output": paired(any_session, "tokens_out", "ratio"), "output, after controls": adjusted(any_session, "log_tokens", CONTROLS, "ratio"),
            "output, after controls and number of sessions": adjusted(any_session, "log_tokens", CONTROLS, "ratio", hold={"log_sessions": any_session.log_sessions})},
        "per session": per_session,
        "per session, first sessions of a task": tokens(s[s.is_first]),
        "% of the sessions with tokens that are the first of their task": {k: 100 * s.is_first[s.skill == v].mean() for k, v in GROUPS.items()},
        "per session, repository-stored skills": paired(s[s.skill_source == "repository"], "tokens_out", "ratio"),
        "skill sessions with tokens in repositories with built-in or plugin skills only": int((s.skill & s.skill_source.eq("platform")).sum()),
        "per session, by ask type": {k: paired(g, "tokens_out", "ratio") for k, g in s.groupby("ask_type")},
        "per session, by model (at least five repositories)": {k: v for k, g in s.groupby("model") if (v := paired(g, "tokens_out", "ratio"))["repositories"] >= 5},
        "Table 4: repositories with 50+ sessions": {"per task": paired(t[t.repository.isin(active)], "tokens_out", "ratio"),
                                                    "per session": paired(s[s.repository.isin(active)], "tokens_out", "ratio")}}
    rows = {f"{kind} tokens per {unit}": r[kind.lower()]["medians"] + r[kind.lower()]["means"]
            for kind in ("Output", "Input") for unit, r in (("session", per_session), ("task", per_task))}
    table = pd.DataFrame(rows, index=["median, skill-using", "median, non-skill", "mean, skill-using", "mean, non-skill"]).T
    results["Table 3"] = {k: v.to_dict() for k, v in table.iterrows()}
    table.to_csv(output_folder(__file__) / "table_3.csv", float_format="%.0f")
    save_results(__file__, results)


if __name__ == "__main__":
    main()
