"""RQ3, Finding 12 and Appendices 8.4 and 8.5: merge rate against the length, number and kind of the skills a task loaded.

A task counts the distinct skills that were loaded in any of its sessions (calls answered with an error are left out).
The length of a skill file is counted in tokens (o200k_base); a call without a linked file takes the median length of the
other calls of the same skill. Writes loaded_skills.json.
Run:  python RQ3/scripts/compute_stats_loaded_skills.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared_statistics import MIN_UNITS, adjusted, cliffs_delta, equal_mean, paired, per_repository, regression  # noqa: E402
from shared_tables import CATEGORIES, CONTROLS, GH_AW, all_skill_calls, outcome_sessions, outcome_tasks, save_results  # noqa: E402

BUILT_IN = ["merge-branch", "customize-cloud-agent", "customizing-copilot-cloud-agents-environment"]
LENGTHS = ["<500", "500-1k", "1k-2k", "2k-4k", "4k-8k", "8k+"]


def loaded_skills(sessions: pd.DataFrame) -> pd.DataFrame:
    """Per task: number of distinct skills loaded and, for tasks that loaded one skill, its length and category."""
    calls = all_skill_calls().merge(sessions[["session_id", "task_id"]], on="session_id")
    calls["skill"] = calls.skill_id.fillna(calls.repository + "|" + calls.skill_name)
    calls["tokens"] = calls.skill_file_tokens.fillna(calls.groupby("skill").skill_file_tokens.transform("median"))
    calls["built_in"] = calls.skill_name.isin(BUILT_IN)
    skills = calls[calls.reply.eq("loaded")].groupby(["task_id", "skill"]).agg(
        tokens=("tokens", "median"), skill_category=("category", "first"), built_in=("built_in", "any")).reset_index()
    skills["n_skills"] = skills.groupby("task_id").skill.transform("size")
    one = skills[skills.n_skills == 1].set_index("task_id")[["tokens", "skill_category", "built_in"]]
    return skills.groupby("task_id").n_skills.first().to_frame().join(one)


def slope(t: pd.DataFrame, term: str, controls: list[str], hold: tuple = ()) -> dict:
    """Change of the merge rate (%) per unit of the term, every repository weighted equally."""
    t = t[t.groupby("repository")[term].transform("nunique") > 1]
    fit = regression(t, "merged", {k: t[k] for k in (term, *hold)}, controls, weight="repository")
    return {"tasks": fit["units"], "repositories": fit["repositories"], "change": 100 * fit[term]["b"], "ci": [100 * v for v in fit[term]["ci"]], "p": fit[term]["p"]}


def main() -> None:
    s = outcome_sessions()
    t = outcome_tasks(s)
    t = t[t.main & t.merged.notna()].join(loaded_skills(s), on="task_id")
    t["n_skills"] = t.n_skills.fillna(0).astype(int)
    t["log_sessions"], t["log2_tokens"] = np.log(t.n_sessions), np.log2(t.tokens.clip(lower=1))
    non_skill, one, some = t[~t.skill], t[t.tokens.notna()], t[t.n_skills > 0]

    by_length = one.assign(length=pd.cut(one.tokens, [0, 500, 1000, 2000, 4000, 8000, np.inf], right=False, labels=LENGTHS))
    length_controls = [*CONTROLS, "skill_category"]
    built_in = one.built_in.astype(bool)
    results = {
        "tasks that loaded one skill": {"tasks": len(one), "repositories": one.repository.nunique()},
        "merge rate per doubling of the file length": {
            "all": slope(one, "log2_tokens", length_controls), "without built-in skills": slope(one[~built_in], "log2_tokens", length_controls),
            "without github/gh-aw": slope(one[one.repository != GH_AW], "log2_tokens", length_controls)},
        "merge rate by file length, against the non-skill tasks of the same repositories": {
            b: paired(pd.concat([g, non_skill]), "merged", "rate") for b, g in by_length.groupby("length", observed=True)}}

    group = some.n_skills.clip(upper=4)
    four = some[group.isin([1, 4])].assign(four=lambda f: f.n_skills >= 4)
    results["merge rate by number of skills"] = {
        "none (compared with skill-using tasks)": per_repository(t, "merged", "rate").b.mean(),
        **{f"{k}{'+' if k == 4 else ''}": equal_mean(g, "merged", minimum=MIN_UNITS) for k, g in some.groupby(group)}}
    results["four or more skills against one"] = {
        "after controls": adjusted(four, "merged", CONTROLS, "rate", "four"),
        "after controls, number of sessions fixed": adjusted(four, "merged", CONTROLS, "rate", "four", {"log_sessions": four.log_sessions})}
    results["per additional skill, number of sessions fixed"] = slope(some, "n_skills", CONTROLS, ("log_sessions",))

    resolved = t[~(t.skill & (t.n_skills == 0))].assign(is_merged=lambda f: f.merged == 1, used=lambda f: (f.n_skills > 0).astype(float))
    used = resolved[resolved.n_skills > 0].assign(single=lambda f: (f.n_skills == 1).astype(float), skills_100=lambda f: f.n_skills / 100)
    kinds = t[t.skill & (t.n_categories >= 1)].assign(is_merged=lambda f: f.merged == 1)
    results["merged against rejected PRs"] = {
        "% from tasks that used a skill": paired(resolved, "used", "rate", "is_merged"),
        "mean number of skills": paired(used, "skills_100", "rate", "is_merged"),
        "number of skills, Cliff's delta": cliffs_delta(used, "n_skills", "is_merged"),
        "% with a single skill": paired(used, "single", "rate", "is_merged"),
        **{f"% that used {c}": paired(kinds.assign(v=kinds[c].astype(float)), "v", "rate", "is_merged") for c in CATEGORIES}}
    save_results(__file__, results)


if __name__ == "__main__":
    main()
