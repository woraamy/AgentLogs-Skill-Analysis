"""RQ2, Finding 6 and Appendix 8.2: skill use in automated and human-started sessions (numbers behind Figures 6 and 7).

Automated = started by a machine account or from a workflow-written issue. Sessions whose starter cannot be determined
are left out of the comparison. Within a repository, the larger side is resampled to the number of sessions of the
smaller side (200 draws) before skills are counted.
Writes automation.json, automation_calls_per_skill.csv, automation_category_mix.csv and automation_within_repository.csv.
Run:  python RQ2/scripts/compute_stats_automation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from shared_statistics import MIN_UNITS  # noqa: E402
from shared_tables import CATEGORIES, GH_AW, output_folder, save_results, study_calls, study_sessions  # noqa: E402

SIDES = ["human", "automated"]


def within_repositories(skill: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    """Skills and category shares of both sides in the repositories with at least five skill sessions of each."""
    count = skill.groupby(["repository", "started_by"]).size().unstack(fill_value=0)
    rng, rows = np.random.default_rng(7), []
    for repository in count.index[(count[SIDES] >= MIN_UNITS).all(axis=1)]:
        mine = calls[calls.repository == repository]
        names = {side: list(mine[mine.started_by == side].groupby("session_id").skill_name.agg(list)) for side in SIDES}
        smaller, row = min(map(len, names.values())), {"repository": repository}
        for side in SIDES:
            draws = [len({n for i in rng.choice(len(names[side]), smaller, replace=False) for n in names[side][i]}) for _ in range(200)]
            row |= {f"{side}_sessions": len(names[side]), f"{side}_distinct_skills": np.mean(draws)}
            share = mine[(mine.started_by == side) & (mine.category != "unclassified")].category.value_counts(normalize=True)
            row |= {f"{side}_{c}": 100 * share.get(c, 0) if len(share) else np.nan for c in CATEGORIES}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    s = study_sessions()
    calls = study_calls(s)
    skill = s[s.skill]
    classified = calls[calls.category != "unclassified"]
    results, per_skill, mix = {}, [], []
    scopes = {"all repositories": lambda f: f, GH_AW: lambda f: f[f.repository == GH_AW], "other repositories": lambda f: f[f.repository != GH_AW]}
    for scope, keep in scopes.items():
        results[scope] = {"skill sessions": len(keep(skill)), "% automated": 100 * keep(skill).started_by.eq("automated").mean(),
                          "sessions with an unclear starter": int(keep(skill).started_by.eq("unclear").sum())}
        for side in SIDES:
            c, k = keep(calls).query("started_by == @side"), keep(classified).query("started_by == @side")
            by_skill, share = c.skill_name.value_counts(), 100 * k.category.value_counts(normalize=True).reindex(CATEGORIES, fill_value=0)
            results[scope][side] = {
                "sessions": c.session_id.nunique(), "repositories": c.repository.nunique(), "calls": len(c), "distinct skills": len(by_skill),
                "% of calls to the top three skills": 100 * by_skill[:3].sum() / len(c), "top three skills, % of calls": (100 * by_skill[:3] / len(c)).to_dict(),
                "% of classified calls": share.to_dict()}
            per_skill.append(pd.DataFrame({"scope": scope, "side": side, "skill": by_skill.index, "calls": by_skill.to_numpy(), "percent_of_side": 100 * by_skill.to_numpy() / len(c)}))
            mix.append(pd.DataFrame({"scope": scope, "side": side, "category": CATEGORIES, "percent": share.to_numpy()}))

    within = within_repositories(skill, calls)
    difference = within.automated_distinct_skills - within.human_distinct_skills
    results["repositories with five sessions of each"] = {
        "repositories": len(within), "automated sessions use fewer skills in": int((difference < 0).sum()), "Wilcoxon p": stats.wilcoxon(difference).pvalue,
        "median difference in category shares, automated - human, %": {c: (within[f"automated_{c}"] - within[f"human_{c}"]).median() for c in CATEGORIES}}
    automated, human = classified[classified.started_by == "automated"], classified[(classified.started_by == "human") & (classified.repository == GH_AW)]
    in_gh_aw, version_control = automated.repository.eq(GH_AW).mean(), human.category.eq("Version Control").mean()
    results["automated calls with the category mix of human-started sessions"] = {
        "% of automated calls in gh-aw": 100 * in_gh_aw,
        "% Version Control, at least": 100 * in_gh_aw * version_control, "at most": 100 * (in_gh_aw * version_control + 1 - in_gh_aw)}

    out = output_folder(__file__)
    pd.concat(per_skill).to_csv(out / "automation_calls_per_skill.csv", index=False, float_format="%.6g")
    pd.concat(mix).to_csv(out / "automation_category_mix.csv", index=False, float_format="%.6g")
    within.to_csv(out / "automation_within_repository.csv", index=False, float_format="%.6g")
    save_results(__file__, results)


if __name__ == "__main__":
    main()
