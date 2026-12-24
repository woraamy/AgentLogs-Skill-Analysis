"""RQ2, Findings 6 and 7 (sessions with several categories) and Appendix 8.2: the category mix of invoked skills, with
the RQ2 rows of Table 4 (numbers behind Figure 5).

Shares are computed inside a repository first and then averaged over the repositories with a classified skill call.
Writes categories.json and category_shares.csv.
Run:  python RQ2/scripts/compute_stats_categories.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

from itertools import combinations  # noqa: E402

import pandas as pd  # noqa: E402

from shared_statistics import boot  # noqa: E402
from shared_tables import CATEGORIES, GH_AW, output_folder, read_categories, save_results, study_calls, study_sessions  # noqa: E402


def share_of_calls(calls: pd.DataFrame) -> pd.DataFrame:
    """% of each repository's calls per category."""
    return 100 * pd.crosstab(calls.repository, calls.category, normalize="index").reindex(columns=CATEGORIES, fill_value=0)


def mix(calls: pd.DataFrame) -> dict:
    share = share_of_calls(calls)
    return {"repositories": len(share), "calls": len(calls), "% of a repository's calls": share.mean().to_dict()}


def distribution(calls: pd.DataFrame) -> pd.DataFrame:
    """Figure 5: distinct skills, calls, sessions and repositories of each category."""
    share = share_of_calls(calls)
    sessions = calls.drop_duplicates(["session_id", "category"])
    per_session = 100 * pd.crosstab(sessions.repository, sessions.category).div(calls.groupby("repository").session_id.nunique(), axis=0)
    in_repository = calls.groupby(["repository", "session_id", "category"]).size().groupby(["repository", "category"]).mean().unstack()
    g = calls.groupby("category")
    t = pd.DataFrame({"skills": g.skill_id.nunique(), "calls": g.size(), "sessions": g.session_id.nunique(), "repositories": g.repository.nunique()}).loc[CATEGORIES]
    t["skills_%"] = 100 * t.skills / t.skills.sum()
    t["calls_%"], t["calls_%_low"], t["calls_%_high"] = share.mean(), *zip(*(boot(share[c]) for c in CATEGORIES))
    t["sessions_%"] = per_session.reindex(columns=CATEGORIES, fill_value=0).mean()
    t["repositories_%"] = 100 * (share > 0).mean()
    t["all_calls_%"] = 100 * t.calls / t.calls.sum()      # calls summed over all repositories
    t["calls_per_skill"], t["calls_per_session"] = t.calls / t.skills, in_repository.mean()
    return t


def main() -> None:
    s = study_sessions()
    every = study_calls(s)
    calls = every[every.category != "unclassified"]
    environment = calls.skill_name.str.contains("customiz")          # Copilot's built-in skill for the agent's environment (two names)
    by_person = calls[calls.started_by != "automated"]
    n = s.groupby("repository").size()
    table, without = distribution(calls), distribution(by_person)
    share, share_without = share_of_calls(calls), share_of_calls(by_person)
    merge = every[(every.skill_name == "merge-branch") & (every.category == "unclassified")]
    first_merge = s.set_index("session_id").created_at[merge.session_id].min()

    categories = calls.groupby(["repository", "session_id"]).category.agg(lambda v: sorted(set(v), key=CATEGORIES.index))
    several = categories.str.len() >= 2
    pairs = pd.Series([" + ".join(p) for c in categories[several] for p in combinations(c, 2)]).value_counts()
    results = {
        "distribution (Figure 5)": table.T.to_dict(),
        "% of a repository's calls to Debug & Analysis, Version Control and Infrastructure": share[CATEGORIES[1:4]].sum(axis=1).mean(),
        "% of a repository's calls to Version Control and Infrastructure": share[CATEGORIES[2:4]].sum(axis=1).mean(),
        "built-in environment skill": {"calls": int(environment.sum()), "repositories where it is the only classified skill": int(environment.groupby(calls.repository).all().sum())},
        "without the built-in environment skill": mix(calls[~environment]),
        "merge-branch": {"calls": len(merge), "first call": str(first_merge.date())},
        "with merge-branch as Version Control": mix(pd.concat([calls, merge.assign(category="Version Control")])),
        "% of Version Control calls made in github/gh-aw": 100 * calls.repository[calls.category == "Version Control"].eq(GH_AW).mean(),
        "without automated sessions": {
            "% of all calls": without["all_calls_%"].to_dict(), "calls": without.calls.to_dict(), "calls per skill": without.calls_per_skill.to_dict(),
            "change in the % of a repository's calls": (share_without.mean() - share.mean()).to_dict()},
        "Table 4: repositories with 50+ sessions": mix(calls[calls.repository.isin(n.index[n >= 50])]),
        "sessions with several categories": {"sessions": int(several.sum()), "of": len(several), "repositories": int(several.groupby(level=0).any().sum())},
        "most common pairs of categories, sessions": pairs.head(5).to_dict()}
    per_repository = 100 * several.groupby(level=0).mean()
    results["% of a repository's sessions with several categories"] = {
        "all repositories": per_repository.mean(), "5+ sessions": per_repository[several.groupby(level=0).size() >= 5].mean()}
    results["skills classified in all"] = len(read_categories())
    table.to_csv(output_folder(__file__) / "category_shares.csv", float_format="%.6g")
    save_results(__file__, results)


if __name__ == "__main__":
    main()
