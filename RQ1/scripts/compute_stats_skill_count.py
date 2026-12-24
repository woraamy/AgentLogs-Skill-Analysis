"""RQ1, Finding 2: skill use against a repository's number of skills, activity and size (numbers behind Figure 2).

A repository's skills are the SKILL.md files that GitSkills (snapshot of July 2026) holds under a .github/skills, .claude/skills
or .agents/skills folder, or under another folder from which the repository's agents loaded a skill.
Writes skill_count.json and repository_skill_counts.csv (one row per repository with a skill count).
Run:  python RQ1/scripts/compute_stats_skill_count.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from shared_statistics import summary  # noqa: E402
from shared_tables import output_folder, read, save_results, study_calls, study_sessions  # noqa: E402

ACTIVITY = ["10-20", "21-100", "101+"]
SKILLS = ["1", "2-3", "4-9", "10-24", "25+"]


def skills_held() -> pd.Series:
    files = read("gitskills_files.parquet", columns=["repository", "path"])
    parts = files.path.str.extract(r"^(?P<folder>.*)/(?P<skill>[^/]+)/SKILL\.md$").dropna()
    files = files.join(parts.assign(skill=parts.skill.str.lower()), how="inner")
    loaded = read("skill_introductions.csv").query("from_logs")
    loaded = pd.MultiIndex.from_frame(loaded[["repository", "folder"]])
    standard = files.folder.str.contains(r"(?:^|/)\.(?:github|claude|agents)/skills$")
    files = files[standard | pd.MultiIndex.from_frame(files[["repository", "folder"]]).isin(loaded)]
    return files.drop_duplicates(["repository", "folder", "skill"]).groupby("repository").size()


def snapshot_coverage(calls: pd.DataFrame) -> dict:
    """% of the repository skills that agents called which the GitSkills snapshot holds, under the same folder name or header
    name, in the repositories of the snapshot."""
    files = read("gitskills_files.parquet", columns=["repository", "path", "name"])
    folder = files.path.str.extract(r"([^/]+)/SKILL\.md$", expand=False).str.lower()
    held = set(zip(files.repository, folder)) | set(zip(files.repository, files.name))
    called = calls[calls.stored.isin(["repository", "mixed"]) & calls.repository.isin(files.repository)]
    called = called[["repository", "skill_name"]].drop_duplicates()
    return {"skills called": len(called), "% in the snapshot": 100 * sum(k in held for k in zip(called.repository, called.skill_name)) / len(called)}


def same_activity_mix(rate: pd.Series, group: pd.Series, activity: pd.Series) -> dict:
    """Mean rate per group after giving every group the same mix of activity bands."""
    t = pd.DataFrame({"rate": rate, "group": group.astype(object), "activity": activity.reindex(rate.index)}).dropna()
    weights = t.activity.value_counts(normalize=True)
    cells = t.groupby(["group", "activity"], sort=False).rate.mean().unstack().reindex(group.astype(object).dropna().sort_values().unique() if group.dtype == object else group.cat.categories)
    return {str(k): float((row * weights).sum()) for k, row in cells.iterrows()}


def main() -> None:
    s = study_sessions()
    calls = study_calls(s)
    n = s.groupby("repository").size()
    rate = 100 * s.groupby("repository").skill.mean()
    activity = pd.cut(n, [0, 20, 100, np.inf], labels=ACTIVITY).astype(str)

    stored = calls[calls.stored.eq("repository")]
    own = s[s.skill_source.eq("repository")]
    held = pd.DataFrame({"skills": skills_held().reindex(own.repository.unique()).dropna().astype(int)}).rename_axis("repository")
    held["sessions"] = n
    held["rate"] = 100 * own.assign(v=own.session_id.isin(stored.session_id)).groupby("repository").v.mean()   # sessions that call a repository skill
    held["skills_called"] = stored.groupby("repository").skill_name.nunique()
    held["skills_called"] = held.skills_called.fillna(0).astype(int)
    held["ever_called"] = 100 * np.minimum(held.skills_called / held.skills, 1)
    held["band"] = pd.cut(held.skills, [0, 1, 3, 9, 24, np.inf], labels=SKILLS)

    code = read("repositories.parquet").set_index("repository").code_lines.reindex(n.index).dropna().sort_values(kind="stable")
    quartile = pd.Series(np.repeat([1, 2, 3, 4], [len(code) // 4 + (i < len(code) % 4) for i in range(4)]), index=code.index).astype(object)
    by_band = held.groupby("band", observed=False)
    results = {
        "repositories with a skill count": {"repositories": len(held), "of": own.repository.nunique(), "median skills": held.skills.median()},
        "repository skills that agents called": snapshot_coverage(calls[calls.skill_source.eq("repository")]),
        "% of sessions that call a repository skill, by number of skills, same activity mix": same_activity_mix(held.rate, held.band, activity),
        "Spearman's rho, number of skills and % of sessions": stats.spearmanr(held.skills, held.rate).statistic,
        "% of sessions that call a skill, by activity band": {b: summary(rate[activity == b]) for b in ACTIVITY},
        "% of sessions that call a skill, by size quartile, same activity mix": same_activity_mix(rate, quartile, activity),
        "% of sessions that call a skill, by size quartile": {str(q): summary(rate[quartile.index[quartile == q]]) for q in (1, 2, 3, 4)},
        "different skills called, median by number of skills": by_band.skills_called.median().to_dict(),
        "Figure 2: % of a repository's skills ever called, by number of skills": {b: summary(g.ever_called) for b, g in by_band},
        "% of a repository's skills ever called": summary(held.ever_called),
    }
    held.sort_index().to_csv(output_folder(__file__) / "repository_skill_counts.csv")
    save_results(__file__, results)


if __name__ == "__main__":
    main()
