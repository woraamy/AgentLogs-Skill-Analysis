"""RQ2, Finding 5 and Appendix 8.1: how far skills spread, and the names and descriptions of invoked skills.

A distinct skill is one name and description. Writes skills.json and skill_reach.csv (one row per distinct skill).
Run:  python RQ2/scripts/compute_stats_skills.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from shared_tables import output_folder, read, save_results, study_calls, study_sessions  # noqa: E402

USE_WHEN = r"\buse (?:this |the )?(?:skill )?when(?:ever)?\b"
TRIGGERS = r"\btrigger|\buse for\b"
NOT_FOR = r"\b(?:do not|don't|never) use\b|\bnot for\b"


def names_and_descriptions(skills: pd.DataFrame) -> dict:
    name, description = skills.name.astype(str), skills.description.astype(str)
    words = name.str.lower().str.split(r"[^a-z0-9]+", regex=True).explode()
    words = words[words != ""].groupby(level=0).unique().explode()          # each word once per skill
    return {
        "name length, characters (median)": name.str.len().median(), "name length, words (median)": name.str.split(r"[-_ :/.]+", regex=True).str.len().median(),
        "% lowercase and hyphen-separated": 100 * name.str.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*").mean(),
        "skills with a name containing": {"test/testing/tests": words.isin(["test", "tests", "testing"]).groupby(level=0).any().sum(),
                                          **words.value_counts()[["review", "pr", "code", "ci", "docs", "github", "fix"]].to_dict()},
        "description length, words (median)": skills.words.median(), "% that state when to use the skill": 100 * description.str.contains(USE_WHEN, case=False).mean(),
        "% that list trigger phrases": 100 * description.str.contains(TRIGGERS, case=False).mean(),
        "% that state when not to use the skill": 100 * description.str.contains(NOT_FOR, case=False).mean(),
        "descriptions that start with use": int(description.str.match(r"use\b", case=False).sum())}


def invoked_or_not(calls: pd.DataFrame) -> dict:
    """Median description length of a repository's invoked and never-invoked skills in the GitSkills snapshot."""
    files = read("gitskills_files.parquet")
    files = files[files.repository.isin(calls.repository) & (files.description_words > 0)]
    files["folder"] = files.path.str.extract(r"([^/]+)/SKILL\.md$", expand=False).str.lower()
    files["name"] = files.name.fillna(files.folder)
    files = files.dropna(subset=["folder"]).sort_values("path").drop_duplicates(["repository", "name"])
    called = set(zip(calls.repository, calls.skill_name))
    files["invoked"] = [(r, n) in called or (r, f) in called for r, n, f in zip(files.repository, files.name, files.folder)]
    both = files.groupby(["repository", "invoked"]).description_words.median().unstack().dropna()
    return {"repositories": len(both), "% where invoked skills have the shorter description": 100 * (both[True] < both[False]).mean(),
            "% where they have the longer one": 100 * (both[True] > both[False]).mean()}


def main() -> None:
    calls = study_calls(study_sessions())
    g = calls.dropna(subset=["skill_id"]).assign(owner=lambda d: d.repository.str.split("/").str[0]).groupby("skill_id")
    skills = read("skills.csv").set_index("skill_id").join(pd.DataFrame({"calls": g.size(), "repositories": g.repository.nunique(), "owners": g.owner.nunique()}), how="inner")
    skills["words"] = skills.description.str.split().str.len()

    top = skills.sort_values(["repositories", "calls"], ascending=False)
    columns = ["name", "repositories", "owners", "source", "calls"]
    results = {
        "distinct skills": len(skills),
        "repositories per skill": {"one": int((skills.repositories == 1).sum()), "% one": 100 * (skills.repositories == 1).mean(),
                                   "two to five": int(skills.repositories.between(2, 5).sum()), "more than five": int((skills.repositories > 5).sum())},
        "where skills are stored": skills.source.value_counts().to_dict(),
        "stored in some repositories and part of a plugin in others": skills.name[skills.source.str.contains(" and ")].tolist(),
        "calls per skill": {"median": skills.calls.median(), "most called": skills.sort_values("calls", ascending=False).head(3).set_index("name").calls.to_dict()},
        "skills called in more than five repositories": {i: r.to_dict() for i, r in top.loc[top.repositories > 5, columns].iterrows()},
        "names and descriptions": names_and_descriptions(skills),
        "description length and invocation": invoked_or_not(calls[calls.skill_source == "repository"]),
        "Spearman's rho, description length and number of calls": stats.spearmanr(skills.words, skills.calls).statistic}
    top[columns].to_csv(output_folder(__file__) / "skill_reach.csv")
    save_results(__file__, results)


if __name__ == "__main__":
    main()
