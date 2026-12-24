"""RQ2 method (Section 3.3.2): skill texts, names and descriptions behind the classification, and the RQ2 sample.

A pair is a skill name in one repository. A text is one version of a skill file as an agent read it.
Writes classification_sample.json.
Run:  python RQ2/scripts/compute_stats_classification_sample.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_tables import read, save_results, study_calls, study_sessions  # noqa: E402


def size(calls: pd.DataFrame) -> dict:
    return {"calls": len(calls), "sessions": calls.session_id.nunique(), "repositories": calls.repository.nunique(),
            "distinct skills": calls.skill_id.nunique()}


def main() -> None:
    s = study_sessions()
    calls = study_calls(s)
    texts = read("skill_texts.parquet")
    texts = texts[texts.session_id.isin(s.session_id[s.skill])]
    distinct = texts.dropna(subset=["text_id"]).groupby("text_id")[["matched_github", "matched_gitskills"]].any()
    pairs = calls.groupby(["repository", "skill_name"]).agg(
        texts=("text_id", "nunique"), skill_id=("skill_id", "first"), missing=("no_description_because", "first"))
    classified = calls[calls.category != "unclassified"]
    by_person = classified[classified.started_by != "automated"]
    left_out = calls[~calls.repository.isin(classified.repository)].groupby("repository").skill_name
    automated = s[s.skill & s.started_by.eq("automated")]

    save_results(__file__, {
        "skill texts in the logs": {
            "blocks": len(texts), "% of blocks without a YAML header": 100 * (~texts.has_header).mean(), "distinct texts": len(distinct),
            "% matched by a file on GitHub": 100 * distinct.matched_github.mean(), "% matched by a file in GitSkills": 100 * distinct.matched_gitskills.mean(),
            "matched only by GitSkills": int((distinct.matched_gitskills & ~distinct.matched_github).sum())},
        "name-repository pairs": {
            "pairs": len(pairs), "with more than one text": int((pairs.texts > 1).sum()), "with a name and description": int(pairs.skill_id.notna().sum()),
            "without, by reason": pairs.missing[pairs.skill_id.isna()].value_counts().to_dict()},
        "all skill calls": size(calls),
        "main sample (calls to classified skills)": size(classified) | {
            "% of calls": 100 * len(classified) / len(calls), "% of skill sessions": 100 * classified.session_id.nunique() / s.skill.sum()},
        "main sample, repository-stored skills": size(classified[classified.skill_source == "repository"]),
        "main sample, built-in or plugin skills only": size(classified[classified.skill_source == "platform"]),
        "repositories without a classified skill": {"repositories": len(left_out), "called only merge-branch": int(left_out.apply(lambda v: v.eq("merge-branch").all()).sum())},
        "automated skill sessions": {
            "sessions": len(automated), "in the main sample": int(automated.session_id.isin(classified.session_id).sum()),
            "% of the main sample": 100 * automated.session_id.isin(classified.session_id).sum() / classified.session_id.nunique()},
        "main sample without automated sessions": size(by_person)})


if __name__ == "__main__":
    main()
