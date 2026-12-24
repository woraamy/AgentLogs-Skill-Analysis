"""Choose one file per skill text, read its name and description, and define the distinct skills.

A logged version takes the file that matches its text (GitHub at a pull request's commit first, then GitHub's default
branch, then GitSkills in the same repository, then the logged text itself when the runtime kept the header, then a copy
elsewhere in GitSkills); without a match, the most similar file. The name and description of a skill in a repository come
from the header of its most-called version, headers the agent read or that belong to a matching file first. Skills that
share both name and description are one distinct skill.

Writes to data/interim:
  skill_pairs.parquet          one row per skill name and repository: where the skill is stored, its distinct skill, or
                               why it has no name and description
  skills.parquet               the distinct skills (skill_id, name, description), the input of the classification, and
                               their source: where the files with that name and description lie
  skill_version_facts.parquet  per version: matched by a GitHub or GitSkills file, and length of the skill file in tokens
  skill_call_versions.parquet  gains the column content_version (the version, or the file found for an unlogged skill)

Run:  python data/scripts/build_skill_metadata.py   (after both collect_skill_files_* scripts)
"""
import pandas as pd
import tiktoken

from shared_paths import INTERIM
from shared_skill_text import MATCHED, name_and_description, sha256, skill_key, split_header

PINNED = ("first_base", "first_head", "last_base", "last_head", "before_session")
VERIFIED = ("logged_header", "matching_file")
REASONS = ("not found by the runtime", "no logged text or file", "built-in without a published header", "no header")


def probe_id(skill: str, repository: str) -> str:
    return "probe-" + sha256(f"{skill}|{repository.lower()}")[:10]


def priority(f) -> int:
    matched = f.status in MATCHED
    if f.origin == "github":
        return (1 if matched else 6) if f.tier in PINNED else (2 if matched else 8)
    if f.origin == "logged":
        return 4
    return (3 if matched else 7) if f.tier != "elsewhere" else (5 if matched else 9)


def choose_files(versions: pd.DataFrame, github: pd.DataFrame, gitskills: pd.DataFrame) -> pd.DataFrame:
    """The file of every logged version, and of every skill without a logged text (a probe)."""
    files = pd.concat([github.assign(origin="github"), gitskills.assign(origin="gitskills")])
    files = files[files.text.notna()]
    logged = versions[versions.logged_header.notna()]
    kept = pd.DataFrame({"version_id": logged.version_id, "origin": "logged", "tier": "logged", "status": "identical", "similarity": 1.0,
                         "text": logged.logged_header + "\n" + logged.logged_body + "\n"})
    found = pd.concat([files[files.version_id.notna()], kept], ignore_index=True)
    found["priority"] = [priority(f) for f in found.itertuples()]
    found["matched"] = found.status.isin(MATCHED)
    found["first"] = found.priority.where(found.matched, -found.similarity)
    found = found.sort_values(["version_id", "matched", "first", "priority"], ascending=[True, False, True, True], kind="stable")
    probes = files[files.version_id.isna()].copy()
    probes["order"] = (probes.origin + probes.tier).map({"githubfirst_base": 0, "githubdefault_branch": 1}).fillna(2)
    probes = probes.sort_values(["pair_skill", "pair_repository", "order"], kind="stable").drop_duplicates(["pair_skill", "pair_repository"])
    probes["version_id"] = [probe_id(s, r) for s, r in zip(probes.pair_skill, probes.pair_repository)]
    return pd.concat([found.drop_duplicates("version_id"), probes])[["version_id", "status", "text"]]


def describe(versions: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    """Name, description and token length of each version."""
    v = files.merge(versions[["version_id", "location", "logged_header", "logged_body"]], on="version_id", how="outer").set_index("version_id")
    v["location"] = v.location.fillna("repository")  # files found for skills without a logged text
    encoder, rows = tiktoken.get_encoding("o200k_base"), []
    for r in v.itertuples():
        file = r.text if isinstance(r.text, str) else None
        header = split_header(file)[0] if file else ""
        if isinstance(r.logged_header, str):
            source, header = "logged_header", r.logged_header
        else:
            source = {"differs": "different_file", "unverified": "unverified_file"}.get(r.status, "matching_file") if header else None
        name, description = name_and_description(header)
        text = file or r.logged_body
        rows.append((r.Index, r.location, file is not None, source if name or description else None, name, description,
                     len(encoder.encode(text, disallowed_special=())) if text else None))
    return pd.DataFrame(rows, columns=["version_id", "location", "has_file", "source", "name", "description", "tokens"]).set_index("version_id")


def reason(calls: pd.DataFrame, facts: pd.DataFrame) -> str:
    if (calls.reply == "not_found").all():
        return REASONS[0]
    used = facts.loc[facts.index.intersection(calls.content_version.dropna())]
    if used.empty:
        return REASONS[1]
    return REASONS[2] if (used.location == "builtin").all() and not used.has_file.any() else REASONS[3]


def storage(locations: set) -> str:
    """Where a skill is stored; "mixed" when one name was loaded from the repository and from Copilot."""
    if "repository" in locations:
        return "mixed" if locations & {"builtin", "plugin"} else "repository"
    return "builtin" if "builtin" in locations else "plugin" if "plugin" in locations else "unresolved"


def build_pairs(calls: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (skill, repository), group in calls.groupby(["skill_name", "repository"]):
        use = group.content_version.value_counts()
        row = {"skill_name": skill, "repository": repository, "skill_key": skill_key(skill, repository),
               "stored": storage(set(facts.location.reindex(use.index)))}
        options = facts.loc[facts.index.intersection(use.index)].assign(calls=use).dropna(subset=["source"])
        if len(options):
            options["verified"] = options.source.isin(VERIFIED)
            options["rank"] = options.source.map({"logged_header": 1, "matching_file": 2, "different_file": 3, "unverified_file": 4})
            best = options.sort_values(["verified", "calls", "rank"], ascending=[False, False, True], kind="stable").iloc[0]
            row |= {"name": best["name"], "description": best.description, "described_in": best.location}
        else:
            row["no_description_because"] = reason(group, facts)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    versions = pd.read_parquet(INTERIM / "skill_versions.parquet")
    github = pd.read_parquet(INTERIM / "skill_files_github.parquet")
    gitskills = pd.read_parquet(INTERIM / "skill_files_gitskills.parquet")
    calls = pd.read_parquet(INTERIM / "skill_call_versions.parquet")
    files = choose_files(versions, github, gitskills)
    facts = describe(versions, files)

    probes = pd.Series([probe_id(s, r) for s, r in zip(calls.skill_name, calls.repository)], index=calls.index)
    calls["content_version"] = calls.version_id.fillna(probes.where(probes.isin(facts.index)))
    pairs = build_pairs(calls, facts)
    named = pairs[pairs.name.notna() & pairs.description.notna()]
    per_skill = named.groupby(["name", "description"]).repository.nunique().rename("repositories").reset_index()
    per_skill = per_skill.sort_values(["name", "repositories", "description"], ascending=[True, False, True]).reset_index(drop=True)
    per_skill.insert(0, "skill_id", [f"S{i:04d}" for i in range(1, len(per_skill) + 1)])
    pairs = pairs.merge(per_skill.drop(columns="repositories"), on=["name", "description"], how="left").drop(columns=["name", "description"])
    where = pairs.dropna(subset=["skill_id"]).groupby("skill_id").described_in.agg(lambda v: " and ".join(sorted(set(v))))
    per_skill["source"] = per_skill.skill_id.map(where)
    per_skill["description"] = per_skill.description.str.replace(r"\s+", " ", regex=True).str.strip()

    facts["matched_github"] = facts.index.isin(github[github.status.isin(MATCHED)].version_id)
    facts["matched_gitskills"] = facts.index.isin(gitskills[gitskills.status.isin(MATCHED)].version_id)
    facts.reset_index()[["version_id", "location", "matched_github", "matched_gitskills", "tokens"]].to_parquet(
        INTERIM / "skill_version_facts.parquet", index=False)
    calls.to_parquet(INTERIM / "skill_call_versions.parquet", index=False)
    pairs.to_parquet(INTERIM / "skill_pairs.parquet", index=False)
    per_skill[["skill_id", "name", "description", "source"]].to_parquet(INTERIM / "skills.parquet", index=False)
    print(f"{len(pairs):,} skill-repository pairs, {pairs.skill_id.notna().sum():,} with a name and description, {len(per_skill):,} distinct skills")
    print(pairs.stored.value_counts().to_string())
    print(pairs.no_description_because.value_counts().to_string())


if __name__ == "__main__":
    main()
