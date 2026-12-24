"""Look for the skill files in GitSkills, the fallback when GitHub has no matching file.

For each logged version (and each skill without a logged text) the best file is kept from up to four places: the same path
in the same repository, a SKILL.md in a folder named after the skill, a SKILL.md whose header names the skill, and any
file in GitSkills whose body equals the logged text. GitSkills keeps the text of identical files once, so copies are
resolved through the file hash.

Output: data/interim/skill_files_gitskills.parquet
Run:    python data/scripts/collect_skill_files_gitskills.py   (after build_skill_versions.py; reads the local snapshot)
"""
from concurrent.futures import ProcessPoolExecutor

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from collect_skill_files_github import unlogged_pairs
from shared_paths import GITSKILLS, INTERIM
from shared_skill_text import MATCHED, compare, sha256, split_header

ARTIFACTS = GITSKILLS / "data" / "artifacts"
RANK = {"identical": 3, "whitespace_only": 2, "differs": 1, "unverified": 1, "not_found": 0}


def same_body(job: tuple) -> pd.DataFrame:
    """Files of one GitSkills part whose body equals a logged text."""
    path, wanted = job
    hits = []
    for batch in pq.ParquetFile(path).iter_batches(20_000, columns=["repo_full_name", "path", "content", "dedup_primary"]):
        frame = batch.to_pandas()
        frame = frame[(frame.dedup_primary == 1) & frame.content.notna()]
        frame = frame.assign(body=[sha256(split_header(text)[1]) for text in frame.content])
        hits.append(frame[frame.body.isin(wanted)])
    return pd.concat(hits)


def best(files: pd.DataFrame, logged_body: str | None) -> dict | None:
    choice, choice_key = None, (-1, -1.0)
    for f in files.sort_values(["repo_full_name", "path"]).itertuples():
        text = f.content if isinstance(f.content, str) else None
        status, similarity = compare(text, logged_body)
        if (RANK[status], similarity) > choice_key:
            choice_key = (RANK[status], similarity)
            choice = {"file_repository": f.repo_full_name, "path": f.path, "text": text, "status": status, "similarity": similarity}
    return choice


def main() -> None:
    versions = pd.read_parquet(INTERIM / "skill_versions.parquet")
    versions["lookup"] = versions.context_name.str.strip().str.lower()
    targets = versions[["version_id", "location", "repository", "file_path", "lookup", "logged_body"]]
    pairs = unlogged_pairs().assign(location="repository", repository=lambda d: d.pair_repository)
    targets = pd.concat([targets, pairs.drop(columns="base")], ignore_index=True).astype(object)
    targets = targets.where(targets.notna(), None)

    con = duckdb.connect()
    repositories = targets[targets.location == "repository"]
    con.register("repos", pd.DataFrame({"repo": repositories.repository.str.lower().unique()}))
    con.register("paths", pd.DataFrame({"path": repositories.file_path.dropna().str.lower().unique()}))
    con.execute(f"""CREATE TABLE files AS SELECT lower(a.repo_full_name) AS repo, a.repo_full_name, a.path, a.file_sha,
            lower(trim(coalesce(a.name, ''))) AS header_name, lower(regexp_extract(a.path, '([^/]+)/[^/]+$', 1)) AS folder
        FROM read_parquet('{ARTIFACTS}/*.parquet') a SEMI JOIN repos ON lower(a.repo_full_name) = repos.repo
        WHERE lower(a.filename) = 'skill.md' OR lower(a.path) IN (SELECT path FROM paths)""")
    local = con.execute(f"""SELECT f.*, t.content FROM files f LEFT JOIN (
            SELECT a.file_sha, any_value(a.content) AS content FROM read_parquet('{ARTIFACTS}/*.parquet') a
            SEMI JOIN files ON a.file_sha = files.file_sha WHERE a.dedup_primary = 1 GROUP BY 1) t USING (file_sha)""").df()
    by_repo = dict(tuple(local.groupby("repo")))
    wanted = {sha256(body) for body in versions.logged_body}
    with ProcessPoolExecutor() as pool:
        copies = pd.concat(pool.map(same_body, [(path, wanted) for path in sorted(ARTIFACTS.glob("*.parquet"))]))
    by_body = dict(tuple(copies.groupby("body")))

    rows = []
    for t in targets.to_dict("records"):
        places, files = {}, by_repo.get(t["repository"].lower()) if t["repository"] and t["location"] == "repository" else None
        if files is not None:
            if t["file_path"]:
                places["same_path"] = files[files.path.str.lower() == t["file_path"].lower()]
            places["same_folder"] = files[files.folder == t["lookup"]]
            places["same_header"] = files[files.header_name == t["lookup"]]
        if t["logged_body"] is not None and sha256(t["logged_body"]) in by_body:
            places["elsewhere"] = by_body[sha256(t["logged_body"])]
        for tier, candidates in places.items():
            found = best(candidates, t["logged_body"])
            if found:
                rows.append({"version_id": t["version_id"], "pair_repository": t.get("pair_repository"), "pair_skill": t.get("pair_skill"),
                             "tier": tier, **found})
    files = pd.DataFrame(rows)
    files.to_parquet(INTERIM / "skill_files_gitskills.parquet", index=False)
    print(f"{files[files.status.isin(MATCHED)].version_id.nunique():,} of {len(versions):,} logged versions matched by a GitSkills file")
    print(files.groupby("tier").status.value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
