"""Retrieve the skill files from GitHub and compare them with the text the agent read.

For each logged version of a repository-stored skill, the file is requested at a series of commits until its body equals
the logged text: base and head commit of the pull request of the first and of the last session that show the version, the
last commit before the first session, and the current default branch. Plugin skills are requested from the default branch
of the plugin's repository. For skills that have no logged text, the usual skill folders are tried.

Responses are cached in data/raw/github_cache/skill_files, so the script can be stopped and restarted. Set GITHUB_TOKEN
to look up commits by date. With --cached-only nothing is requested from GitHub.

Output: data/interim/skill_files_github.parquet, one row per file found.
Run:    python data/scripts/collect_skill_files_github.py   (after build_skill_versions.py)
"""
import argparse
import hashlib
import json
import os
import posixpath
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import duckdb
import pandas as pd

from shared_paths import GITHUB_CACHE, INTERIM, table
from shared_skill_text import MATCHED, compare

CACHE = GITHUB_CACHE / "skill_files"
TOKEN = os.environ.get("GITHUB_TOKEN")
SYMLINK = re.compile(r"^[^\s]+\.(?:md|markdown)$", flags=re.I)
USUAL_PATHS = (".github/skills/{}/SKILL.md", ".claude/skills/{}/SKILL.md", ".agents/skills/{}/SKILL.md", "skills/{}/SKILL.md",
               ".claude/commands/{}.md")
API_LOCK = threading.Lock()
cached_only = False


def request(url: str, accept: str | None = None) -> tuple[str, bytes | None]:
    headers = {"User-Agent": "skill-usage-study"} | ({"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}) | ({"Accept": accept} if accept else {})
    for attempt in range(5):
        try:
            return "ok", urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30).read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return "not_found", None
            if error.code == 429 or (error.code == 403 and error.headers.get("X-RateLimit-Remaining") == "0"):
                time.sleep(min(int(error.headers.get("Retry-After") or 30 * (attempt + 1)), 300))
            elif error.code in (403, 451):
                return "error", None
            else:
                time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return "error", None


def cached(key: str, fetch) -> dict:
    path = CACHE / f"{hashlib.md5(key.encode()).hexdigest()}.json"
    if path.exists():
        return json.loads(path.read_text())
    if cached_only:
        return {"status": "error"}
    record = fetch()
    if record["status"] != "error":
        path.write_text(json.dumps(record))
    return record


def file_at(repository: str, ref: str, path: str, hops: int = 3) -> dict:
    url = f"https://raw.githubusercontent.com/{repository}/{ref}/{urllib.parse.quote(path)}"

    def fetch():
        status, body = request(url)
        return {"url": url, "status": status, "text": body.decode("utf-8", "replace") if body else None}

    record = cached(f"raw|{url}", fetch)
    text = record.get("text")
    if hops and text and SYMLINK.match(text.strip()):  # a symbolic link is returned as the path it points to
        target = posixpath.normpath(posixpath.join(posixpath.dirname(path), text.strip()))
        if not target.startswith(".."):
            followed = file_at(repository, ref, target, hops - 1)
            return followed if followed["status"] == "ok" else record
    return record


def commit_before(repository: str, path: str, moment: pd.Timestamp) -> str | None:
    query = urllib.parse.urlencode({"path": path, "until": moment.strftime("%Y-%m-%dT%H:%M:%SZ"), "per_page": 1})
    url = f"https://api.github.com/repos/{repository}/commits?{query}"

    def fetch():
        if not TOKEN:
            return {"status": "error"}
        with API_LOCK:
            status, body = request(url, "application/vnd.github+json")
        commits = json.loads(body) if body else []
        return {"url": url, "status": "ok" if commits else status if status != "ok" else "not_found", "sha": commits[0]["sha"] if commits else None}

    return cached(f"api|{url}", fetch).get("sha")


def result(target: dict, tier: str, repository: str, ref: str, path: str, record: dict) -> dict:
    status, similarity = compare(record.get("text"), target.get("logged_body"))
    return {"version_id": target.get("version_id"), "pair_repository": target.get("pair_repository"), "pair_skill": target.get("pair_skill"),
            "tier": tier, "file_repository": repository, "ref": ref, "path": path, "url": record.get("url"), "text": record.get("text"),
            "status": "fetch_error" if record["status"] == "error" else status, "similarity": similarity}


def repository_skill(v: dict) -> list[dict]:
    rows, tried = [], set()
    for tier in ("first_base", "first_head", "last_base", "last_head", "before_session", "default_branch"):
        ref = ("HEAD" if tier == "default_branch" else commit_before(v["repository"], v["file_path"], v["first_session_at"])
               if tier == "before_session" else v[tier])
        if not isinstance(ref, str) or not ref or ref in tried:
            continue
        tried.add(ref)
        rows.append(result(v, tier, v["repository"], ref, v["file_path"], file_at(v["repository"], ref, v["file_path"])))
        if rows[-1]["status"] in MATCHED:
            break
    return rows


def plugin_skill(v: dict) -> list[dict]:
    rows, parts = [], v["plugin_dir"].removeprefix("github-com-").split("-")
    if not v["plugin_dir"].startswith("github-com-"):
        return rows
    for i in range(1, len(parts)):  # the folder name does not show where the owner ends and the repository begins
        repository = f"{'-'.join(parts[:i])}/{'-'.join(parts[i:])}"
        record = file_at(repository, "HEAD", v["file_path"])
        if record["status"] != "not_found":
            rows.append(result(v, "plugin", repository, "HEAD", v["file_path"], record))
            if rows[-1]["status"] in MATCHED:
                break
    return rows


def unlogged_skill(p: dict) -> list[dict]:
    rows = []
    for tier, ref in (("first_base", p["base"]), ("default_branch", "HEAD")):
        if not isinstance(ref, str) or not ref:
            continue
        for template in USUAL_PATHS:
            path = template.format(p["lookup"])
            record = file_at(p["pair_repository"], ref, path)
            if record["status"] != "not_found":
                rows.append(result(p, tier, p["pair_repository"], ref, path, record))
        if any(row["status"] != "fetch_error" for row in rows):
            break
    return rows


def unlogged_pairs() -> pd.DataFrame:
    """Skills of a repository that never show a logged text, although the runtime did not refuse every call."""
    return duckdb.sql(f"""
        WITH calls AS (SELECT * FROM read_parquet('{INTERIM}/skill_call_versions.parquet')),
        pairs AS (SELECT skill_name AS pair_skill, repository AS pair_repository, any_value(lookup) AS lookup FROM calls GROUP BY 1, 2
            HAVING bool_and(version_id IS NULL) AND bool_or(reply <> 'not_found'))
        SELECT p.*, arg_min(pr.base.sha, s.created_at) FILTER (WHERE pr.base.sha IS NOT NULL) AS base
        FROM pairs p JOIN calls c ON c.skill_name = p.pair_skill AND c.repository = p.pair_repository
        JOIN read_parquet('{INTERIM}/sessions.parquet') s USING (session_id)
        LEFT JOIN read_parquet('{table("pull_requests")}', union_by_name=true) pr ON pr.id = s.pull_request_id GROUP BY ALL""").df()


def main() -> None:
    global cached_only
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cached-only", action="store_true", help="use only responses that are already in the cache")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cached_only = args.cached_only
    CACHE.mkdir(parents=True, exist_ok=True)

    versions = pd.read_parquet(INTERIM / "skill_versions.parquet")
    jobs = [(repository_skill, v) for v in versions[versions.location == "repository"].to_dict("records")]
    jobs += [(plugin_skill, v) for v in versions[versions.location == "plugin"].to_dict("records")]
    jobs += [(unlogged_skill, p) for p in unlogged_pairs().to_dict("records")]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for found in pool.map(lambda job: job[0](job[1]), jobs) for row in found]
    files = pd.DataFrame(rows)
    files.to_parquet(INTERIM / "skill_files_github.parquet", index=False)
    print(f"{len(jobs):,} skills looked up; {files[files.status.isin(MATCHED)].version_id.nunique():,} of {len(versions):,} logged versions "
          f"matched by a GitHub file")
    print(files.groupby("tier").status.value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
