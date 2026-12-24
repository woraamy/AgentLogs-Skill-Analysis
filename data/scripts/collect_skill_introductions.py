"""Find the commit that introduced skills in each repository that stores its own skills.

A skill root is a folder that holds skills: the folders the repository's logged skills were read from, plus
.github/skills, .agents/skills, .claude/skills and .claude/commands. A skill is a direct sub-folder with a SKILL.md (any
case), or a Markdown file under .claude/commands; symbolic links are followed. For each repository and root the script
looks up, on the default branch, the earliest commit at which the root holds a skill, and whether all skills were gone
again before the logs end. The oldest commit that touches the root is checked first; if it holds no skill, later commits
are searched by bisection. Dates are committer dates.

Uses the GitHub REST API (about 15,000 requests, three hours at the hourly limit) and needs GITHUB_TOKEN. Responses are
cached in data/raw/github_cache/introduction_rest, so the script can be restarted. With --cached-only nothing is requested.

Output: data/interim/skill_introductions.parquet, one row per repository and root.
Run:    python data/scripts/collect_skill_introductions.py   (after build_skill_metadata.py)
"""
import argparse
import base64
import hashlib
import json
import os
import posixpath
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from shared_paths import GITHUB_CACHE, INTERIM

CACHE = GITHUB_CACHE / "introduction_rest"
TOKEN = os.environ.get("GITHUB_TOKEN")
STANDARD_ROOTS = [".github/skills", ".agents/skills", ".claude/skills", ".claude/commands"]
MAX_BISECT = 12
cached_only = False


class NotCached(Exception):
    pass


def skill_root(path: str) -> str | None:
    """Folder that holds the skills: two levels above SKILL.md, or the folder of a command file."""
    parts = path.split("/")
    parts = parts[:-2] if parts[-1].lower() == "skill.md" else parts[:-1]
    return "/".join(parts) or None


def is_command_root(root: str) -> bool:
    return bool(re.search(r"\.claude/commands$", root))


def is_skill(name: str) -> bool:
    return name.lower() == "skill.md"


def keep(path: str, data):
    """Only the fields that are read below, so the cache stays small."""
    if "/git/trees/" in path:
        return {"truncated": bool(data.get("truncated")),
                "tree": [{key: entry.get(key) for key in ("path", "type", "mode", "sha")} for entry in data.get("tree", [])]}
    if "/git/blobs/" in path:
        return {"text": base64.b64decode(data.get("content") or "").decode("utf-8", "replace")}
    if path.endswith("/commits"):
        return [{"sha": item["sha"], "date": item["commit"]["committer"]["date"]} for item in data]
    return {"sha": data["sha"], "date": data["commit"]["committer"]["date"],
            "files": [{"filename": item["filename"], "status": item["status"]} for item in data.get("files", [])]}


def request(url: str) -> dict:
    headers = {"User-Agent": "skill-usage-study", "Accept": "application/vnd.github+json", "Authorization": f"Bearer {TOKEN}"}
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
                last = re.search(r'[?&]page=(\d+)>; rel="last"', response.headers.get("Link") or "")
                record = {"status": "ok", "data": json.loads(response.read()), "last_page": int(last.group(1)) if last else None}
                if int(response.headers.get("X-RateLimit-Remaining") or 100) < 20:
                    time.sleep(max(float(response.headers["X-RateLimit-Reset"]) - time.time(), 0) + 1)
                return record
        except urllib.error.HTTPError as error:
            if error.code in (404, 409, 422):  # missing, empty repository, unknown commit
                return {"status": "not_found"}
            if error.code == 429 or (error.code == 403 and (error.headers.get("Retry-After") or error.headers.get("X-RateLimit-Remaining") == "0")):
                time.sleep(max(float(error.headers.get("Retry-After") or float(error.headers["X-RateLimit-Reset"]) - time.time()), 5) + 1)
            elif error.code in (403, 451):  # blocked or taken down
                return {"status": "forbidden"}
            else:
                time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            time.sleep(2 ** attempt)
    return {"status": "error"}


def get(path: str, params: dict | None = None) -> dict:
    url = "https://api.github.com" + path + ("?" + urllib.parse.urlencode(params) if params else "")
    cache = CACHE / f"{hashlib.md5(url.encode()).hexdigest()}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if cached_only:
        raise NotCached
    record = request(url)
    if record["status"] == "ok":
        record["data"] = keep(path, record["data"])
    if record["status"] != "error":
        cache.write_text(json.dumps({"url": url, **record}))
    return record


def tree(repository: str, sha: str, recursive: bool = False) -> list[dict]:
    record = get(f"/repos/{repository}/git/trees/{sha}", {"recursive": 1} if recursive else None)
    return record["data"]["tree"] if record["status"] == "ok" else []


def folder_sha(repository: str, commit: str, path: str, hops: int = 3) -> str | None:
    """Tree of a folder at a commit, following symbolic links inside the repository."""
    parts, current, walked = [part for part in path.split("/") if part], commit, []
    for i, part in enumerate(parts):
        entry = next((item for item in tree(repository, current) if item["path"] == part), None)
        if entry and entry["type"] == "tree":
            current = entry["sha"]
            walked.append(part)
        elif entry and entry.get("mode") == "120000" and hops:
            blob = get(f"/repos/{repository}/git/blobs/{entry['sha']}")
            target = blob["data"]["text"].strip() if blob["status"] == "ok" else ""
            joined = posixpath.normpath(posixpath.join("/".join(walked), target, *parts[i + 1:]))
            return None if not target or target.startswith("/") or joined.startswith("..") else folder_sha(repository, commit, joined, hops - 1)
        else:
            return None
    return current


def holds_skill(repository: str, commit: str, root: str) -> bool:
    sha = folder_sha(repository, commit, root)
    entries = tree(repository, sha, recursive=True) if sha else []
    if is_command_root(root):
        return any(e["type"] == "blob" and "/" not in e["path"] and e["path"].lower().endswith(".md") for e in entries)
    if any(e["type"] == "blob" and e["path"].count("/") == 1 and is_skill(e["path"].split("/")[1]) for e in entries):
        return True
    for e in entries:
        if "/" not in e["path"] and e.get("mode") == "120000":
            inner = folder_sha(repository, commit, f"{root}/{e['path']}")
            if inner and any(item["type"] == "blob" and is_skill(item["path"]) for item in tree(repository, inner)):
                return True
    return False


def adds_skill(repository: str, commit: str, root: str) -> bool:
    """Cheaper check for the common case: the commit itself adds or changes a skill file under the root."""
    record = get(f"/repos/{repository}/commits/{commit}")
    for item in record["data"]["files"] if record["status"] == "ok" else []:
        if item["filename"].startswith(root + "/") and item["status"] != "removed":
            rest = item["filename"][len(root) + 1:].split("/")
            if (is_command_root(root) and len(rest) == 1 and rest[0].lower().endswith(".md")) or (len(rest) == 2 and is_skill(rest[1])):
                return True
    return False


def introduction(repository: str, root: str, logs_end: pd.Timestamp) -> dict:
    result = {"repository": repository, "root": root, "status": "error", "introduced_at": None, "introduction_commit": None, "removed_at": None}

    def commit(page: int) -> dict | None:  # page 1 is the most recent commit that touches the root
        record = get(f"/repos/{repository}/commits", {"path": root, "per_page": 1, "page": page})
        return record["data"][0] if record["status"] == "ok" and record["data"] else None

    try:
        first = get(f"/repos/{repository}/commits", {"path": root, "per_page": 1})
        if first["status"] != "ok" or not first["data"]:
            result["status"] = {"ok": "root_absent", "error": "error"}.get(first["status"], "repository_unreachable")
            return result
        total, latest = first.get("last_page") or 1, first["data"][0]
        oldest = commit(total) if total > 1 else latest
        if oldest is None:
            return result
        found = None
        if adds_skill(repository, oldest["sha"], root) or holds_skill(repository, oldest["sha"], root):
            found = oldest
        elif total > 1 and holds_skill(repository, latest["sha"], root):
            found, low, high, steps = latest, 1, total - 1, 0
            while low <= high and steps < MAX_BISECT:
                middle, steps = (low + high + 1) // 2, steps + 1
                candidate = commit(middle)
                if candidate and holds_skill(repository, candidate["sha"], root):
                    found, low = candidate, middle + 1
                else:
                    high = middle - 1
        if found is None:
            result["status"] = "no_skill_in_history"
            return result
        result.update(status="ok", introduced_at=found["date"], introduction_commit=found["sha"])
        if pd.Timestamp(latest["date"]).tz_localize(None) < logs_end and not holds_skill(repository, latest["sha"], root):
            result["removed_at"] = latest["date"]
    except NotCached:
        result["status"] = "not_cached"
    return result


def roots_to_search() -> pd.DataFrame:
    """Repositories with a skill session that loaded a skill stored in the repository, and their skill roots."""
    calls = pd.read_parquet(INTERIM / "skill_call_versions.parquet", columns=["session_id", "repository", "skill_name", "content_version"])
    versions = pd.read_parquet(INTERIM / "skill_version_facts.parquet").set_index("version_id")
    pairs = pd.read_parquet(INTERIM / "skill_pairs.parquet", columns=["skill_name", "repository", "stored"])
    sessions = pd.read_parquet(INTERIM / "sessions.parquet", columns=["session_id", "observable"])
    calls = calls.merge(sessions[sessions.observable], on="session_id")
    stored = pairs[pairs.stored.isin(["repository", "mixed"])]
    calls = calls.merge(stored, on=["skill_name", "repository"])
    paths = calls.content_version.map(pd.read_parquet(INTERIM / "skill_versions.parquet").set_index("version_id").file_path)
    paths = paths.where(calls.content_version.map(versions.location).isin(["repository", "plugin"]))
    logged = pd.DataFrame({"repository": calls.repository, "root": paths.dropna().map(skill_root)}).dropna().assign(from_logs=True)
    standard = pd.MultiIndex.from_product([calls.repository.unique(), STANDARD_ROOTS], names=["repository", "root"]).to_frame(index=False)
    roots = pd.concat([logged, standard.assign(from_logs=False)])
    return roots.groupby(["repository", "root"], as_index=False).from_logs.any()


def main() -> None:
    global cached_only
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cached-only", action="store_true", help="use only responses that are already in the cache")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cached_only = args.cached_only
    if not cached_only and not TOKEN:
        raise SystemExit("Set GITHUB_TOKEN: without it GitHub allows only 60 requests per hour.")
    CACHE.mkdir(parents=True, exist_ok=True)
    logs_end = pd.read_parquet(INTERIM / "sessions.parquet", columns=["created_at"]).created_at.max()
    roots = roots_to_search()
    with ThreadPoolExecutor(args.workers) as pool:
        found = pd.DataFrame(pool.map(lambda r: introduction(r.repository, r.root, logs_end), roots.itertuples(index=False)))
    found = found.merge(roots, on=["repository", "root"])
    for column in ("introduced_at", "removed_at"):
        found[column] = pd.to_datetime(found[column], utc=True).dt.tz_localize(None)
    found.to_parquet(INTERIM / "skill_introductions.parquet", index=False)
    print(f"{len(found):,} repository-folder pairs in {found.repository.nunique():,} repositories; {found.status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
