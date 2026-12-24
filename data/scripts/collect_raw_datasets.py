"""Download the two public input datasets into data/raw.

  AgentLogs v1.0   risenlab/agentlogs, revision 1.0-20261008      about 61 GB
  GitSkills        mvaccargiu/gitskills, revision ebab174          about 6 GB (artifacts and repos tables)

The request-type labels are a third input, from the replication package of "Fix This, Please" (arXiv:2612.28460). Save its
session_classifications.parquet (87 MB; sha256 36be6fc58ae9823568cba778eb6f1a8ad536251d1e1b9774ef3a5fbd13ddee1e) as
data/raw/request_types/session_classifications.parquet.

Existing files are skipped, so an interrupted download can be restarted.
Run:  python data/scripts/collect_raw_datasets.py
"""
from huggingface_hub import snapshot_download

from shared_paths import AGENTLOGS, GITSKILLS, REQUEST_TYPES

DOWNLOADS = [
    ("risenlab/agentlogs", "1.0-20261008", AGENTLOGS, None),
    ("mvaccargiu/gitskills", "ebab17454a7c236f8f26b183567f1a126f42e3f8", GITSKILLS,
     ["README.md", "data/artifacts/*", "data/repos/*"]),
]


def main() -> None:
    for repo, revision, folder, patterns in DOWNLOADS:
        print(f"{repo}@{revision} -> {folder}", flush=True)
        snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=folder, allow_patterns=patterns)
    if not REQUEST_TYPES.exists():
        print(f"Still missing: the request-type labels, {REQUEST_TYPES}")


if __name__ == "__main__":
    main()
