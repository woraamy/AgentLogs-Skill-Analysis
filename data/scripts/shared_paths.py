"""Folders used by the data scripts.

data/raw       downloaded inputs (about 67 GB, not in the repository)
data/interim   intermediate tables written by the collect_* and build_* scripts (not in the repository)
data/dataset   the study dataset that ships with the repository; the RQ scripts read only this folder

Set SKILL_STUDY_RAW or SKILL_STUDY_INTERIM to keep the two large folders on another disk.
"""
import os
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("SKILL_STUDY_RAW", DATA / "raw"))
INTERIM = Path(os.environ.get("SKILL_STUDY_INTERIM", DATA / "interim"))
DATASET = DATA / "dataset"

AGENTLOGS = RAW / "agentlogs"
GITSKILLS = RAW / "gitskills"
REQUEST_TYPES = RAW / "request_types" / "session_classifications.parquet"
GITHUB_CACHE = RAW / "github_cache"


def table(name: str) -> str:
    """Glob of one AgentLogs table, for DuckDB's read_parquet."""
    return str(AGENTLOGS / name / "**" / "*.parquet")
