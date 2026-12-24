"""Section 6.3: repositories that hold skills in GitSkills but whose agents never called one.

A skill counts when its SKILL.md lies in its own folder directly under .github/skills, .agents/skills or .claude/skills at
the repository root. It is available from its first commit (or the snapshot, if the commit is unknown), but not before the
agent platform first loaded a skill from that kind of folder.
Writes never_called.json.
Run:  python RQ1/scripts/compute_stats_never_called.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_tables import read, save_results  # noqa: E402


def main() -> None:
    s = read("sessions.parquet", columns=["repository", "created_at", "observable", "skill_session"])
    s = s[s.repository.notna()]
    skill = s.groupby("repository").skill_session.any()
    never = skill.index[~skill].intersection(s[s.observable].repository)

    files = read("gitskills_files.parquet")
    folder = files.path.str.extract(r"^(\.(?:github|agents|claude)/skills)/[^/]+/SKILL\.md$", expand=False)
    files = files[folder.notna()].assign(folder=folder)
    support = read("skill_introductions.csv", parse_dates=["folder_supported_from"]).groupby("folder").folder_supported_from.first()
    files["from"] = pd.concat([files.first_commit_at.fillna(files.snapshot_at), files.folder.map(support)], axis=1).max(axis=1)
    available = files.groupby("repository")["from"].min()

    holders = available.index.intersection(never)
    after = s[s.observable & s.repository.isin(holders)]
    after = after[after.created_at >= after.repository.map(available)].groupby("repository").size()
    save_results(__file__, {
        "repositories with session logs that never called a skill": len(never), "of these, repositories that hold a skill": len(holders),
        "without a logged session after the skill became available": len(holders) - len(after),
        "with a logged session after": len(after), "median number of these sessions": after.median()})


if __name__ == "__main__":
    main()
