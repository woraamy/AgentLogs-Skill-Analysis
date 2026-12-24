"""RQ3, Finding 11: merge rate, follow-up rounds and change size before and after a repository adds skills.

The design is described in data/scripts/shared_adoption.py; the output tokens of the same comparison are in RQ4.
Writes adoption.json, adoption.csv and adoption_monthly_profile.csv.
Run:  python RQ3/scripts/compute_stats_adoption.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

from shared_adoption import as_results, monthly_profile, run  # noqa: E402
from shared_tables import output_folder, save_results  # noqa: E402


def main() -> None:
    table, tasks = run(["merged", "follow_up", "log_lines", "log_files"])
    profile = monthly_profile(tasks, "merged")
    out = output_folder(__file__)
    table.to_csv(out / "adoption.csv", index=False, float_format="%.6g")
    profile.to_csv(out / "adoption_monthly_profile.csv", index=False, float_format="%.6g")
    save_results(__file__, as_results(table) | {"merge rate by month, relative to the month before adoption": profile.set_index("month").estimate.to_dict()})


if __name__ == "__main__":
    main()
