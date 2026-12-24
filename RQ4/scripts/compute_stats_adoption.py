"""RQ4, Finding 16: output tokens per task before and after a repository adds skills.

Only tasks created before June 2026 have token counts. The design is described in data/scripts/shared_adoption.py.
Writes adoption.json and adoption.csv.
Run:  python RQ4/scripts/compute_stats_adoption.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

from shared_adoption import as_results, run  # noqa: E402
from shared_tables import output_folder, save_results  # noqa: E402


def main() -> None:
    table, _ = run(["log_tokens"])
    table.to_csv(output_folder(__file__) / "adoption.csv", index=False, float_format="%.6g")
    save_results(__file__, as_results(table))


if __name__ == "__main__":
    main()
