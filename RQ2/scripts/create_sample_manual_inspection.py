"""RQ2 method: draw the random sample of 100 skills that two authors inspected (Section 3.3.2).

Writes sample_of_100_skills.csv (skill id, name, description) to extracted_data.
Run:  python RQ2/scripts/create_sample_manual_inspection.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

from shared_tables import output_folder, read  # noqa: E402

SEED = 20261029


def main() -> None:
    sample = read("skills.csv").sort_values("skill_id").sample(n=100, random_state=SEED)
    path = output_folder(__file__) / "sample_of_100_skills.csv"
    sample[["skill_id", "name", "description"]].to_csv(path, index=False)
    print(f"{len(sample)} skills -> {path.name}")


if __name__ == "__main__":
    main()
