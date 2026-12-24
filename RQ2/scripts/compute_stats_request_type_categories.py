"""RQ2, Finding 7: which skill categories agents use for which request types (numbers behind Figure 8).

Lift = the % of a request type's skill sessions that use the category / the same % for all skill sessions in the same
repositories, both averaged over repositories. A session counts under each of its request types.
Writes request_type_categories.json and request_type_categories.csv.
Run:  python RQ2/scripts/compute_stats_request_type_categories.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_statistics import RepositoryBootstrap  # noqa: E402
from shared_tables import CATEGORIES, REQUEST_TYPES, output_folder, save_results, study_calls, study_sessions  # noqa: E402


def main() -> None:
    s = study_sessions()
    calls = study_calls(s)
    used = pd.crosstab(calls.session_id, calls.category).reindex(columns=CATEGORIES, fill_value=0) > 0
    sessions = s[s.request_kind.eq("prompt")][["session_id", "repository", "request_types"]].join(used[used.any(axis=1)], on="session_id", how="inner")
    boot, rows = RepositoryBootstrap(sessions.repository), []
    by_type = sessions.explode("request_types")
    overall = {c: 100 * boot.mean(sessions, sessions[c])[0] for c in CATEGORIES}
    for kind in REQUEST_TYPES:
        mine = by_type[by_type.request_types == kind]
        same = sessions[sessions.repository.isin(mine.repository)]
        for c in CATEGORIES:
            share = boot.mean(mine, mine[c])
            lift, low, high = boot.ratio(share, boot.mean(same, same[c]))
            rows.append({"request_type": kind, "category": c, "sessions": len(mine), "repositories": mine.repository.nunique(), "percent": 100 * share[0],
                         "lift": lift, "lift_low": low, "lift_high": high, "clear": low > 1 or high < 1})
    table = pd.DataFrame(rows)
    clear = table[table.clear]
    table.to_csv(output_folder(__file__) / "request_type_categories.csv", index=False, float_format="%.6g")
    save_results(__file__, {
        "sessions": len(sessions), "% of skill sessions that use the category, all request types": overall,
        "clear lifts (95% interval excludes 1)": {f"{r.request_type}, {r.category}": {"lift": r.lift, "%": r.percent} for r in clear.itertuples()},
        "sessions of question_general": int(table.sessions[table.request_type == "question_general"].iloc[0]),
        "lift of failure_log and Debug & Analysis": table[(table.request_type == "failure_log") & (table.category == "Debug & Analysis")].lift.iloc[0]})


if __name__ == "__main__":
    main()
