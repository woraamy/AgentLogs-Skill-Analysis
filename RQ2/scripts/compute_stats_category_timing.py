"""RQ2, Finding 8: when in a session agents call the skills of each category (numbers behind Figure 9).

Position = entry index of the call / last entry index of the session, averaged inside a repository and then over
repositories, over all sessions and inside the four session-length bands. A call is after the first file change when an
edit, apply_patch or create call comes earlier in the session.
Writes category_timing.json and category_timing.csv.
Run:  python RQ2/scripts/compute_stats_category_timing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_statistics import RepositoryBootstrap  # noqa: E402
from shared_tables import CATEGORIES, FILE_CHANGE_TOOLS, LENGTH_BANDS, output_folder, read, save_results, study_calls, study_sessions  # noqa: E402

MEASURES = {"position": 1, "first_third": 100, "last_third": 100, "after_change": 100}   # the last three in %


def timing(calls: pd.DataFrame, band: str) -> list[dict]:
    boot, rows = RepositoryBootstrap(calls.repository), []
    for measure, scale in MEASURES.items():
        value, draws = boot.mean(calls, calls[measure])
        low, high = boot.interval(draws)
        rows.append({"band": band, "category": "all", "measure": measure, "value": scale * value, "low": scale * low, "high": scale * high,
                     "calls": len(calls), "repositories": calls.repository.nunique()})
        for category in CATEGORIES:
            mine, others = calls[calls.category == category], calls[calls.category != category]
            (value, draws), (rest, rest_draws) = boot.mean(mine, mine[measure]), boot.mean(others, others[measure])
            (low, high), (d_low, d_high) = boot.interval(draws), boot.interval(draws - rest_draws)
            rows.append({"band": band, "category": category, "measure": measure, "value": scale * value, "low": scale * low, "high": scale * high,
                         "minus_others": scale * (value - rest), "minus_others_low": scale * d_low, "minus_others_high": scale * d_high,
                         "calls": len(mine), "repositories": mine.repository.nunique()})
    return rows


def main() -> None:
    calls = study_calls(study_sessions())
    calls = calls[calls.category != "unclassified"].rename(columns={"relative_position": "position"})
    tools = read("tool_calls.parquet", columns=["session_id", "entry_index", "tool_name"])
    change = tools[tools.tool_name.isin(FILE_CHANGE_TOOLS)].groupby("session_id").entry_index.min()
    calls["first_third"], calls["last_third"] = calls.position < 1 / 3, calls.position >= 2 / 3
    calls["after_change"] = calls.session_id.map(change) < calls.entry_index

    table = pd.DataFrame(timing(calls, "all") + [r for b in LENGTH_BANDS for r in timing(calls[calls.length_band == b], b)])
    table.to_csv(output_folder(__file__) / "category_timing.csv", index=False, float_format="%.6g")
    by_category = table[table.category != "all"].set_index("category")
    results = {}
    for band in ["all", *LENGTH_BANDS]:
        t = by_category[by_category.band == band]
        results[f"sessions: {band}"] = {
            c: {m: t[t.measure == m].value[c] for m in MEASURES}
            | {"position minus other categories": (p := t[t.measure == "position"].loc[c]).minus_others, "ci": [p.minus_others_low, p.minus_others_high], "repositories": int(p.repositories)}
            for c in CATEGORIES}
    results["% of classified calls in sessions with fewer than 500 entries"] = 100 * calls.length_band.isin(LENGTH_BANDS[:2]).mean()
    length = calls.groupby(["category", "repository"]).log_entries.median()
    results["median log entries of the calls' sessions (median repository)"] = length.groupby("category").median().to_dict()
    save_results(__file__, results)


if __name__ == "__main__":
    main()
