"""RQ4, Finding 14 and Appendix 8.7: tool calls and exploration in skill and non-skill sessions.

Exploration around the load: the first skill call of a session comes after k other tool calls. The tool calls before and
after it are compared with the calls at the same positions in non-skill sessions of the same repository (optionally also
of the same ask type) that have more than k calls; at least five such sessions are needed.
Writes tool_calls.json and exploration_around_load.csv.
Run:  python RQ4/scripts/compute_stats_tool_calls.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared_statistics import MIN_UNITS, RepositoryBootstrap, adjusted, paired  # noqa: E402
from shared_tables import CONTROLS, add_tool_counts, all_skill_calls, first_sessions, grouped_tool_calls, outcome_sessions, output_folder, save_results  # noqa: E402

BINS = {"10 calls before": (-10, -1), "20 calls after": (0, 19), "-20..-11": (-20, -11), "-10..-6": (-10, -6), "-5..-1": (-5, -1), "0..4": (0, 4),
        "5..9": (5, 9), "10..19": (10, 19), "20..39": (20, 39)}


def compare_sessions(s: pd.DataFrame) -> dict:
    tokens = s[s.has_tokens]
    tokens = tokens.assign(log_tokens=np.log(tokens.tokens_out), **{f"log_{c}": np.log1p(tokens[c]) for c in ("calls", "explore", "execute")})
    gap = {name: adjusted(tokens, "log_tokens", CONTROLS, "ratio", hold={c: tokens[c] for c in held})
           for name, held in {"nothing": [], "tool calls": ["log_calls"], "exploration calls": ["log_explore"], "execution calls": ["log_execute"],
                              "tool calls and exploration calls": ["log_calls", "log_explore"]}.items()}
    for fit in gap.values():
        fit["% of the gap accounted for"] = 100 * (1 - fit["log_ratio"] / gap["nothing"]["log_ratio"])
    return {"tool calls": paired(s, "calls", "ratio"), "tool calls with setup and skill calls": paired(s, "all_calls", "ratio"),
            "exploration calls": paired(s, "explore", "ratio"), "execution calls": paired(s, "execute", "ratio"), "writing calls": paired(s, "write", "ratio"),
            "exploration calls per writing call": paired(s, "explore_per_write", "ratio"), "output tokens per tool call": paired(tokens, "tokens_per_call", "ratio"),
            "output tokens after controls, holding fixed": gap}


def around_load(s: pd.DataFrame, tools: pd.DataFrame, match: list[str]) -> pd.DataFrame:
    """Share of exploration and writing calls around the first skill load, against matched non-skill sessions."""
    con = duckdb.connect()
    sessions = s[["session_id", "repository", "skill", "first_skill_entry"]].assign(match=s[match].fillna("?").agg("|".join, axis=1) if len(match) > 1 else s[match[0]])
    con.register("sessions", sessions)
    con.register("tools", tools[~tools.group.isin(["setup", "skill"])][["session_id", "call_index", "entry_index", "group"]].rename(columns={"group": "kind"}))
    con.register("bins", pd.DataFrame([(b, *v) for b, v in BINS.items()], columns=["bin", "low", "high"]))
    con.execute("""CREATE TABLE calls AS SELECT session_id, repository, match, skill, kind, first_skill_entry, entry_index,
            row_number() OVER (PARTITION BY session_id ORDER BY call_index) - 1 AS i FROM tools JOIN sessions USING (session_id)""")
    con.execute("""CREATE TABLE loads AS SELECT session_id, any_value(repository) AS repository, any_value(match) AS match,
            count(*) FILTER (WHERE entry_index < first_skill_entry) AS k FROM calls WHERE skill GROUP BY 1""")
    shares = "avg((kind = 'explore')::INT) AS explore, avg((kind = 'write')::INT) AS write"
    pairs = con.execute(f"""
        WITH own AS (SELECT l.session_id, l.repository, l.match, l.k, b.bin, {shares}
                FROM loads l JOIN calls c USING (session_id) JOIN bins b ON c.i - l.k BETWEEN b.low AND b.high GROUP BY ALL),
            length AS (SELECT session_id, match, count(*) AS n FROM calls WHERE NOT skill GROUP BY ALL),
            matched AS (SELECT p.match, p.k, b.bin, c.session_id, {shares}
                FROM (SELECT DISTINCT match, k FROM loads) p JOIN length s ON s.match = p.match AND s.n > p.k
                JOIN calls c ON c.session_id = s.session_id AND c.i - p.k BETWEEN -20 AND 39 JOIN bins b ON c.i - p.k BETWEEN b.low AND b.high GROUP BY ALL),
            expected AS (SELECT match, k, bin, count(*) AS sessions, avg(explore) AS matched_explore, avg(write) AS matched_write FROM matched GROUP BY ALL)
        SELECT * FROM own JOIN expected USING (match, k, bin) WHERE sessions >= {MIN_UNITS} ORDER BY session_id""").df()
    rows = []
    for b in BINS:
        g = pairs[pairs.bin == b]
        boot = RepositoryBootstrap(g.repository)
        for kind in ("explore", "write"):
            (own, own_draws), (other, other_draws) = boot.mean(g, g[kind]), boot.mean(g, g[f"matched_{kind}"])
            low, high = boot.interval(100 * (own_draws - other_draws))
            rows.append({"matched_on": " and ".join(match), "calls_from_load": b, "group": kind, "sessions": len(g), "repositories": g.repository.nunique(),
                         "skill_sessions_%": 100 * own, "matched_sessions_%": 100 * other, "difference": 100 * (own - other), "low": low, "high": high})
    return pd.DataFrame(rows)


def main() -> None:
    s = outcome_sessions()
    s["is_first"] = first_sessions(s)
    s = s[s.main]
    tools = grouped_tool_calls(s.session_id)
    s = add_tool_counts(s, tools)
    s["first_skill_entry"] = s.session_id.map(all_skill_calls().groupby("session_id").entry_index.min())
    results, profiles = {}, []
    for name, group in {"all sessions": s, "first sessions of a task": s[s.is_first]}.items():
        results[name] = compare_sessions(group)
        for match in (["repository"], ["repository", "ask_type"]):
            profile = around_load(group, tools, match)
            profiles.append(profile.assign(sessions_compared=name))
            results[name][f"% of tool calls around the skill load, matched on {' and '.join(match)}"] = {
                f"{r['group']}, {r['calls_from_load']}": {"skill": r["skill_sessions_%"], "matched": r["matched_sessions_%"], "difference": r["difference"], "ci": [r["low"], r["high"]]}
                for r in profile.to_dict("records")}
    pd.concat(profiles).to_csv(output_folder(__file__) / "exploration_around_load.csv", index=False, float_format="%.6g")
    save_results(__file__, results)


if __name__ == "__main__":
    main()
