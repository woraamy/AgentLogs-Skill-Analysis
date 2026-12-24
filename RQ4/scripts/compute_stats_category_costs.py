"""RQ4, Finding 15 and Appendix 8.8: tokens and tool calls of the sessions of each skill category.

A session counts under every category of the skills it called. Writes category_costs.json.
Run:  python RQ4/scripts/compute_stats_category_costs.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

from shared_statistics import cliffs_delta, paired  # noqa: E402
from shared_tables import CATEGORIES, add_tool_counts, grouped_tool_calls, outcome_sessions, save_results  # noqa: E402


def main() -> None:
    s = outcome_sessions()
    s = s[s.main]
    s = add_tool_counts(s, grouped_tool_calls(s.session_id))
    s["delegation"] = s.ask_type.eq("Delegation").astype(float)
    tokens = s[s.has_tokens]
    classified = tokens[tokens.skill & (tokens.n_categories >= 1)]
    against_non_skill, against_skill, single = {}, {}, {}
    for c in CATEGORIES:
        f = tokens[tokens[c] | ~tokens.skill]
        against_non_skill[c] = {"output tokens": paired(f, "tokens_out", "ratio"), "output tokens, Cliff's delta": cliffs_delta(f, "tokens_out"),
                                "output tokens per tool call": paired(f, "tokens_per_call", "ratio")}
        against_skill[c] = paired(classified.assign(uses=classified[c]), "tokens_out", "ratio", "uses")
        only = s[(s[c] & (s.n_categories == 1)) | ~s.skill]
        single[c] = {name: paired(only, column, "ratio") for name, column in (("tool calls", "calls"), ("execution calls", "execute"), ("writing calls", "write"))}
        single[c]["input tokens"] = paired(only[only.has_tokens], "tokens_in", "ratio")
        single[c]["% Delegation asks"] = paired(only, "delegation", "rate")
    save_results(__file__, {
        "sessions that use the category, against non-skill sessions of the same repositories": against_non_skill,
        "output tokens, against the other skill sessions of the same repositories": against_skill,
        "sessions that use only this category, against non-skill sessions of the same repositories": single})


if __name__ == "__main__":
    main()
