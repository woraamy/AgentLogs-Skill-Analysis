"""RQ3, Findings 9 and 10 and Appendix 8.3: merge rate, change size and follow-up rounds of skill-using and non-skill tasks,
with the RQ3 rows of Table 4 and the RQ3 sample sizes of Section 3.3.3.

"any session": a task uses skills when any of its sessions calls one. "first session": only its first session decides.
Writes outcomes.json.
Run:  python RQ3/scripts/compute_stats_outcomes.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared_statistics import adjusted, cliffs_delta, odds_ratio, paired  # noqa: E402
from shared_tables import CATEGORIES, CONTROLS, GH_AW, outcome_sessions, outcome_tasks, save_results  # noqa: E402

PAIRED = {"merged": "rate", "lines": "ratio", "files": "ratio", "follow_up": "rate"}


def outcomes(t: pd.DataFrame, only: tuple = tuple(PAIRED)) -> dict:
    out = {k: paired(t, k, PAIRED[k]) for k in only}
    out |= {f"{k}, after controls": adjusted(t, k, CONTROLS, "rate") for k in ("merged", "follow_up") if k in only}
    if "lines" in only:
        out["lines, after controls"] = adjusted(t.assign(log_lines=np.log1p(t.lines)), "log_lines", CONTROLS, "ratio")
    return out


def main() -> None:
    s = outcome_sessions()
    t = outcome_tasks(s)
    n = s[s.observable & s.in_study & s.window.eq("available")].repository.value_counts()
    s, t = s[s.main], t[t.main]
    by_first = t.assign(skill=t.skill_first)
    count = lambda mask, f=t: [int((mask & f.skill).sum()), int((mask & ~f.skill).sum())]  # noqa: E731
    later = t[t.skill & ~t.skill_first]
    save_results(__file__, {
        "sample, skill-using and non-skill": {
            "sessions": count(s.main, s), "tasks": count(t.main), "tasks with a merged or closed PR": count(t.merged.notna()), "tasks with a PR": count(t.lines.notna())},
        "any session": outcomes(t),
        "effect sizes": {"merged": odds_ratio(t, "merged"), "lines, Cliff's delta": cliffs_delta(t, "lines")},
        "without github/gh-aw": outcomes(t[t.repository != GH_AW], ("merged",)),
        "single-session tasks": outcomes(t[t.n_sessions == 1], ("merged",)),
        "first session": outcomes(by_first),
        "tasks that call a skill only after their first session": {"tasks": len(later), "% with a follow-up round": 100 * later.follow_up.mean()},
        "by ask type": {k: {"lines": paired(g, "lines", "ratio")} for k, g in t.groupby("ask_type")},
        "by skill category, against the non-skill tasks of the same repositories": {
            c: {k: paired(t[t[c] | ~t.skill], k, PAIRED[k]) for k in ("merged", "lines")} for c in CATEGORIES},
        "Table 4: repositories with 50+ sessions": outcomes(t[t.repository.isin(n.index[n >= 50])], ("merged", "lines"))})


if __name__ == "__main__":
    main()
