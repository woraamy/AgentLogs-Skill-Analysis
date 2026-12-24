"""RQ4, Finding 13 and Appendix 8.9: outcomes of the tasks with token counts, and the merge rate at equal token use.

Writes merge_rate.json.
Run:  python RQ4/scripts/compute_stats_merge_rate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared_statistics import adjusted, odds_ratio, paired  # noqa: E402
from shared_tables import CONTROLS, GH_AW, TOKEN_END, outcome_sessions, outcome_tasks, save_results  # noqa: E402


def main() -> None:
    every = outcome_tasks(outcome_sessions()).query("main")
    t = every[every.tokens_out.notna()].assign(log_tokens=lambda f: np.log(f.tokens_out), log_lines=lambda f: np.log1p(f.lines))
    resolved = t[t.merged.notna()].copy()
    resolved["token_decile"] = pd.qcut(resolved.tokens_out.rank(method="first"), 10, labels=False).astype(str)
    early = every.created_at < TOKEN_END
    save_results(__file__, {
        "tasks with token counts": {
            "merged": paired(t, "merged", "rate"), "merged, odds ratio": odds_ratio(t, "merged"),
            "merged, first session decides the group": paired(t.assign(skill=t.skill_first), "merged", "rate"),
            "merged, without github/gh-aw": paired(t[t.repository != GH_AW], "merged", "rate"),
            "merged, developer-directed tasks": paired(t[~t.automated], "merged", "rate"),
            "merged, repository-stored skills": paired(t[t.skill_source == "repository"], "merged", "rate"),
            "lines": paired(t, "lines", "ratio"), "merged, after controls": adjusted(resolved, "merged", CONTROLS, "rate"),
            "merged, after controls, output tokens fixed": adjusted(resolved, "merged", CONTROLS, "rate", hold={"log_tokens": resolved.log_tokens}),
            "merged, after controls, same decile of output tokens": adjusted(resolved, "merged", [*CONTROLS, "token_decile"], "rate")},
        "all tasks, merged after controls": {
            "created before June 2026": adjusted(every[early], "merged", CONTROLS, "rate"), "created from June 2026": adjusted(every[~early], "merged", CONTROLS, "rate")}})


if __name__ == "__main__":
    main()
