# A First Look at Skill Usage by Coding Agents: Replication Package

Data and code for *A First Look at Skill Usage by Coding Agents: An Empirical Study of Agent Sessions on GitHub*. The paper studies how GitHub's cloud agent uses skills in 104,239 sessions of 742 public repositories.

- **RQ1** How prevalent and when are skills used across repositories, sessions, and tasks?
- **RQ2** What kinds of skills do agents invoke?
- **RQ3** How is skill usage associated with session outcomes?
- **RQ4** How is skill usage associated with session costs?

## Structure

```
data/
  scripts/          collect the raw data, build the dataset, and shared code (shared_*.py)
  dataset/          the study dataset (50 MB); every RQ script starts from it
  extracted_data/   counts of the Study Design section and Table 1
RQ1/ ... RQ4/
  scripts/          compute_stats_*.py (numbers), create_figure_*.py (figures)
  extracted_data/   results of the scripts (JSON and CSV)
  figures/          figures of the paper (PDF)
RQ2/manual_inspection/   the authors' inspection of 100 classified skills
```

## Reproduce the results

Python 3.12 or newer. The whole analysis runs on a laptop in a few minutes and needs no download beyond this repository.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

```bash
for f in {data,RQ1,RQ2,RQ3,RQ4}/scripts/{compute,create}_*.py; do python "$f" || break; done
```

Each script prints its results and writes them to `extracted_data/` or `figures/`. Figure scripts read the results of the statistics scripts, so after a change run `compute_stats_*` first. All random draws have fixed seeds, so the results are the same in every run.

`classify_skills.py` rebuilds the skill categories from the saved answers of the model. Asking the model again needs a GPU with 70 GB of memory; its header explains how.

## Where each result comes from

| Paper | Script | Result |
| --- | --- | --- |
| Section 3.2, Table 1 | `data/scripts/compute_stats_study_design.py` | `data/extracted_data/study_design.json`, `table_1.csv` |
| Section 3.3.2 | `RQ2/scripts/compute_stats_classification_sample.py`, `create_sample_manual_inspection.py`, `classify_skills.py` | `classification_sample.json`, `sample_of_100_skills.csv`, `skill_categories.csv` |
| Section 3.3.3 (sample sizes) | `RQ3/scripts/compute_stats_outcomes.py` | `outcomes.json` |
| Section 3.3.4 (sessions with token counts) | `RQ4/scripts/compute_stats_tokens.py` | `tokens.json` |
| **RQ1** Finding 1, Table 2 | `compute_stats_prevalence.py` | `prevalence.json` |
| Finding 2, Figure 2 | `compute_stats_skill_count.py`, `create_figure_skill_count_breadth.py` | `skill_count.json` |
| Finding 3, Figure 3 | `compute_stats_timing.py`, `create_figure_skill_call_position.py` | `timing.json`, `call_position_by_tenth.csv` |
| Finding 4, Figure 4 | `compute_stats_request_types.py`, `create_figure_request_type_skill_use.py` | `request_types.json` |
| **RQ2** Finding 5, Appendix 8.1 | `compute_stats_skills.py` | `skills.json` |
| Finding 6, Figures 5 and 6, Appendix 8.2 | `compute_stats_categories.py`, `compute_stats_automation.py`, `create_figure_category_distribution.py`, `create_figure_call_concentration.py` | `categories.json`, `automation.json` |
| Figure 7, Appendix 8.2 | `compute_stats_automation.py`, `create_figure_category_mix.py` | `automation.json` |
| Finding 7, Figure 8 | `compute_stats_request_type_categories.py`, `create_figure_request_type_categories.py` | `request_type_categories.json` |
| Finding 8, Figure 9 | `compute_stats_category_timing.py`, `create_figure_category_timing.py` | `category_timing.json` |
| **RQ3** Findings 9 and 10, Appendix 8.3 | `compute_stats_outcomes.py` | `outcomes.json` |
| Finding 11 | `compute_stats_adoption.py` | `adoption.json`, `adoption_monthly_profile.csv` |
| Finding 12, Appendices 8.4 and 8.5 | `compute_stats_loaded_skills.py` | `loaded_skills.json` |
| Figure 10 (RQ3 and RQ4) | `RQ3/scripts/create_figure_cost_vs_merge.py` | `cost_vs_merge.csv` |
| **RQ4** Finding 13, Table 3, Appendix 8.6 | `compute_stats_tokens.py` | `tokens.json`, `table_3.csv` |
| Finding 13, Appendix 8.9 | `compute_stats_merge_rate.py` | `merge_rate.json` |
| Finding 14, Appendix 8.7 | `compute_stats_tool_calls.py` | `tool_calls.json` |
| Finding 15, Appendix 8.8 | `compute_stats_category_costs.py` | `category_costs.json` |
| Finding 16 | `compute_stats_adoption.py` | `adoption.json` |
| Section 6 (repositories that never called a skill, models) | `RQ1/scripts/compute_stats_never_called.py`, `compute_stats_prevalence.py` | `never_called.json`, `prevalence.json` |
| Table 4, Appendix 8.10 | the scripts above | entries "50+ sessions" in the JSON files |

Not produced by code: Figure 1 (drawn by hand), and the result of the manual inspection in Section 3.3.2.

## The dataset

`data/dataset/` covers all 635,886 AgentLogs sessions. The **study dataset** is the part with `in_study` true (repositories) and `window` equal to `available` (sessions).

| File | One row per | Main columns |
| --- | --- | --- |
| `repositories.parquet` | repository | `code_lines`; for repositories that called a skill: `skill_source` (`repository`: stores its own skills; `platform`: only built-in or plugin skills), `available_from`, `available_until`, `date_source`; `in_study` |
| `sessions.parquet` | session | `observable` (log found and not empty), `skill_session`, `log_entries`, `output_tokens`, `input_tokens`, `model`, `request_types` (labels, dominant first), `request_kind` (`prompt`: labelled by the model), `trigger_group`, `window` and `task_window` (session, or the task's first session, `before`, while `available`, or after skills were `removed`) |
| `tasks.parquet` | task | `merge_status`, `lines_changed`, `files_changed` of the task's pull request |
| `skill_calls.parquet` | skill call | `skill_name`, `skill_id` (distinct skill; empty without a name and description), `entry_index`, `relative_position` (0 to 1), `reply` of the runtime, `stored` (where the skill was read from), `skill_file_tokens`, `log_records` |
| `skills.csv` | distinct skill | `skill_id`, `name`, `description`, `source` |
| `tool_calls.parquet` | tool call in the study dataset | `call_index` (order in the session), `entry_index`, `tool_name` |
| `skill_texts.parquet` | skill text shown in a session | `text_id`, `has_header`, `matched_github`, `matched_gitskills` |
| `skill_introductions.csv` | repository and skill folder | `introduced_at`, `introduction_commit`, `removed_at`, `folder_supported_from` |
| `gitskills_files.parquet` | `SKILL.md` file in GitSkills | `path`, `name`, `first_commit_at`, `description_words` |

`trigger_group` says who started a session: 1 a person, 2 a person through an AI assistant, 3 a workflow-written issue, 4 a machine account, 5 unclear. Groups 3 and 4 count as automated. Prompts, messages, user names and skill file texts are not included. `session_id` links every row to AgentLogs.

## Rebuild the dataset from the raw data (optional)

This needs about 70 GB of disk space, and a `GITHUB_TOKEN` environment variable for the two steps that query GitHub.

| Step | Script in `data/scripts/` | |
| --- | --- | --- |
| 1 | `collect_raw_datasets.py` | downloads AgentLogs v1.0 and GitSkills; its header says where the request-type labels go |
| 2 | `collect_log_tables.py` | scans the 75.6 million log entries |
| 3 | `build_sessions.py` | sessions, tasks and skill calls |
| 4 | `build_skill_versions.py` | the skill text each call received |
| 5 | `collect_skill_files_github.py`, `collect_skill_files_gitskills.py` | the matching skill files (GitHub first, GitSkills as fallback) |
| 6 | `build_skill_metadata.py` | names, descriptions and distinct skills |
| 7 | `collect_skill_introductions.py` | the commits that added skills (about 15,000 requests, three hours) |
| 8 | `build_availability.py` | when skills were available in each repository |
| 9 | `build_dataset.py` | writes `data/dataset/` |

GitHub changes over time: repositories that were deleted, renamed or rewritten since November 2026 give other answers in steps 5 and 7. The dataset in this repository holds the answers the paper used.

## Sources and licences

- **AgentLogs v1.0** by RISEN Lab, CC BY 4.0 ([dataset](https://huggingface.co/datasets/risenlab/agentlogs), arXiv:2608.29204)
- **GitSkills** by Destefanis et al., CC BY 4.0 ([dataset](https://huggingface.co/datasets/mvaccargiu/gitskills), arXiv:2608.10906)
- **Request-type labels** from the replication package of "Fix This, Please" (arXiv:2612.28460)
- **Classification prompt** adapted from Ling et al. (reference 29 in the paper)

`data/dataset/DATA_LICENSE` lists the terms and the changes made to the data.
