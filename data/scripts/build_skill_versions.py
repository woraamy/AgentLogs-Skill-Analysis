"""Read the skill text that the runtime returned for each skill call.

When an agent calls a skill, the runtime puts the skill's text in a <skill-context> block whose base directory shows
where the file was read from. This script parses the blocks and writes to data/interim:

  skill_blocks.parquet    every logged block: session, where the skill came from, whether the YAML header was kept, and
                          the version it shows. A version is one distinct text at one source.
  skill_versions.parquet  one row per version, with the commits of the pull requests of its first and last session
  skill_call_versions.parquet  for every skill call: the runtime's reply (loaded, not_found, ...) and its version, that
                          is, the first block of the same skill after the call, or else the last one before it

Tool-call ids are unique except for the generic id "skill_0", which eight calls in eight sessions share. The paper linked
calls to blocks by id alone, so all eight take the text of one of them. This changes one of the eight: a merge-branch call
in patterniha/pattng takes the text of a skill of lossless-claude/lcm. --link-by-session links each call within its own
session instead; the numbers in the paper use the default.

Run:  python data/scripts/build_skill_versions.py   (after build_sessions.py)
"""
import argparse
import re

import duckdb
import pandas as pd

from shared_paths import INTERIM, table
from shared_skill_text import BLOCK, locate, parse_block, sha256


def reply_status(text) -> str:
    if not isinstance(text, str):
        return "no_result"
    if "loaded successfully" in text:
        return "loaded"
    return "not_found" if re.match(r'^\s*Skill (?:not found|"[^"]*" not found)', text) else "other"


def source_key(b) -> str:
    if b.location == "repository":
        return f"repository:{b.repository.lower()}:{b.file_path}"
    if b.location == "builtin":
        return f"copilot_builtin:{b.context_name}"
    if b.location == "plugin":
        return f"copilot_plugin:{b.plugin_dir}:{b.file_path}"
    return f"unresolved:{b.repository.lower()}:{b.base_dir}"


def link(calls: pd.DataFrame, blocks: pd.DataFrame, key: str) -> pd.Series:
    """Version shown to each call; key is the column that identifies a call."""
    pairs = calls[[key, "session_id", "entry_index", "lookup"]].merge(
        blocks[["session_id", "lookup", "entry_index", "version_id"]].rename(columns={"entry_index": "block_entry"}),
        on=["session_id", "lookup"]).sort_values("block_entry", kind="stable")
    later = pairs[pairs.block_entry > pairs.entry_index].drop_duplicates(key, keep="first")
    earlier = pairs[(pairs.block_entry < pairs.entry_index) & ~pairs[key].isin(later[key])].drop_duplicates(key, keep="last")
    return pd.concat([later, earlier]).set_index(key).version_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--link-by-session", action="store_true", help="identify a call by session and id, not by id alone")
    key = "row" if parser.parse_args().link_by_session else "call_id"
    sessions = duckdb.sql(f"""SELECT s.session_id, s.repository, s.created_at, p.base.sha AS base, p.head.sha AS head
        FROM read_parquet('{INTERIM}/sessions.parquet') s
        LEFT JOIN read_parquet('{table("pull_requests")}', union_by_name=true) p ON p.id = s.pull_request_id
        WHERE s.skill_session""").df()
    texts = pd.read_parquet(INTERIM / "skill_context_texts.parquet")
    texts["block"] = texts.text.map(BLOCK.findall)
    blocks = texts.explode("block").dropna(subset=["block"]).drop(columns="text").merge(sessions, on="session_id")
    blocks = pd.concat([blocks.drop(columns="block"), pd.DataFrame([parse_block(b) for b in blocks.block], index=blocks.index)], axis=1)
    places = [locate(d, r, n) for d, r, n in zip(blocks.base_dir, blocks.repository, blocks.context_name)]
    blocks = pd.concat([blocks, pd.DataFrame(places, index=blocks.index)], axis=1)
    blocks["lookup"] = blocks.context_name.str.strip().str.lower()
    blocks["version_id"] = [sha256(f"{source_key(b)}|{sha256(b.logged_body)}")[:16] for b in blocks.itertuples()]

    blocks = blocks.sort_values(["version_id", "created_at", "session_id"], kind="stable")
    groups = blocks.groupby("version_id")
    versions = groups[["location", "repository", "context_name", "file_path", "plugin_dir", "logged_body", "logged_header"]].first()
    versions["first_session_at"] = groups.created_at.min()
    with_pr = blocks[blocks.base.notna()].groupby("version_id")
    versions["first_base"], versions["first_head"] = with_pr.base.first(), with_pr["head"].first()
    versions["last_base"], versions["last_head"] = with_pr.base.last(), with_pr["head"].last()

    calls = pd.read_parquet(INTERIM / "skill_calls.parquet", columns=["session_id", "repository", "skill_name", "call_id", "entry_index"])
    calls["row"] = range(len(calls))
    calls["reply"] = calls.call_id.map(pd.read_parquet(INTERIM / "skill_tool_results.parquet").set_index("call_id").text).map(reply_status)
    calls["lookup"] = calls.skill_name.str.split(":").str[-1].str.strip()  # plugin-prefixed calls log the bare skill name
    calls["version_id"] = calls[key].map(link(calls, blocks, key))

    blocks["has_header"] = blocks.logged_header.notna()
    blocks[["session_id", "entry_index", "location", "has_header", "version_id"]].to_parquet(INTERIM / "skill_blocks.parquet", index=False)
    versions.reset_index().to_parquet(INTERIM / "skill_versions.parquet", index=False)
    calls.drop(columns="row").to_parquet(INTERIM / "skill_call_versions.parquet", index=False)
    print(f"{len(blocks):,} blocks, {len(versions):,} versions; versions by location: {versions.location.value_counts().to_dict()}")
    print(f"calls by runtime reply: {calls.reply.value_counts().to_dict()}; without a block: {calls.version_id.isna().sum():,}")


if __name__ == "__main__":
    main()
