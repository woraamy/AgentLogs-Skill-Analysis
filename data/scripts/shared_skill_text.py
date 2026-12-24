"""Helpers to read logged <skill-context> blocks and SKILL.md files, and to compare the two."""
import difflib
import hashlib
import re

import yaml

BLOCK = re.compile(r'<skill-context name="[^"]*">[\s\S]*?</skill-context>')
MATCHED = ("identical", "whitespace_only")  # match statuses that count as the same file

BUILTIN = re.compile(r"copilot-developer-action|/builtin/|/builtin-skills/")
PLUGIN = re.compile(r"^/tmp/copilot-plugins/(?P<dir>[^/]+)/(?P<inner>.+)$")
# where runners check out the repository: GitHub-hosted Linux and Windows, self-hosted, and /tmp/workspace
CHECKOUT_ROOT = re.compile(r"^(?:/home/runner/work/[^/]+/[^/]+/|[A-Za-z]:/a/[^/]+/[^/]+/|.*/_work/[^/]+/[^/]+/|/tmp/workspace/[^/]+/[^/]+/)")
FRONTMATTER = re.compile(r"^---\n.*?\n---[ \t]*(?:\n|$)", flags=re.S)
RELATED_FILES = re.compile(r"^Related files \(use view tool to read\):\n((?:[ \t]+- [^\n]*\n?)*)")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def skill_key(skill_name: str, repository: str) -> str:
    """Identifier of a skill name in one repository: the same name can mean different skills in different repositories."""
    return sha256(f"{skill_name}|{repository.lower()}")[:12]


def split_header(text: str) -> tuple[str, str]:
    """Split a Markdown file into its YAML header (possibly empty) and its body."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    match = FRONTMATTER.match(text)
    return (match.group(0), text[match.end():].strip()) if match else ("", text.strip())


def parse_block(block: str) -> dict:
    """Name, base directory, YAML header (most runtime versions remove it) and body of a logged skill block."""
    text = block.replace("\r\n", "\n").replace("\r", "\n")
    name = re.match(r'^<skill-context name="([^"]*)">\n?', text)
    text = re.sub(r"</skill-context>\s*$", "", text[name.end():])
    base = re.match(r"^Base directory for this skill: ([^\n]*)\n?", text)
    text = text[base.end():] if base else text
    header = ""
    for _ in range(2):  # the "Related files" list can come before or after the header
        text = text.lstrip("\n")
        related = RELATED_FILES.match(text)
        if related:
            text = text[related.end():]
            continue
        found, rest = split_header(text)
        if found and not header:
            header, text = found, rest
    return {"context_name": name.group(1), "base_dir": base.group(1).strip() if base else None,
            "logged_header": header or None, "logged_body": text.strip()}


def skill_file(folder: str, name: str) -> str:
    """Skills are SKILL.md files in a folder of their own; command-style skills are single Markdown files."""
    return f"{folder}/{name}.md" if folder.rstrip("/").endswith("commands") and name else f"{folder}/SKILL.md"


def locate(base_dir: str | None, repository: str, name: str) -> dict:
    """Where a logged skill was read from: the repository, a Copilot built-in folder, or an installed plugin."""
    result = {"location": "unresolved", "file_path": None, "plugin_dir": None}
    if not base_dir:
        return result
    path = base_dir.replace("\\", "/").rstrip("/")
    if BUILTIN.search(path):
        return {**result, "location": "builtin"}
    plugin = PLUGIN.match(path)
    if plugin:
        return {"location": "plugin", "plugin_dir": re.sub(r"_[0-9a-f]{12}$", "", plugin.group("dir")),
                "file_path": skill_file(plugin.group("inner"), name)}
    root = CHECKOUT_ROOT.match(path + "/")
    if not root:
        return result
    relative = (path + "/")[root.end():].rstrip("/")
    owner, repo = repository.split("/", 1)  # some agents clone the repository again inside the workspace
    for prefix in (f"{owner}/{repo}/", f"{repo}/"):
        if relative.lower().startswith(prefix.lower()):
            relative = relative[len(prefix):]
            break
    return {**result, "location": "repository", "file_path": skill_file(relative, name)} if relative else result


def compare(file_text: str | None, logged_body: str | None) -> tuple[str, float]:
    """Compare a file's body with the logged body: a status and the share of matching lines."""
    if file_text is None:
        return "not_found", 0.0
    if logged_body is None:
        return "unverified", 0.0
    body = split_header(file_text)[1]
    if body == logged_body:
        return "identical", 1.0
    if re.sub(r"\s+", " ", body) == re.sub(r"\s+", " ", logged_body):
        return "whitespace_only", 1.0
    ratio = difflib.SequenceMatcher(None, body.splitlines(), logged_body.splitlines(), autojunk=False).ratio()
    return "differs", round(ratio, 4)


def header_field(header: str, field: str) -> str | None:
    """Read one top-level field of a header that is not valid YAML."""
    lines = header.strip().strip("-").strip("\n").split("\n")
    for i, line in enumerate(lines):
        match = re.match(rf"^{field}:\s*(.*)$", line)
        if not match:
            continue
        value = match.group(1).strip()
        if value not in ("", ">", "|", ">-", "|-", ">+", "|+"):
            return value.strip("'\"") or None
        block = []
        for continuation in lines[i + 1:]:
            if continuation and not continuation.startswith((" ", "\t")):
                break
            block.append(continuation.strip())
        return ("\n" if value.startswith("|") else " ").join(part for part in block if part).strip() or None
    return None


def name_and_description(header: str | None) -> tuple[str | None, str | None]:
    if not header:
        return None, None
    try:
        data = yaml.safe_load(header.strip().removeprefix("---").removesuffix("---").strip("\n"))
    except yaml.YAMLError:
        data = None
    pair = ((data.get("name"), data.get("description")) if isinstance(data, dict)
            else (header_field(header, "name"), header_field(header, "description")))
    return tuple((str(value).strip() or None) if value is not None else None for value in pair)
