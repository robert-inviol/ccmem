"""One short line per tool call, the form tool events take inside a Q2 cue."""

from __future__ import annotations

import json

TOOL_EVENTS_IN_CUE = 5
TOOL_EVENT_CHARS = 160


def summarise_tool_use(name: str, tool_input: dict) -> str:
    """The tool name and its most telling argument, at most TOOL_EVENT_CHARS long."""
    match name:
        case "Bash":
            detail = str(tool_input.get("command", "")).strip().splitlines()[:1]
            detail = detail[0] if detail else ""
        case "Read" | "Write" | "Edit" | "NotebookEdit":
            detail = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        case "Grep":
            detail = f"{tool_input.get('pattern', '')} {tool_input.get('path', '')}".strip()
        case "Glob":
            detail = str(tool_input.get("pattern", ""))
        case "Agent" | "Task":
            detail = str(tool_input.get("description", ""))
        case "Skill":
            detail = str(tool_input.get("skill", ""))
        case _:
            detail = json.dumps(tool_input, ensure_ascii=False, separators=(",", ":"))
    return f"{name}: {detail}"[:TOOL_EVENT_CHARS]
