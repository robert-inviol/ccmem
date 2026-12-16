"""A projects root in a temp directory with memory notes, transcripts, a shadow log and
a notes index, shared by the session index and CLI tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ccmem.build import build_index, no_summaries
from ccmem.notes import load_corpus, memory_folders

GH = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
S1 = "11111111-aaaa-bbbb-cccc-000000000001"
S2 = "22222222-aaaa-bbbb-cccc-000000000002"
UNPERSISTED = "33333333-aaaa-bbbb-cccc-000000000003"
AGENT = "agent-a111"

NOTES = {
    "-home-x/memory": {
        "project_a.md": "---\nname: project-a\ndescription: INV-4001 events gateway deploy "
                        "order\nmetadata:\n  type: project\n---\nDeploy the gateway before "
                        "the analyser. acme-hive PR #811. Shared INV-4009. See [[project_b]].\n",
        "project_b.md": "---\nname: project-b\ndescription: INV-4002 camera calibration\n"
                        "metadata:\n  type: project\n---\nFocal length from the horizon. "
                        "Shared INV-4009.\n",
        "project_c.md": "---\nname: project-c\ndescription: INV-4003 heat pump\nmetadata:\n"
                        "  type: project\n---\nInteger degrees only. Shared INV-4009.\n",
        "project_d.md": "---\nname: project-d\ndescription: bus tracker\nmetadata:\n"
                        "  type: project\n---\nRoute 70 at the corner. Shared INV-4009.\n",
    },
    "-home-y/memory": {
        "feedback_z.md": "---\nname: feedback-z\ndescription: quote NZ local times\n"
                         "metadata:\n  type: feedback\n---\nNever UTC.\n",
    },
}


@dataclass(frozen=True)
class World:
    projects: Path
    notes_index: Path
    sessions_index: Path
    shadow_log: Path
    experiment_index: Path


def user(text: str, ts: str, session: str = S1, **extra: object) -> dict:
    return {"type": "user", "message": {"role": "user", "content": text}, "timestamp": ts,
            "cwd": "/home/x/src/hive", "gitBranch": "main", "sessionId": session, **extra}


def tool(name: str, tool_input: dict, ts: str, session: str = S1) -> dict:
    return {"type": "assistant", "timestamp": ts, "sessionId": session, "message": {
        "role": "assistant", "content": [
            {"type": "tool_use", "id": f"toolu_{ts}", "name": name, "input": tool_input}]}}


def tool_result(ts: str) -> dict:
    return {"type": "user", "timestamp": ts, "sessionId": S1, "toolUseResult": {},
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "x", "content": "done"}]}}


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))


def make_world(tmp_path: Path) -> World:
    projects = tmp_path / "projects"
    for folder, notes in NOTES.items():
        (projects / folder).mkdir(parents=True)
        for filename, text in notes.items():
            (projects / folder / filename).write_text(text)
        (projects / folder / "MEMORY.md").write_text("# index\n")
    memory = f"{projects}/-home-x/memory"
    other_root = "/home/vscode/.claude/projects/-home-x/memory"
    write_jsonl(projects / "-home-x" / f"{S1}.jsonl", [
        {"type": "ai-title", "aiTitle": "Ticket work", "sessionId": S1},
        {"type": "custom-title", "customTitle": "gateway deploy order", "sessionId": S1},
        {"type": "api-request", "sessionId": S1, "timestamp": "2026-11-27T23:00:00.000Z"},
        user("<task-notification>\n<status>completed</status>\n<summary>INV-4003 done"
             "</summary>\n</task-notification>", "2026-11-27T23:01:00.000Z"),
        user("[SYSTEM NOTIFICATION] the build finished", "2026-11-27T23:01:30.000Z"),
        user("Base directory for this skill: /skills/x", "2026-11-27T23:01:40.000Z",
             isMeta=True),
        user(f"please check INV-4001 and INV-4009 with token {GH} today",
             "2026-11-27T23:02:00.000Z"),
        tool("Write", {"file_path": f"{memory}/project_a.md", "content": "x"},
             "2026-11-27T23:03:00.000Z"),
        tool_result("2026-11-27T23:03:01.000Z"),
        tool("Edit", {"file_path": f"{memory}/project_b.md", "old_string": "a",
                      "new_string": "b"}, "2026-11-27T23:04:00.000Z"),
        tool("MultiEdit", {"file_path": f"{memory}/project_b.md", "edits": []},
             "2026-11-27T23:05:00.000Z"),
        tool("Read", {"file_path": f"{memory}/project_c.md"}, "2026-11-27T23:06:00.000Z"),
        tool("Bash", {"command": f"grep -n Route {other_root}/project_d.md"},
             "2026-11-27T23:07:00.000Z"),
        tool("Bash", {"command": "cat -home-x/memory/nonexistent.md"},
             "2026-11-27T23:08:00.000Z"),
        tool("Edit", {"file_path": f"{memory}/MEMORY.md", "old_string": "a", "new_string": "b"},
             "2026-11-27T23:09:00.000Z"),
        {"type": "pr-link", "sessionId": S1, "prNumber": 811,
         "prRepository": "acme-co/acme-hive", "timestamp": "2026-11-27T23:10:00.000Z"},
        user("[Request interrupted by user]", "2026-11-27T23:11:00.000Z"),
        user("thanks", "2026-11-28T00:05:00.000Z"),
    ])
    subagents = projects / "-home-x" / S1 / "subagents"
    write_jsonl(subagents / f"{AGENT}.jsonl", [
        user("Review project b for INV-4002", "2026-11-27T23:20:00.000Z", isSidechain=True),
        tool("Read", {"file_path": f"{memory}/project_b.md"}, "2026-11-27T23:21:00.000Z"),
    ])
    (subagents / f"{AGENT}.meta.json").write_text(json.dumps({"description": "Review B"}))
    write_jsonl(subagents / "workflows" / "wf_1" / "journal.jsonl", [{"type": "journal"}])
    write_jsonl(projects / "-home-y" / f"{S2}.jsonl", [
        user("what about INV-4002?", "2026-11-01T01:00:00.000Z", session=S2),
        tool("Bash", {"command": "cd ~/.claude/projects/-home-y/memory && cat feedback_z.md"},
             "2026-11-01T01:01:00.000Z", session=S2),
    ])
    shadow_log = tmp_path / "state" / "shadow.jsonl"
    shadow_log.parent.mkdir()
    hit = {"note_id": "-home-x/memory/project_c.md", "folder": "-home-x/memory",
           "score": 1.5, "entity_hits": [], "new_this_session": True}
    shadow_log.write_text("".join(json.dumps(e) + "\n" for e in [
        {"id": "e1", "ts": "2026-11-28T12:30:00+13:00", "session_id": S1, "cwd": "/home/x",
         "event": "UserPromptSubmit", "cue": "c", "hits": [hit], "latency_ms": 5},
        {"id": "e2", "ts": "2026-11-28T12:40:00+13:00", "session_id": S1, "cwd": "/home/x",
         "event": "PostToolUse", "tool_name": "Bash", "cue": "c",
         "hits": [{**hit, "new_this_session": False}], "latency_ms": 5},
        {"id": "e3", "ts": "2026-11-28T12:50:00+13:00", "session_id": UNPERSISTED,
         "cwd": "/tmp", "event": "UserPromptSubmit", "cue": "c", "hits": [hit],
         "latency_ms": 5},
    ]))
    notes_index = tmp_path / "data" / "shadow-index.sqlite"
    notes, failures = load_corpus(root=projects, folders=memory_folders(projects))
    assert not failures
    build_index(notes, notes_index, [], summariser=no_summaries)
    return World(projects=projects, notes_index=notes_index,
                 sessions_index=tmp_path / "data" / "sessions.sqlite", shadow_log=shadow_log,
                 experiment_index=tmp_path / "data" / "missing-index.sqlite")
