"""Shadow-mode hook tests. Every hook run is a subprocess with HOME set to a temp
directory, so state, logs, backups and transcripts live under tmp_path only."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ccmem.build import build_index, no_summaries
from ccmem.notes import load_corpus, memory_folders

GH = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
SESSION = "aaaaaaaa-1111-2222-3333-444444444444"

NOTES = {
    "-home-x/memory": {
        "project_cd.md": """---
name: project-cd
description: INV-2427 events-ingestion CD iteration 2, PR #711 in acme-hive
metadata:
  type: project
---
Content hashes in `pipelines/scripts/deploy_plan.py` replace commit diffs.
""",
        "feedback_times.md": """---
name: feedback-times
description: quote times in New Zealand local time, never UTC
metadata:
  type: feedback
---
Write NZDT or NZST times such as 2:08 pm in replies and Teams posts. See INV-4004.
""",
    },
    "-home-x-src-heat/memory": {
        "project_heat_pump.md": """---
name: project-heat-pump
description: heat pump control app over ECHONET Lite
metadata:
  type: project
---
The heat pump at 192.168.111.49 takes integer degrees only. See INV-3001.
""",
    },
}


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    projects = home / ".claude" / "projects"
    for folder, notes in NOTES.items():
        (projects / folder).mkdir(parents=True)
        for filename, text in notes.items():
            (projects / folder / filename).write_text(text)
        (projects / folder / "MEMORY.md").write_text("# index\n")
    (projects / "-index-only" / "memory").mkdir(parents=True)
    (projects / "-index-only" / "memory" / "MEMORY.md").write_text("# index\n")
    return home


@pytest.fixture
def index(home: Path, tmp_path: Path) -> Path:
    projects = home / ".claude" / "projects"
    notes, failures = load_corpus(projects, memory_folders(projects))
    assert not failures
    out = tmp_path / "shadow-index.sqlite"
    build_index(notes, out, [], summariser=no_summaries)
    return out


def run_hook(home: Path, index: Path, payload: dict | str, *args: str,
             inject: str | None = None) -> subprocess.CompletedProcess:
    """Run the hook in shadow mode (CCM_INJECT=0) unless inject is given; inject=""
    leaves CCM_INJECT unset, as an installed hook runs."""
    env = {
        **{k: v for k, v in os.environ.items() if k != "CCM_INJECT"},
        "HOME": str(home),
        "CCM_SHADOW_INDEX": str(index),
        "CCM_HMAC_KEY_FILE": str(home / "key" / "hmac.key"),
        "CCM_SESSION_END_QUIET_SECONDS": "0",
        "CCM_DATA_DIR": str(home / "data"),
    }
    env["CCM_INJECT"] = "0" if inject is None else inject
    if inject == "":
        del env["CCM_INJECT"]
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run([sys.executable, "-m", "ccmem.hook", *args], input=text, env=env,
                          capture_output=True, text=True, timeout=60)


def hook_ok(home: Path, index: Path, payload: dict) -> None:
    result = run_hook(home, index, payload)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def base(event: str, **fields) -> dict:
    return {"session_id": SESSION, "transcript_path": "", "cwd": "/home/x/src/hive",
            "permission_mode": "default", "hook_event_name": event, **fields}


def state_dir(home: Path) -> Path:
    return home / ".local" / "state" / "ccmem"


def redaction_records(home: Path, timeout_seconds: float = 20.0) -> list[dict]:
    """Records written by the detached SessionEnd worker, waiting for it to finish."""
    path = state_dir(home) / "redaction.jsonl"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline and not path.exists():
        time.sleep(0.1)
    return [json.loads(line) for line in path.read_text().splitlines()]


def shadow_lines(home: Path) -> list[dict]:
    path = state_dir(home) / "shadow.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def activity_lines(home: Path) -> list[dict]:
    path = state_dir(home) / "activity.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def session_state(home: Path) -> dict:
    return json.loads((state_dir(home) / "sessions" / f"{SESSION}.json").read_text())


def note_path(home: Path, folder: str, filename: str) -> str:
    return str(home / ".claude" / "projects" / folder / filename)


# ----------------------------------------------------------------------------- index


def test_memory_folders_lists_every_folder_with_notes(home: Path):
    folders = memory_folders(home / ".claude" / "projects")
    assert sorted(folders) == ["-home-x-src-heat/memory", "-home-x/memory"]


def test_lexical_only_build_has_no_vectors_or_summaries(index: Path):
    import sqlite3

    db = sqlite3.connect(index)
    folders = dict(db.execute("SELECT folder, count(*) FROM note GROUP BY folder"))
    assert folders == {"-home-x/memory": 2, "-home-x-src-heat/memory": 1}
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master")}
    assert not [t for t in tables if t.startswith("vec_")]
    assert db.execute("SELECT count(*) FROM note WHERE summary IS NOT NULL").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM fts_r1").fetchone() == (3,)


# ----------------------------------------------------------------------------- events


def test_session_start_creates_state(home: Path, index: Path):
    hook_ok(home, index, base("SessionStart", source="startup", model="m"))
    state = session_state(home)
    assert state["cwd"] == "/home/x/src/hive"
    assert state["logged"] == [] and state["read"] == []
    assert shadow_lines(home) == []


def test_prompt_logs_hits_with_entities_and_redacts_cue(home: Path, index: Path):
    hook_ok(home, index, base("UserPromptSubmit", prompt=f"where is INV-2427 at? token {GH}"))
    [entry] = shadow_lines(home)
    assert entry["event"] == "UserPromptSubmit"
    assert entry["session_id"] == SESSION
    assert entry["ts"][-6:] in ("+13:00", "+12:00")
    assert GH not in entry["cue"] and "[REDACTED:" in entry["cue"]
    top = entry["hits"][0]
    assert top["note_id"] == "-home-x/memory/project_cd.md"
    assert top["folder"] == "-home-x/memory"
    assert top["entity_hits"] == ["ticket:INV-2427"]
    assert top["new_this_session"] is True
    assert top["strong_tier"] is True and top["passes_gate"] is True
    assert entry["query_terms"] > 0 and "bm25_per_term" in top
    assert len(entry["hits"]) <= 3
    assert entry["latency_ms"] > 0
    assert GH not in (state_dir(home) / "sessions" / f"{SESSION}.json").read_text()


def test_session_start_and_end_are_logged(home: Path, index: Path):
    hook_ok(home, index, base("SessionStart", source="startup", model="m"))
    hook_ok(home, index, base("SessionEnd", reason="prompt_input_exit"))
    start, end = activity_lines(home)
    assert start["activity"] == "session_start" and start["session_id"] == SESSION
    assert start["source"] == "startup" and start["index_refresh"] is False
    assert start["extraction"] is False and start["inject"] is False
    assert end["activity"] == "session_end" and end["reason"] == "prompt_input_exit"


def test_repeat_prompt_marks_notes_not_new(home: Path, index: Path):
    payload = base("UserPromptSubmit", prompt="where is INV-2427 at?")
    hook_ok(home, index, payload)
    hook_ok(home, index, payload)
    first, second = shadow_lines(home)
    assert first["hits"][0]["new_this_session"] is True
    assert [h["new_this_session"] for h in second["hits"]] == [False] * len(second["hits"])
    assert session_state(home)["events"] == {"UserPromptSubmit": 2}


def test_post_tool_use_keeps_last_five_tool_events(home: Path, index: Path):
    hook_ok(home, index, base("UserPromptSubmit", prompt="ok"))
    for n in range(7):
        hook_ok(home, index, base(
            "PostToolUse", tool_name="Bash", tool_use_id=f"t{n}",
            tool_input={"command": f"echo {n}\nsecond line"}, tool_response={"stdout": ""}))
    hook_ok(home, index, base(
        "PostToolUse", tool_name="Edit", tool_use_id="e",
        tool_input={"file_path": "/home/x/src/hive/pipelines/scripts/deploy_plan.py"},
        tool_response={}))
    state = session_state(home)
    assert state["contexts"]["main"] == [
        "Bash: echo 3", "Bash: echo 4", "Bash: echo 5", "Bash: echo 6",
        "Edit: /home/x/src/hive/pipelines/scripts/deploy_plan.py",
    ]
    entry = shadow_lines(home)[-1]
    assert entry["event"] == "PostToolUse" and entry["tool_name"] == "Edit"
    assert entry["cue"].startswith("ok\nBash: echo 3")
    assert entry["hits"][0]["note_id"] == "-home-x/memory/project_cd.md"
    assert any(e.startswith("path:") or e.startswith("file:") for e in entry["hits"][0]["entity_hits"])


def test_tool_event_is_redacted(home: Path, index: Path):
    hook_ok(home, index, base("PostToolUse", tool_name="Bash", tool_use_id="t",
                              tool_input={"command": f"export GH_TOKEN={GH}"}, tool_response={}))
    assert GH not in json.dumps(session_state(home))
    assert all(GH not in entry["cue"] for entry in shadow_lines(home))


def test_read_memory_note_counts_as_in_context(home: Path, index: Path):
    path = note_path(home, "-home-x-src-heat/memory", "project_heat_pump.md")
    hook_ok(home, index, base("PostToolUse", tool_name="Read", tool_use_id="r",
                              tool_input={"file_path": path}, tool_response={}))
    assert session_state(home)["read"] == ["-home-x-src-heat/memory/project_heat_pump.md"]
    hook_ok(home, index, base("UserPromptSubmit", prompt="the heat pump at INV-3001"))
    hits = shadow_lines(home)[-1]["hits"]
    heat = next(h for h in hits if h["note_id"].endswith("project_heat_pump.md"))
    assert heat["new_this_session"] is False


def test_memory_index_read_is_not_a_note(home: Path, index: Path):
    path = note_path(home, "-home-x/memory", "MEMORY.md")
    hook_ok(home, index, base("PostToolUse", tool_name="Read", tool_use_id="r",
                              tool_input={"file_path": path}, tool_response={}))
    assert session_state(home)["read"] == []


def test_acknowledgement_prompt_logged_when_tool_events_hit(home: Path, index: Path):
    hook_ok(home, index, base("PostToolUse", tool_name="Bash", tool_use_id="t",
                              tool_input={"command": "gh pr view 711 --repo acme-co/acme-hive"},
                              tool_response={}))
    hook_ok(home, index, base("UserPromptSubmit", prompt="continue"))
    entry = shadow_lines(home)[-1]
    assert entry["event"] == "UserPromptSubmit"
    assert entry["cue"].startswith("continue\n")
    assert entry["hits"]


def test_no_hits_counts_event_and_logs_only_that_meaning_search_was_down(home: Path,
                                                                         index: Path):
    hook_ok(home, index, base("UserPromptSubmit", prompt="zzzq"))
    (record,) = shadow_lines(home)
    assert record["hits"] == [] and record["meaning"]["status"] == "down"
    assert session_state(home)["events"] == {"UserPromptSubmit": 1}


def test_a_subagents_tool_call_is_counted_and_not_searched(home: Path, index: Path):
    hook_ok(home, index, base("PostToolUse", tool_name="Bash", tool_use_id="m",
                              tool_input={"command": "echo main"}, tool_response={}))
    hook_ok(home, index, base("PostToolUse", agent_id="agent-1", agent_type="Explore",
                              tool_name="Grep", tool_use_id="s",
                              tool_input={"pattern": "INV-3001", "path": "/src"},
                              tool_response={}))
    state = session_state(home)
    assert state["contexts"] == {"main": ["Bash: echo main"]}
    assert state["events"]["PostToolUse (subagent, not searched)"] == 1
    assert not any(entry.get("agent_id") for entry in shadow_lines(home))


def test_compact_resets_notes_in_context(home: Path, index: Path):
    payload = base("UserPromptSubmit", prompt="where is INV-2427 at?")
    hook_ok(home, index, payload)
    hook_ok(home, index, base("SessionStart", source="compact"))
    hook_ok(home, index, payload)
    assert shadow_lines(home)[-1]["hits"][0]["new_this_session"] is True


def test_bad_input_fails_without_stdout(home: Path, index: Path):
    bad_id = run_hook(home, index, base("UserPromptSubmit", prompt="x") | {"session_id": "../x"})
    assert bad_id.returncode != 0 and bad_id.stdout == ""
    no_prompt = run_hook(home, index, base("UserPromptSubmit"))
    assert no_prompt.returncode != 0 and no_prompt.stdout == ""
    missing_index = run_hook(home, home / "missing.sqlite", base("UserPromptSubmit", prompt="x"))
    assert missing_index.returncode != 0 and missing_index.stdout == ""


# ------------------------------------------------------------------- harness prompts


@pytest.mark.parametrize("prompt", [
    "<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n"
    "<summary>INV-3001 build done</summary>\n</task-notification>",
    "[SYSTEM NOTIFICATION - NOT USER INPUT]\nThis is an automated event.\n\n"
    "<task-notification><task-id>b2</task-id></task-notification>",
    '<cross-session-message from="other">INV-3001 status?</cross-session-message>',
    '<agent-message from="agent-1">INV-3001 is done</agent-message>',
    "<system-reminder>INV-3001 heat pump</system-reminder>",
    "<bash-input>cat INV-3001.txt</bash-input>",
    "<bash-stdout>INV-3001</bash-stdout><bash-stderr></bash-stderr>",
    "<command-name>/clear</command-name>\n<command-message>clear</command-message>\n"
    "<command-args></command-args>",
    "Another Claude session sent a message: INV-3001 is blocked",
])
def test_harness_prompt_logs_nothing_and_keeps_prompt(home: Path, index: Path, prompt: str):
    hook_ok(home, index, base("UserPromptSubmit", prompt="where is INV-2427 at?"))
    hook_ok(home, index, base("UserPromptSubmit", prompt=prompt))
    assert len(shadow_lines(home)) == 1
    state = session_state(home)
    assert state["prompt"] == "where is INV-2427 at?"
    assert state["events"] == {"UserPromptSubmit": 1, "UserPromptSubmit (harness)": 1}


def test_harness_blocks_are_stripped_from_a_typed_prompt(home: Path, index: Path):
    prompt = "<system-reminder>INV-2427 is old news</system-reminder>\nthe heat pump INV-3001?"
    hook_ok(home, index, base("UserPromptSubmit", prompt=prompt))
    [entry] = shadow_lines(home)
    assert entry["cue"] == "the heat pump INV-3001?"
    assert entry["hits"][0]["note_id"].endswith("project_heat_pump.md")
    assert session_state(home)["prompt"] == "the heat pump INV-3001?"


def test_short_typed_prompt_is_still_a_cue(home: Path, index: Path):
    hook_ok(home, index, base("PostToolUse", tool_name="Bash", tool_use_id="t",
                              tool_input={"command": "gh pr view 711 --repo acme-co/acme-hive"},
                              tool_response={}))
    hook_ok(home, index, base("UserPromptSubmit", prompt="y"))
    assert shadow_lines(home)[-1]["cue"].startswith("y\n")


# ---------------------------------------------------------------- memory reads by tools


def memory_dir(home: Path, folder: str) -> Path:
    return home / ".claude" / "projects" / folder


def post_tool(home: Path, index: Path, tool_name: str, tool_input: dict) -> None:
    hook_ok(home, index, base("PostToolUse", tool_name=tool_name, tool_use_id="t",
                              tool_input=tool_input, tool_response={}))


@pytest.mark.parametrize("command", [
    "cat {dir}/project_cd.md",
    "head -40 {dir}/project_cd.md | tail -5",
    "sed -n 1,20p {dir}/project_cd.md",
    "grep -n deploy {dir}/project_cd.md",
    "cd {dir} && cat project_cd.md",
    "cd {dir}/ && head project_cd.md",
])
def test_bash_naming_a_note_marks_it_read(home: Path, index: Path, command: str):
    post_tool(home, index, "Bash",
              {"command": command.format(dir=memory_dir(home, "-home-x/memory"))})
    assert session_state(home)["read"] == ["-home-x/memory/project_cd.md"]


def test_bash_with_tilde_path_marks_note_read(home: Path, index: Path):
    post_tool(home, index, "Bash",
              {"command": "cat ~/.claude/projects/-home-x/memory/feedback_times.md"})
    assert session_state(home)["read"] == ["-home-x/memory/feedback_times.md"]


@pytest.mark.parametrize("command", [
    "ls {dir}",
    "grep -rliE '2427|deploy order' {dir}",
    "cd {dir} && grep -rl INV-2427 . ; ls | wc -l",
    "cd {dir} && cat project_*.md",
    "cat {dir}/MEMORY.md",
    "cat {dir}/project_missing.md",
    "cat /home/x/src/hive/project_cd.md",
])
def test_bash_listing_or_grepping_a_folder_marks_nothing(home: Path, index: Path, command: str):
    post_tool(home, index, "Bash",
              {"command": command.format(dir=memory_dir(home, "-home-x/memory"))})
    assert session_state(home)["read"] == []


def test_grep_and_glob_on_a_note_mark_it_read(home: Path, index: Path):
    folder = memory_dir(home, "-home-x/memory")
    post_tool(home, index, "Grep", {"pattern": "INV", "path": str(folder)})
    post_tool(home, index, "Glob", {"pattern": "*.md", "path": str(folder)})
    assert session_state(home)["read"] == []
    post_tool(home, index, "Grep", {"pattern": "deploy", "path": str(folder / "project_cd.md")})
    post_tool(home, index, "Glob", {"pattern": str(folder / "feedback_times.md")})
    assert session_state(home)["read"] == ["-home-x/memory/project_cd.md",
                                           "-home-x/memory/feedback_times.md"]


# ------------------------------------------------------------------------- injection


def injected(home: Path, index: Path, payload: dict, inject: str = "1") -> dict | None:
    """Hook output for payload; inject="" runs with CCM_INJECT unset."""
    result = run_hook(home, index, payload, inject=inject)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout) if result.stdout else None


def test_injection_prints_hook_json_once_per_note(home: Path, index: Path):
    payload = base("UserPromptSubmit", prompt="where is INV-2427 at?")
    output = injected(home, index, payload)
    assert output is not None and list(output) == ["hookSpecificOutput"]
    specific = output["hookSpecificOutput"]
    assert set(specific) == {"hookEventName", "additionalContext"}
    assert specific["hookEventName"] == "UserPromptSubmit"
    header, body, footer = specific["additionalContext"].split("\n")
    assert header.startswith("[memory recall: project_cd.md, written 20")
    assert header.endswith(" (today)]")
    assert body == "(no card yet) INV-2427 events-ingestion CD iteration 2, PR"
    assert footer == f"[full note: {note_path(home, '-home-x/memory', 'project_cd.md')}]"
    assert session_state(home)["injected"] == ["-home-x/memory/project_cd.md"]
    record = shadow_lines(home)[-1]
    assert record["injected"] == ["-home-x/memory/project_cd.md"]
    pasted = record["hits"][0]
    assert pasted["card"] == "none"
    assert pasted["pasted_chars"] == len(specific["additionalContext"])

    assert injected(home, index, payload) is None
    assert shadow_lines(home)[-1]["injected"] == []
    tool = base("PostToolUse", tool_name="Bash", tool_use_id="t",
                tool_input={"command": "gh issue view INV-2427"}, tool_response={})
    assert injected(home, index, tool) is None


def test_injection_pastes_every_note_over_the_bar_and_uses_tool_event_name(home: Path,
                                                                           index: Path):
    tool = base("PostToolUse", tool_name="Bash", tool_use_id="t",
                tool_input={"command": "gh issue view INV-2427 INV-3001 INV-4004"},
                tool_response={})
    output = injected(home, index, tool)
    assert output is not None
    specific = output["hookSpecificOutput"]
    assert specific["hookEventName"] == "PostToolUse"
    assert specific["additionalContext"].count("[memory recall: ") == 3
    assert len(session_state(home)["injected"]) == 3
    record = shadow_lines(home)[-1]
    assert all(0.0 <= hit["probability"] <= 1.0 and "inputs" in hit for hit in record["hits"])
    assert record["pasted_chars"] == len(specific["additionalContext"])
    assert injected(home, index, tool) is None


def test_injection_skips_notes_already_read(home: Path, index: Path):
    post = base("PostToolUse", tool_name="Read", tool_use_id="r",
                tool_input={"file_path": note_path(home, "-home-x/memory", "project_cd.md")},
                tool_response={})
    assert injected(home, index, post) is None
    assert injected(home, index, base("UserPromptSubmit", prompt="where is INV-2427 at?")) is None


def test_injection_is_on_unless_disabled(home: Path, index: Path):
    payload = base("UserPromptSubmit", prompt="where is INV-2427 at?")
    assert injected(home, index, payload, inject="0") is None
    assert "injected" not in shadow_lines(home)[0]
    assert session_state(home)["injected"] == []
    assert injected(home, index, payload, inject="") is not None
    assert len(shadow_lines(home)) == 2


# ------------------------------------------------------------------------ session end


def _transcript_line(uuid: str, content: str) -> str:
    return json.dumps({"type": "user", "uuid": uuid, "sessionId": SESSION,
                       "message": {"role": "user", "content": content}})


def test_session_end_redacts_own_transcripts_despite_running_check(home: Path, index: Path):
    project = home / ".claude" / "projects" / "-home-x"
    transcript = project / f"{SESSION}.jsonl"
    transcript.write_text(_transcript_line("u1", f"use {GH}") + "\n"
                          + _transcript_line("u2", "plain") + "\n")
    subagent = project / SESSION / "subagents" / "agent-1.jsonl"
    subagent.parent.mkdir(parents=True)
    subagent.write_text(_transcript_line("s1", f"token {GH}") + "\n")
    other = project / "bbbbbbbb-1111-2222-3333-444444444444.jsonl"
    other.write_text(_transcript_line("o1", f"use {GH}") + "\n")
    sessions = home / ".claude" / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "1.json").write_text(json.dumps({"pid": os.getpid(), "sessionId": SESSION}))

    hook_ok(home, index, base("SessionEnd", reason="prompt_input_exit",
                              transcript_path=str(transcript)))

    [record] = redaction_records(home)
    assert GH not in transcript.read_text() and "[REDACTED:" in transcript.read_text()
    assert len(transcript.read_text().splitlines()) == 2
    assert GH not in subagent.read_text()
    assert GH in other.read_text()
    assert record["status"] == "done"
    assert {f["status"] for f in record["files"]} == {"redacted"}
    backups = Path(record["backup_dir"])
    assert backups.is_relative_to(home / ".local" / "share" / "ccmem" / "redaction-backups")
    assert GH in (backups / "projects" / "-home-x" / f"{SESSION}.jsonl").read_text()


def test_session_end_skips_a_session_resumed_by_another_process(home: Path, index: Path):
    project = home / ".claude" / "projects" / "-home-x"
    transcript = project / f"{SESSION}.jsonl"
    transcript.write_text(_transcript_line("u1", f"use {GH}") + "\n")
    sessions = home / ".claude" / "sessions"
    sessions.mkdir(parents=True)
    resumed = subprocess.Popen(["sleep", "60"])
    try:
        (sessions / f"{resumed.pid}.json").write_text(
            json.dumps({"pid": resumed.pid, "sessionId": SESSION}))

        hook_ok(home, index, base("SessionEnd", reason="prompt_input_exit",
                                  transcript_path=str(transcript)))

        [record] = redaction_records(home)
    finally:
        resumed.kill()
        resumed.wait()
    assert record["status"] == "skipped"
    assert {f["status"] for f in record["files"]} == {"skipped: resumed in another process"}
    assert GH in transcript.read_text()


def test_session_end_without_transcript_logs_it(home: Path, index: Path):
    hook_ok(home, index, base("SessionEnd", reason="other"))
    [record] = redaction_records(home)
    assert record["status"] == "no transcript"


def test_session_end_hook_returns_before_the_worker_finishes(home: Path, index: Path):
    project = home / ".claude" / "projects" / "-home-x"
    transcript = project / f"{SESSION}.jsonl"
    transcript.write_text(_transcript_line("u1", f"use {GH}") + "\n")
    env_quiet = {"CCM_SESSION_END_QUIET_SECONDS": "3"}
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "ccmem.hook"],
        input=json.dumps(base("SessionEnd", reason="other", transcript_path=str(transcript))),
        env={**os.environ, "HOME": str(home), "CCM_SHADOW_INDEX": str(index),
             "CCM_HMAC_KEY_FILE": str(home / "key" / "hmac.key"),
             "CCM_DATA_DIR": str(home / "data"), **env_quiet},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0 and result.stdout == ""
    assert time.monotonic() - started < 2
    assert GH in transcript.read_text()
    [record] = redaction_records(home)
    assert record["status"] == "done"
    assert GH not in transcript.read_text()


# ------------------------------------------------------------------------------ shadow


def run_shadow(home: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "HOME": str(home)}
    return subprocess.run([sys.executable, "-m", "ccmem.shadow", *args], env=env,
                          capture_output=True, text=True, timeout=60)


def test_shadow_stats_review_and_rate(home: Path, index: Path):
    hook_ok(home, index, base("UserPromptSubmit", prompt="where is INV-2427 at?"))
    hook_ok(home, index, base("UserPromptSubmit", prompt="where is INV-2427 at?"))
    entry_id = shadow_lines(home)[0]["id"]

    stats = run_shadow(home, "stats")
    assert stats.returncode == 0, stats.stderr
    assert "UserPromptSubmit" in stats.stdout and "-home-x/memory/project_cd.md" in stats.stdout

    review = run_shadow(home, "review", "-n", "5")
    assert f"[{entry_id}]" in review.stdout
    assert review.stdout.count("[") - review.stdout.count("[REDACTED") == 1

    rated = run_shadow(home, "rate", f"{entry_id}.1", "useful")
    assert rated.returncode == 0, rated.stderr
    [rating] = [json.loads(line) for line in
                (state_dir(home) / "ratings.jsonl").read_text().splitlines()]
    assert rating["note_id"] == "-home-x/memory/project_cd.md"
    assert rating["rating"] == "useful"
    assert "rated useful" in run_shadow(home, "review").stdout

    assert run_shadow(home, "rate", "nope", "noise").returncode != 0


# ------------------------------------------------------------------------------ imports


def test_hook_imports_no_embedding_stack():
    code = ("import sys, ccmem.hook; "
            "heavy = {'torch', 'sentence_transformers', 'numpy', 'sqlite_vec', 'yaml'} "
            "& set(sys.modules); print(sorted(heavy))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=60, check=True)
    assert result.stdout.strip() == "[]"


# ------------------------------------------------------------------------- index refresh


def _index_note_ids(index: Path) -> set[str]:
    import sqlite3

    with sqlite3.connect(f"file:{index}?mode=ro", uri=True) as db:
        return {row[0] for row in db.execute("SELECT id FROM note")}


def _wait_for(predicate, timeout_seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.2)
    return False


def _bump_mtime(path: Path, index: Path) -> None:
    later = index.stat().st_mtime + 5
    os.utime(path, (later, later))


def test_prompt_rebuilds_the_index_after_a_note_is_added_and_removed(home: Path, index: Path):
    folder = home / ".claude" / "projects" / "-home-x" / "memory"
    added = folder / "project_new_rollout.md"
    added.write_text("---\nname: project-new-rollout\ndescription: INV-9191 rollout\n"
                     "metadata:\n  type: project\n---\nINV-9191 is live in dev.\n")
    _bump_mtime(added, index)
    note_id = "-home-x/memory/project_new_rollout.md"

    hook_ok(home, index, base("UserPromptSubmit", prompt="where is INV-9191?"))
    assert _wait_for(lambda: note_id in _index_note_ids(index))
    assert _wait_for(lambda: any(r["activity"] == "index_built" for r in activity_lines(home)))
    started, built = activity_lines(home)[:2]
    assert started["activity"] == "index_refresh_started"
    assert started["reason"] == built["reason"] == "prompt: index stale"
    assert built["target"] == "notes" and built["memory_notes"] == 4

    added.unlink()
    _bump_mtime(folder, index)
    hook_ok(home, index, base("UserPromptSubmit", prompt="anything else?"))
    assert _wait_for(lambda: note_id not in _index_note_ids(index))


def test_fresh_index_is_not_rebuilt(home: Path, index: Path):
    built = index.stat().st_mtime_ns
    hook_ok(home, index, base("UserPromptSubmit", prompt="where is INV-2427?"))
    time.sleep(3)
    assert index.stat().st_mtime_ns == built


def test_session_end_tries_again_a_file_that_changed_while_it_was_redacted(
        home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from ccmem import hook, redact_files

    project = home / ".claude" / "projects" / "-home-x"
    transcript = project / f"{SESSION}.jsonl"
    transcript.write_text(_transcript_line("u1", f"use {GH}") + "\n")
    monkeypatch.setattr(redact_files, "DEFAULT_CLAUDE_HOME", home / ".claude")
    monkeypatch.setattr(redact_files, "DEFAULT_BACKUP_ROOT", tmp_path / "backups")
    monkeypatch.setattr(hook, "REDACTION_LOG", tmp_path / "redaction.jsonl")
    monkeypatch.setattr(hook, "SESSION_END_QUIET_SECONDS", 0)
    real_apply = redact_files.apply_file
    tries: list[str] = []

    def changed_twice(target, backup_dir):
        tries.append(target.relative)
        if len(tries) < 3:
            raise redact_files.FileChangedWhileRedacting("file changed while it was being redacted")
        return real_apply(target, backup_dir)

    monkeypatch.setattr(redact_files, "apply_file", changed_twice)
    assert hook.handle_session_end({"transcript_path": str(transcript)}, SESSION, 1) == 0
    assert len(tries) == 3 and GH not in transcript.read_text()
    def always_changed(target, backup_dir):
        raise redact_files.FileChangedWhileRedacting("file changed while it was being redacted")

    monkeypatch.setattr(redact_files, "apply_file", always_changed)
    assert hook.handle_session_end({"transcript_path": str(transcript)}, SESSION, 1) == 1
    last = json.loads((tmp_path / "redaction.jsonl").read_text().splitlines()[-1])
    assert last["files"][0]["status"] == ("failed: file changed while it was being redacted, "
                                          f"{hook.SCRUB_ATTEMPTS} times")
