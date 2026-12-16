"""Session digests, stored episodes and their index documents."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import ccmem.episodes as episodes
import ccmem.episodes_store as episodes_store
from ccmem.episodes import ITEMS_PER_DOCUMENT, build_digest, episode_notes, needs_extraction

SESSION = "cccccccc-1111-2222-3333-444444444444"
GH = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


def record(kind: str, uuid: str, content, **extra) -> dict:
    return {"type": kind, "uuid": uuid, "sessionId": SESSION, "timestamp": f"2026-11-20T01:0{uuid[-1]}:00Z",
            "cwd": "/home/x/src/hive", "message": {"role": kind, "content": content}, **extra}


def write_transcript(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


@pytest.fixture
def transcript(tmp_path: Path) -> Path:
    return write_transcript(tmp_path / "projects" / "-home-x" / f"{SESSION}.jsonl", [
        {"type": "ai-title", "aiTitle": "Fix the INV-4242 rollout", "sessionId": SESSION},
        {"type": "pr-link", "prRepository": "acme-co/acme-hive", "prNumber": 77},
        record("user", "u1", f"fix INV-4242, token {GH}"),
        record("assistant", "a1", [{"type": "text", "text": "Looking at the rollout."},
                                   {"type": "tool_use", "name": "Bash",
                                    "input": {"command": "git status"}}]),
        record("user", "u2", [{"type": "tool_result", "is_error": True,
                               "content": "fatal: not a git repository"}]),
        record("user", "u3", "<task-notification>agent finished</task-notification>"),
        record("assistant", "s1", [{"type": "text", "text": "subagent text"}], isSidechain=True),
        {"type": "system", "subtype": "compact_boundary", "uuid": "c1"},
        record("user", "u4", "This session is being continued...", isCompactSummary=True),
        record("user", "u5", "no, use the deferred retry wrapper"),
    ])


def test_digest_keeps_prompts_replies_tools_and_errors_per_segment(transcript: Path):
    digest = build_digest(transcript)
    assert digest.titles == ["Fix the INV-4242 rollout"]
    assert digest.pr_links == ["acme-co/acme-hive#77"]
    assert [s.human_prompts for s in digest.segments] == [1, 1]
    first = [line.text for line in digest.segments[0].lines]
    assert first[0].startswith("ALICE 01:01Z: fix INV-4242, token [REDACTED:")
    assert GH not in "\n".join(first)
    assert first[1:] == ["CLAUDE: Looking at the rollout.", "TOOL Bash: git status",
                         "TOOL ERROR: fatal: not a git repository"]
    second = [line.text for line in digest.segments[1].lines]
    assert second == ["ALICE 01:05Z: no, use the deferred retry wrapper"]
    assert digest.segments[0].lines[0].record_uuid == "u1"
    assert digest.segments[1].text_parts()[0].startswith("[r5] ALICE")


def test_long_segment_splits_into_parts(transcript: Path, monkeypatch):
    monkeypatch.setattr(episodes, "DIGEST_PART_CHARS", 60)
    parts = build_digest(transcript).segments[0].text_parts()
    assert len(parts) > 1
    assert all(line.startswith("[r") for part in parts for line in part.splitlines())


def fake_episode(items: list[dict]) -> dict:
    return {"title": "INV-4242 rollout", "goal": "Ship INV-4242.", "outcome": "Merged #77.",
            "items": items}


def test_extract_session_stores_episodes_with_record_ids(transcript: Path, tmp_path: Path,
                                                         monkeypatch):
    monkeypatch.setattr(episodes_store, "EPISODES_DIR", tmp_path / "episodes")
    calls = []

    def fake_call(cache_dir, key_text, system_prompt, stdin_text, schema, usage, lock, timeout):
        calls.append(stdin_text)
        return fake_episode([{"kind": "correction", "text": "Use the deferred retry wrapper.",
                              "refs": ["[r5]"]}])

    monkeypatch.setattr(episodes, "_cached_call", fake_call)
    monkeypatch.setattr(episodes, "MIN_PROMPTS", 2)
    import threading

    path = episodes.extract_session(transcript, episodes.Usage(), threading.Lock())
    stored = json.loads(path.read_text())
    assert len(calls) == 2 and all(GH not in c for c in calls)
    assert [e["segment"] for e in stored["episodes"]] == [0, 1]
    assert stored["episodes"][1]["items"][0]["record_uuids"] == ["u5"]
    assert not needs_extraction(transcript)
    with transcript.open("a") as handle:
        handle.write(json.dumps(record("user", "u6", "one more")) + "\n")
    assert needs_extraction(transcript)


def test_short_session_is_stored_without_calling_the_model(transcript: Path, tmp_path: Path,
                                                            monkeypatch):
    monkeypatch.setattr(episodes_store, "EPISODES_DIR", tmp_path / "episodes")
    monkeypatch.setattr(episodes, "MIN_PROMPTS", 5)
    monkeypatch.setattr(episodes, "_cached_call", lambda *a, **k: pytest.fail("model called"))
    import threading

    stored = json.loads(episodes.extract_session(
        transcript, episodes.Usage(), threading.Lock()).read_text())
    assert stored["episodes"] == []
    assert not needs_extraction(transcript)


def stored_session(directory: Path, session_id: str, items: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    episode = {"session_id": session_id, "segment": 0, "part": 0,
               "started": "2026-11-20T01:00:00Z", "ended": "2026-11-20T03:00:00Z",
               **fake_episode(items)}
    (directory / f"{session_id}.json").write_text(json.dumps(
        {"session_id": session_id, "episodes": [episode]}))


def test_episode_documents_put_corrections_first_and_split_long_episodes(tmp_path: Path):
    items = [{"kind": "fact", "text": f"fact {n}", "refs": []} for n in range(ITEMS_PER_DOCUMENT)]
    items.append({"kind": "correction", "text": "Never queue pipelines by hand.", "refs": []})
    stored_session(tmp_path, SESSION, items)
    notes = episode_notes(tmp_path)
    assert [n.id for n in notes] == [f"episodes/{SESSION}/0-0-0.md", f"episodes/{SESSION}/0-0-1.md"]
    first, second = notes
    assert first.name == "INV-4242 rollout" and first.description == "Ship INV-4242."
    assert first.body.startswith("Outcome: Merged #77.\n\n- correction: Never queue")
    assert "Outcome" not in second.body and first.kind == "episode"


# ---------------------------------------------------------------------- recall via hook


def build_home(tmp_path: Path, episode_session: str) -> tuple[Path, Path, Path]:
    home = tmp_path / "home"
    memory = home / ".claude" / "projects" / "-home-x" / "memory"
    memory.mkdir(parents=True)
    (memory / "project_other.md").write_text(
        "---\nname: project-other\ndescription: unrelated\nmetadata:\n  type: project\n---\n"
        "Nothing about tickets here.\n")
    episodes_dir = tmp_path / "data" / "episodes" / "sessions"
    stored_session(episodes_dir, episode_session, [
        {"kind": "decision", "text": "INV-4242 ships behind the deferred retry wrapper.",
         "refs": []}])
    return home, episodes_dir, tmp_path / "index.sqlite"


def run_cli_index(home: Path, data_dir: Path, index: Path) -> None:
    env = {**os.environ, "HOME": str(home), "CCM_SHADOW_INDEX": str(index),
           "CCM_DATA_DIR": str(data_dir)}
    result = subprocess.run([sys.executable, "-m", "ccmem.cli", "index", "--notes"], env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


def run_prompt(home: Path, data_dir: Path, index: Path, session_id: str, prompt: str) -> str:
    env = {**os.environ, "HOME": str(home), "CCM_SHADOW_INDEX": str(index),
           "CCM_DATA_DIR": str(data_dir), "CCM_HMAC_KEY_FILE": str(home / "hmac.key")}
    env.pop("CCM_INJECT", None)
    payload = {"session_id": session_id, "transcript_path": "", "cwd": "/home/x",
               "hook_event_name": "UserPromptSubmit", "prompt": prompt}
    result = subprocess.run([sys.executable, "-m", "ccmem.hook"], input=json.dumps(payload),
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_hook_injects_a_past_session_episode_with_its_date(tmp_path: Path):
    home, _, index = build_home(tmp_path, SESSION)
    run_cli_index(home, tmp_path / "data", index)
    out = run_prompt(home, tmp_path / "data", index, "dddddddd-1111-2222-3333-444444444444",
                     "where is INV-4242?")
    context = json.loads(out)["hookSpecificOutput"]["additionalContext"]
    header, item, footer = context.split("\n")
    assert header.startswith('[memory recall: past session "INV-4242 rollout", 2026-11-20 (')
    assert header.endswith(" days ago)]")
    assert item == "- decision: INV-4242 ships behind the deferred retry wrapper."
    assert footer == f"[that session: `mem session {SESSION}`]"


def test_hook_does_not_inject_the_current_sessions_own_episode(tmp_path: Path):
    home, _, index = build_home(tmp_path, SESSION)
    run_cli_index(home, tmp_path / "data", index)
    assert run_prompt(home, tmp_path / "data", index, SESSION, "where is INV-4242?") == ""
