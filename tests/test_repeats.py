"""Corrections alice repeats across sessions: the count over stored episodes, with the
meaning search and Haiku stubbed, its weekly totals, and `ccm usage` showing them with the
reminders given before risky commands. Everything lives under tmp_path."""

import json
from datetime import date
from pathlib import Path

import pytest
from test_cli import locations, mem, mem_json, sidecar_world, world  # noqa: F401
from test_ui import append_jsonl, now

from ccmem import llm, repeats
from ccmem.repeats import CandidatePair


def episode(session: str, transcript: Path, corrections: list[tuple[str, str, str]]) -> dict:
    """A stored episode file whose correction items cite records of the transcript, given
    as (record uuid, timestamp, text)."""
    transcript.write_text("".join(json.dumps({"uuid": u, "timestamp": t}) + "\n"
                                  for u, t, _ in corrections))
    return {"session_id": session, "transcript": str(transcript), "episodes": [{
        "started": corrections[0][1], "items": [
            {"kind": "correction", "text": text, "record_uuids": [u]}
            for u, _, text in corrections] + [{"kind": "fact", "text": "x", "record_uuids": []}]}]}


@pytest.fixture
def episodes(tmp_path: Path) -> Path:
    folder = tmp_path / "episodes"
    folder.mkdir()
    stored = {
        "s1": episode("s1", tmp_path / "s1.jsonl", [
            ("a", "2026-12-01T01:00:00Z", "Only commit when alice says commit and push.")]),
        "s2": episode("s2", tmp_path / "s2.jsonl", [
            ("b", "2026-12-08T01:00:00Z", "Do not commit without the words commit and push."),
            ("c", "2026-12-08T02:00:00Z", "Quote times in NZ time.")]),
    }
    for session, data in stored.items():
        (folder / f"{session}.json").write_text(json.dumps(data))
    return folder


def stub(monkeypatch: pytest.MonkeyPatch, same: bool = True) -> list[str]:
    calls: list[str] = []

    def pairs(corrections):
        return [CandidatePair(0, 1, 0.9)]

    def run_structured(system_prompt, stdin_text, schema, timeout=0):
        calls.append(stdin_text)
        return {"structured_output": {"same_rule": same}, "usage": {}, "total_cost_usd": 0.001}

    monkeypatch.setattr(repeats, "candidate_pairs", pairs)
    monkeypatch.setattr(llm, "run_structured", run_structured)
    return calls


def test_a_correction_confirmed_as_an_earlier_sessions_rule_is_a_repeat(episodes, tmp_path,
                                                                        monkeypatch):
    calls = stub(monkeypatch)
    monkeypatch.setattr(repeats, "SAME_RULE_CACHE", tmp_path / "cache")
    out = tmp_path / "repeats.json"
    run = repeats.count_repeats(episodes, out)
    assert (run.corrections, run.repeats, len(calls)) == (3, 1, 1)
    records = json.loads(out.read_text())["corrections"]
    assert [r["repeats"] for r in records] == [[], ["s1"], []]
    weeks = repeats.weekly_counts(out, weeks=2, today=date(2026, 12, 9))
    assert [(w.week_start, w.corrections, w.repeats) for w in weeks] == [
        (date(2026, 11, 30), 1, 0), (date(2026, 12, 7), 2, 1)]
    again = repeats.count_repeats(episodes, out)
    assert again.repeats == 1 and len(calls) == 1


def test_a_pair_haiku_does_not_confirm_is_no_repeat(episodes, tmp_path, monkeypatch):
    stub(monkeypatch, same=False)
    monkeypatch.setattr(repeats, "SAME_RULE_CACHE", tmp_path / "cache")
    assert repeats.count_repeats(episodes, tmp_path / "repeats.json").repeats == 0


def test_no_count_yet_gives_no_weeks(tmp_path):
    assert repeats.weekly_counts(tmp_path / "missing.json") == []


def test_usage_shows_repeated_corrections_by_week_and_reminders(world):  # noqa: F811
    sidecar_world(world)
    out = mem(world, "usage")
    assert "not counted yet: the ccm-repeats timer counts once a day" in out
    places = locations(world)
    places.data_dir.mkdir(parents=True, exist_ok=True)
    (places.data_dir / "repeats.json").write_text(json.dumps({"corrections": [
        {"session_id": "s1", "transcript": "", "text": "t", "record_uuid": "a",
         "timestamp": now(), "repeats": ["s0"]}]}))
    append_jsonl(places.state_dir / "activity.jsonl", [
        {"ts": now(), "activity": "reminder_shown", "session_id": "s1", "action": "COMMIT",
         "asked": False},
        {"ts": now(), "activity": "reminder_shown", "session_id": "s1", "action": "COMMIT",
         "asked": True}])
    out = mem(world, "usage")
    week = next(line for line in out.splitlines() if line.split()[3:5] == ["1", "1"])
    assert week
    reminder = next(line for line in out.splitlines() if line.startswith("commit"))
    assert reminder.split() == ["commit", "2", "1"]
    data = mem_json(world, "usage")
    assert data["repeats"][-1]["repeats"] == 1
    assert data["reminders"] == [{"action": "commit", "shown": 2, "not_asked": 1}]
