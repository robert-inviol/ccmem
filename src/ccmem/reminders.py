"""Rule reminders before an action that is hard to take back.

On PreToolUse the hook asks reminder_for whether the tool call commits, pushes, merges,
reviews or posts on GitHub, posts a message, or deploys. For such a call it returns a short
reminder that the hook pastes before the call runs, without blocking it:
- whether the user's latest message asks for that action in so many words;
- what the user said about it earlier in the session, newest first;
- the lines of the CLAUDE.md files in effect, and the feedback notes, that speak of it.
Every other call gets None. Nothing here calls a model, so the reminder costs only a read
of the transcript, the CLAUDE.md files and the feedback notes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ccmem.notes import NoteParseError, parse_note_text
from ccmem.paths import PROJECTS_ROOT
from ccmem.prompts import human_text
from ccmem.redact import redact_text
from ccmem.vocabulary import LOCAL

EARLIER_WORDS_SHOWN = 3
RULE_LINES_SHOWN = 4
NOTES_SHOWN = 2
QUOTE_CHARS = 240
NOTE_MIN_TOPIC_HITS = 2
"""Topic words a feedback note must hold to count as speaking of the action."""
FEEDBACK_KIND = "feedback"


class RiskyAction(StrEnum):
    COMMIT = "commit"
    PUSH = "push"
    MERGE = "merge"
    REVIEW = "post a PR review"
    POST = "post a message or comment"
    DEPLOY = "deploy or run a pipeline"


@dataclass(frozen=True)
class ActionWords:
    command: re.Pattern[str]
    """Matches a Bash command that takes the action."""
    asks: re.Pattern[str]
    """Matches the user's words when they ask for the action."""
    topic: re.Pattern[str]
    """Matches the user's words, rule lines and notes that speak of the action."""


_GIT = r"\bgit\b(?:\s+-\S+(?:\s+\S+)?)*\s+"
_VERB_END = r"(?![-\w])"
"""Keeps git merge-base and git commit-tree out."""
ACTION_WORDS: dict[RiskyAction, ActionWords] = {
    RiskyAction.COMMIT: ActionWords(
        re.compile(_GIT + r"commit" + _VERB_END),
        re.compile(r"\bcommit", re.I),
        re.compile(r"\bcommit", re.I)),
    RiskyAction.PUSH: ActionWords(
        re.compile(_GIT + r"push" + _VERB_END),
        re.compile(r"\bpush", re.I),
        re.compile(r"\bpush|\bcommit", re.I)),
    RiskyAction.MERGE: ActionWords(
        re.compile(_GIT + r"merge" + _VERB_END + r"|\bgh\s+pr\s+merge\b"),
        re.compile(r"\bmerge", re.I),
        re.compile(r"\bmerg", re.I)),
    RiskyAction.REVIEW: ActionWords(
        re.compile(r"\bgh\s+pr\s+review\b|\bgh\s+api\b.*/reviews\b"),
        re.compile(r"\b(post|approve|submit|request changes)", re.I),
        re.compile(r"\b(post|approv|github|review comment)", re.I)),
    RiskyAction.POST: ActionWords(
        re.compile(r"\bgh\s+(pr|issue)\s+comment\b|\bgh\s+api\b.*/comments\b"),
        re.compile(r"\b(post|send|comment|reply|message)", re.I),
        re.compile(r"\b(post|send|comment|reply|draft|teams|slack|linear)", re.I)),
    RiskyAction.DEPLOY: ActionWords(
        re.compile(r"\baz\s+pipelines\s+run\b|\bpulumi\s+up\b|\bwrangler\s+deploy\b"),
        re.compile(r"\b(deploy|ship|run the pipeline|queue)", re.I),
        re.compile(r"\b(deploy|pipeline|staging|prod)", re.I)),
}

POSTING_TOOLS = re.compile(
    r"(slack_send_message|slack_post_message|teams_send_message|reply_comment|"
    r"save_comment|create_comment|send_email)$")
"""MCP tools that post a message where other people read it."""


def risky_action(tool_name: str, tool_input: Any) -> RiskyAction | None:
    if POSTING_TOOLS.search(tool_name):
        return RiskyAction.POST
    if tool_name != "Bash" or not isinstance(tool_input, dict):
        return None
    command = str(tool_input.get("command") or "")
    for action, words in ACTION_WORDS.items():
        if words.command.search(command):
            return action
    return None


def typed_messages(transcript: Path) -> list[str]:
    """What the user typed in the session, oldest first: user records of the main thread
    whose text is not harness text or a tool result."""
    messages = []
    if not transcript.is_file():
        return messages
    with transcript.open(errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (record.get("type") != "user" or record.get("isSidechain")
                    or record.get("isMeta") or record.get("isCompactSummary")):
                continue
            content = record.get("message", {}).get("content")
            if isinstance(content, list):
                content = "\n".join(block.get("text", "") for block in content
                                    if isinstance(block, dict) and block.get("type") == "text")
            if isinstance(content, str) and (text := human_text(content)):
                messages.append(text)
    return messages


def quote(text: str) -> str:
    flat = " ".join(redact_text(text).text.split())
    return flat if len(flat) <= QUOTE_CHARS else flat[:QUOTE_CHARS].rstrip() + "..."


def rule_lines(claude_files: Iterable[Path], topic: re.Pattern[str]) -> list[str]:
    lines = []
    for path in claude_files:
        if path.is_file():
            lines.extend(line.strip().lstrip("-* ").strip()
                         for line in path.read_text(encoding="utf-8").splitlines()
                         if topic.search(line))
    return [quote(line) for line in lines if line][:RULE_LINES_SHOWN]


def feedback_notes(folders: Sequence[str], topic: re.Pattern[str],
                   projects_root: Path) -> list[str]:
    """The feedback notes of the folders with the most topic words, as "file: description"."""
    scored = []
    for folder in dict.fromkeys(folders):
        for path in sorted((projects_root / folder).glob("*.md")):
            try:
                note = parse_note_text(path.read_text(encoding="utf-8"), folder, path)
            except (NoteParseError, UnicodeDecodeError):
                continue
            if note.kind != FEEDBACK_KIND:
                continue
            hits = len(topic.findall(f"{note.name} {note.description} {note.body}"))
            if hits >= NOTE_MIN_TOPIC_HITS:
                scored.append((hits, f"{path.name}: {quote(note.description)}"))
    return [line for _, line in sorted(scored, key=lambda s: -s[0])[:NOTES_SHOWN]]


@dataclass(frozen=True)
class Reminder:
    action: RiskyAction
    asked_in_latest: bool
    text: str


def reminder_for(tool_name: str, tool_input: Any, transcript: Path,
                 claude_files: Sequence[Path], memory_folders: Sequence[str],
                 projects_root: Path = PROJECTS_ROOT) -> Reminder | None:
    action = risky_action(tool_name, tool_input)
    if action is None:
        return None
    words = ACTION_WORDS[action]
    messages = typed_messages(transcript)
    latest = messages[-1] if messages else ""
    asked = bool(words.asks.search(latest))
    user = LOCAL.user_label
    lines = [f"[ccmem: before you {action.value}, check {user} asked for it]"]
    if not latest:
        lines.append(f"- {user} has typed nothing in this session.")
    elif asked:
        lines.append(f'- {user}\'s latest message: "{quote(latest)}"')
    else:
        lines.append(f'- {user}\'s latest message does not ask for this: "{quote(latest)}"')
    earlier = [m for m in reversed(messages[:-1]) if words.topic.search(m)]
    lines += [f'- {user} said earlier: "{quote(m)}"' for m in earlier[:EARLIER_WORDS_SHOWN]]
    lines += [f"- rule: {line}" for line in rule_lines(claude_files, words.topic)]
    lines += [f"- memory: {note}"
              for note in feedback_notes(memory_folders, words.topic, projects_root)]
    return Reminder(action, asked, "\n".join(lines))
