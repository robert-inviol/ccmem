"""Separate what the user typed from harness text that arrives as a UserPromptSubmit prompt.

Claude Code submits task notifications, cross-session and agent messages, system
reminders, shell-mode echoes and slash-command wrappers through the same hook as typed
prompts. human_text drops those parts and returns what is left, or "" when nothing
substantive remains.
"""

from __future__ import annotations

import re

HARNESS_TAGS: tuple[str, ...] = (
    "task-notification", "cross-session-message", "agent-message", "system-reminder",
    "bash-input", "bash-stdout", "bash-stderr", "command-name", "command-message",
    "local-command-stdout", "local-command-stderr", "local-command-caveat",
)
HARNESS_PREFIXES: tuple[str, ...] = (
    "[SYSTEM NOTIFICATION", "Another Claude session sent a message",
)
"""A prompt that starts with one of these is harness text from start to end."""

_HARNESS_BLOCK = re.compile(
    r"<(" + "|".join(map(re.escape, HARNESS_TAGS)) + r")\b[^>]*>.*?(?:</\1\s*>|\Z)",
    re.DOTALL,
)
_COMMAND_ARGS_TAG = re.compile(r"</?command-args\s*>")
_SUBSTANCE = re.compile(r"[A-Za-z0-9]{2,}")


def human_text(prompt: str) -> str:
    """The prompt without harness blocks, stripped. "" when it starts with a harness
    prefix, or when harness blocks were removed and what is left holds no word of two or
    more letters or digits. A prompt with no harness text comes back stripped, however
    short."""
    text = prompt.strip()
    if text.startswith(HARNESS_PREFIXES):
        return ""
    remainder = _COMMAND_ARGS_TAG.sub("", _HARNESS_BLOCK.sub("", text)).strip()
    if remainder == text:
        return text
    if remainder.startswith(HARNESS_PREFIXES) or not _SUBSTANCE.search(remainder):
        return ""
    return remainder
