"""Split a note body into chunks of about CHUNK_TOKENS tokens on headings, then paragraphs.

Each chunk starts with its heading trail so a chunk read alone keeps its context.
Token counts are estimated from words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_TOKENS = 300
TOKENS_PER_WORD = 1.35

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n")


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    text: str


def estimate_tokens(text: str) -> int:
    return int(len(text.split()) * TOKENS_PER_WORD + 0.5)


def _sections(body: str) -> list[tuple[str, str]]:
    """(heading trail, section text) pairs in document order."""
    sections: list[tuple[str, str]] = []
    trail: list[tuple[int, str]] = []
    lines: list[str] = []

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            sections.append((" > ".join(title for _, title in trail), text))
        lines.clear()

    in_fence = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            trail = [(lvl, title) for lvl, title in trail if lvl < level]
            trail.append((level, heading.group(2)))
        else:
            lines.append(line)
    flush()
    return sections


def _split_oversized(paragraph: str, limit: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE_END.split(paragraph):
        if not sentence.strip():
            continue
        candidate = " ".join(current + [sentence])
        if current and estimate_tokens(candidate) > limit:
            pieces.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    words_per_piece = max(1, int(limit / TOKENS_PER_WORD))
    result: list[str] = []
    for piece in pieces:
        words = piece.split()
        if estimate_tokens(piece) <= limit:
            result.append(piece)
        else:
            result.extend(
                " ".join(words[i : i + words_per_piece])
                for i in range(0, len(words), words_per_piece)
            )
    return result


def chunk_body(body: str, limit: int = CHUNK_TOKENS) -> list[Chunk]:
    chunks: list[str] = []
    for trail, text in _sections(body):
        prefix = f"{trail}\n" if trail else ""
        budget = max(50, limit - estimate_tokens(prefix))
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        current: list[str] = []
        for paragraph in paragraphs:
            parts = [paragraph] if estimate_tokens(paragraph) <= budget else _split_oversized(paragraph, budget)
            for part in parts:
                candidate = "\n\n".join(current + [part])
                if current and estimate_tokens(candidate) > budget:
                    chunks.append(prefix + "\n\n".join(current))
                    current = [part]
                else:
                    current.append(part)
        if current:
            chunks.append(prefix + "\n\n".join(current))
    return [Chunk(ordinal=i, text=text) for i, text in enumerate(chunks)]
