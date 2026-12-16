"""A simulated session for `mem try`: type a line as if prompting Claude and get what the
recall hook would decide.

The line goes through the hook's own steps: harness text is dropped, secrets are redacted,
the cue is the last typed line plus the last five simulated tool calls, the typed line goes
to the meaning service, and hook.recall searches, scores each unit with its probability of
helping, applies the paste rule and builds the pasted text. The meaning search waits up to
REPL_MEANING_TIMEOUT_SECONDS, longer than the hook does. A session state held in memory
makes each unit paste once until /reset. Nothing is logged
and no live session state is touched. ccmem.ui.tryout draws the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ccmem import hook
from ccmem.activity import local_now
from ccmem.episodes_store import session_id_of_document
from ccmem.lexical import LexicalIndex
from ccmem.prompts import human_text
from ccmem.redact import redact_text
from ccmem.types import Cue

REPL_SESSION_ID = "mem-repl"
REPL_MEANING_TIMEOUT_SECONDS = 2.0
HELP = """Type a line as if it were a prompt to Claude; mem shows what the hook would paste.
  /tool <command or path>   add a tool call (a path is a Read, anything else a Bash command)
  /cue                      show what is being searched
  /reset                    start over: forget the prompt, tool calls and what was pasted
  /help                     this text
  /quit                     leave (end of input works too)"""


def fresh_state() -> hook.SessionState:
    """A session started in the home directory, so the home memory folder is its own."""
    return hook.SessionState(session_id=REPL_SESSION_ID, cwd=str(Path.home()),
                             started=local_now())


def simulated_tool_call(argument: str) -> tuple[str, dict[str, str]]:
    """A Read for something that looks like a path, else a Bash command."""
    text = argument.strip()
    if text.startswith(("/", "~/")) and " " not in text:
        return "Read", {"file_path": str(Path(text).expanduser())}
    return "Bash", {"command": text}


def unit_verdict(candidate: hook.RecallCandidate, unit: hook.UnitCandidate) -> str:
    """What became of one unit, in plain words."""
    decision = candidate.decisions.get(unit.unit_id)
    if decision is None:
        return "pasted"
    if decision is hook.SkipReason.TOO_WEAK:
        return f"below the paste bar {candidate.bar:.2f}"
    return decision.value


def paste_reason(candidate: hook.RecallCandidate) -> str:
    """Why a candidate was pasted or not: what became of its best unit, with how many of a
    summary's items were pasted."""
    if not candidate.units:
        return candidate.skipped.value if candidate.skipped else "not scored"
    pasted = candidate.pasted_units
    best = pasted[0] if pasted else candidate.best_unit
    assert best is not None
    if best.item is None:
        return unit_verdict(candidate, best)
    total = len(candidate.units)
    if pasted:
        return f"{len(pasted)} of {total} items pasted"
    return f"none of {total} items pasted: best item {unit_verdict(candidate, best)}"


def candidate_title(index: LexicalIndex, note_id: str) -> str:
    """Like `project_x.md` or `past session "Title"`. A note's title is its file name alone,
    with no space in it, so a narrow column never wraps the name away from its row."""
    if session_id_of_document(note_id) is None:
        return Path(note_id).name
    row = index.db.execute("SELECT name FROM note WHERE id = ?", (note_id,)).fetchone()
    return f'past session "{row[0]}"' if row else f"past session {note_id}"


@dataclass
class RecallRepl:
    """One simulated session over a notes index; handle() answers one typed line."""

    index_path: Path
    state: hook.SessionState = field(default_factory=fresh_state)

    def handle(self, line: str) -> Tried | str | None:
        """What one line gives: a search, a reply to a command, or None when the line ends
        the session."""
        text = line.strip()
        if not text:
            return ""
        command, _, argument = text.partition(" ")
        match command:
            case "/quit" | "/exit":
                return None
            case "/help":
                return HELP
            case "/reset":
                self.state = fresh_state()
                return "started over: no prompt, no tool calls, nothing pasted yet"
            case "/cue":
                cue = hook.session_cue(self.state, hook.MAIN_CONTEXT)
                return "\n".join(["prompt: " + (cue.prompt or "(none)"),
                                  *("tool:   " + event for event in cue.tool_events)])
            case "/tool":
                if not argument.strip():
                    return "usage: /tool <command or path>"
                tool_name, tool_input = simulated_tool_call(argument)
                self.state.add_tool_event(hook.MAIN_CONTEXT,
                                          hook.tool_event_line(tool_name, tool_input))
                self.state.mark_read(hook.notes_read_by_tool(tool_name, tool_input))
                return self.recall()
        if text.startswith("/"):
            return f"unknown command {command}; /help lists them"
        human = human_text(text)
        if not human:
            return "that is harness text only; the hook ignores it and keeps the last prompt"
        self.state.prompt = redact_text(human).text
        return self.recall()

    def recall(self) -> Tried:
        """Search the current cue the way the hook does and mark what it pastes as shown."""
        cue = hook.session_cue(self.state, hook.MAIN_CONTEXT)
        meaning = hook.meaning_outcome(cue.prompt, timeout=REPL_MEANING_TIMEOUT_SECONDS)
        index = LexicalIndex.open_read_only(self.index_path)
        try:
            found = hook.recall(index, cue, set(self.state.read) | set(self.state.injected),
                                self.state.session_id, inject=True, meaning=meaning,
                                own_folder=hook.memory_folder_of(self.state.cwd))
            titles = {c.doc_id: candidate_title(index, c.doc_id) for c in found.candidates}
        finally:
            index.db.close()
        for candidate in found.pasted:
            if session_id_of_document(candidate.doc_id) is None:
                self.state.injected.append(candidate.doc_id)
            else:
                self.state.injected.extend(u.unit_id for u in candidate.pasted_units)
        return Tried(cue=cue, found=found, titles=titles)



@dataclass(frozen=True)
class Tried:
    """One search of the simulated session: what was searched, what the hook decided, and
    a readable title per candidate."""

    cue: Cue
    found: hook.Recall
    titles: dict[str, str]


