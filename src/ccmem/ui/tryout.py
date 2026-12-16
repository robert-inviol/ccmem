"""`mem try`: type a line as if prompting Claude and see the candidates the hook's search
finds, each with its probability of helping and the main reasons in plain words, why it was
or was not pasted, and the exact text it would paste.
The search is hook.recall through repl.RecallRepl, the code the live hook runs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from rich.console import RenderableType
from rich.panel import Panel
from rich.text import Text

from ccmem import hook
from ccmem.repl import RecallRepl, Tried, paste_reason, unit_verdict
from ccmem.ui import outcomes
from ccmem.ui.theme import Ui

SHOWN_SKIPPED = 8
"""Candidates that were not pasted shown after the pasted ones, best first."""
SHOWN_ITEMS = 3
ITEM_CHARS = 90
MEMORY_COLUMN_MIN = 36
MEMORY_COLUMN_MAX = 60
"""The memory column widens to the longest note name up to this, so names stay on one line."""


@dataclass
class Candidate:
    document_id: str
    title: str
    pasted: bool
    why: str
    """Why it was pasted, or why not, in plain words."""
    similarity: float | None
    keyword_per_word: float
    strong_name_match: bool
    names_matched: list[str]
    fused_score: float
    relevance: float | None
    """The probability of the candidate's best unit."""
    reasons: list[str]
    """What moved that probability most, in plain words."""
    items: list[ItemRow]
    """For a past session: its pasted items, or its best items when none was pasted."""


@dataclass
class ItemRow:
    text: str
    probability: float
    verdict: str
    reasons: list[str]


@dataclass
class TryResult:
    prompt: str
    tool_calls: list[str]
    meaning: str
    """ok, down (with the error) or no prompt."""
    candidates: list[Candidate]
    pasted_text: str | None


def item_rows(candidate: hook.RecallCandidate) -> list[ItemRow]:
    items = [u for u in candidate.units if u.item is not None]
    if not items:
        return []
    chosen = candidate.pasted_units or sorted(items, key=lambda u: -u.probability)[:SHOWN_ITEMS]
    rows = []
    for unit in chosen:
        assert unit.item is not None
        text = unit.item.line[2:]
        rows.append(ItemRow(text=text if len(text) <= ITEM_CHARS
                            else text[:ITEM_CHARS].rstrip() + "...",
                            probability=round(unit.probability, 4),
                            verdict=unit_verdict(candidate, unit), reasons=unit.reasons()))
    return rows


def try_result(tried: Tried) -> TryResult:
    found, terms = tried.found, tried.found.terms
    shown = found.pasted + [c for c in found.candidates if c.text is None][:SHOWN_SKIPPED]
    candidates = []
    for candidate in shown:
        hit = candidate.hit
        best = candidate.pasted_units[0] if candidate.pasted_units else candidate.best_unit
        candidates.append(Candidate(
            document_id=hit.note_id, title=tried.titles.get(hit.note_id, hit.note_id),
            pasted=candidate.text is not None, why=paste_reason(candidate),
            similarity=candidate.similarity,
            keyword_per_word=round(hit.bm25 / terms, 2) if terms else 0.0,
            strong_name_match=hit.strong_tier, names_matched=list(hit.entity_hits),
            fused_score=round(hit.score, 4),
            relevance=round(best.probability, 4) if best else None,
            reasons=best.reasons() if best else [], items=item_rows(candidate)))
    meaning = found.meaning
    state = (f"down ({meaning.error})" if meaning.state is hook.MeaningState.DOWN
             else meaning.state.value)
    return TryResult(prompt=tried.cue.prompt, tool_calls=list(tried.cue.tool_events),
                     meaning=state, candidates=candidates,
                     pasted_text=found.additional_context())


def answer(repl: RecallRepl, line: str) -> TryResult | str | None:
    """What one typed line gives in the simulated session: a search result, a reply to a
    command such as /tool or /reset, or None when the line ends the session."""
    reply = repl.handle(line)
    return try_result(reply) if isinstance(reply, Tried) else reply


def run_lines(repl: RecallRepl, ui: Ui, lines: Iterable[str], write: Callable[[str], None],
              details: bool) -> None:
    """Answer each line read from a pipe, echoing it first, until /quit or the end."""
    write(ui.render([ui.styled("Type a line as if prompting Claude; /help lists commands.",
                               "dim")]))
    for line in lines:
        write(f"\nmem> {line.rstrip()}")
        reply = answer(repl, line)
        if reply is None:
            return
        if isinstance(reply, TryResult):
            write(ui.render(render_try(reply, ui, details)))
        elif reply:
            write(reply)


def similarity_text(candidate: Candidate) -> str:
    return "-" if candidate.similarity is None else f"{candidate.similarity:.3f}"


def render_try(result: TryResult, ui: Ui, details: bool) -> list[RenderableType]:
    out: list[RenderableType] = []
    if result.meaning.startswith("down"):
        out.append(ui.styled(f"Meaning search is {result.meaning}: keywords and names only",
                             "bad"))
    cue = Text.assemble(ui.styled("searched  ", "label"), result.prompt or "(no prompt)")
    for call in result.tool_calls:
        cue.append("\n          ")
        cue.append(call, "" if ui.plain else "#8a8f98")
    out.append(cue)
    pasted = [c for c in result.candidates if c.pasted]
    weights = hook.load_weights()
    out.append(ui.heading(
        f"Would paste {len(pasted)}" if pasted else "Would paste nothing",
        f"of {len(result.candidates)} candidates shown; a unit pastes at probability "
        f"{weights.bar:.2f} or more ({weights.bar_without_meaning:.2f} when meaning search is "
        f"down) unless it is below {weights.relative:.0%} of the best"))
    headers = ["", "memory", "probability", "result and main reasons", "meaning"]
    if details:
        headers += ["keywords/word", "names"]
    table = ui.table(*headers, right=("probability", "meaning", "keywords/word"))
    for candidate in result.candidates:
        mark = ui.styled("+" if ui.plain else "●", "paste") if candidate.pasted else \
            ui.styled("-" if ui.plain else "·", "dim")
        relevance = (f"{candidate.relevance:.2f}" if candidate.relevance is not None
                     else outcomes.NOT_RECORDED)
        reasons = candidate.reasons if details else candidate.reasons[:2]
        row = [mark, ui.styled(candidate.title, "summary" if candidate.title.startswith(
            "past session") else "reference"), relevance,
            ui.styled("; ".join([candidate.why, *reasons]),
                      "paste" if candidate.pasted else "dim"),
            similarity_text(candidate)]
        if details:
            row += [f"{candidate.keyword_per_word:.2f}",
                    ", ".join(candidate.names_matched) + (" (strong)" if
                                                          candidate.strong_name_match else "")]
        table.add_row(*row)
        for item in candidate.items:
            item_reasons = item.reasons if details else item.reasons[:2]
            sub = ["", ui.styled(f"  item: {item.text}", "dim"), f"{item.probability:.2f}",
                   ui.styled("; ".join([item.verdict, *item_reasons]),
                             "paste" if item.verdict == "pasted" else "dim"), ""]
            if details:
                sub += ["", ""]
            table.add_row(*sub)
    longest = max((len(c.title) for c in result.candidates), default=0)
    table.columns[1].min_width = max(MEMORY_COLUMN_MIN, min(longest, MEMORY_COLUMN_MAX))
    out.append(table if result.candidates else ui.styled("no candidates", "dim"))
    if result.pasted_text:
        out.append(ui.heading("The exact text pasted into the session"))
        out.append(Text(result.pasted_text) if ui.plain else
                   Panel(Text(result.pasted_text), border_style="#3a3f47", padding=(0, 1)))
    if not details:
        out.append(ui.styled("--details adds every reason, keyword strength and names matched",
                             "dim"))
    return out
