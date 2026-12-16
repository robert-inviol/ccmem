"""The `mem` command line: parses the command, gathers the view's data, and prints it with
colour on a terminal or as plain text in a pipe; --json prints the data itself."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rich.console import RenderableType

from ccmem.cli import (
    EmbeddingModel,
    Locations,
    MemError,
    NoteParseError,
    SearchRetriever,
    Stores,
    cards_result,
    entity_result,
    note_detail,
    render_cards,
    render_index,
    run_index,
    run_search,
    status_locations,
)
from ccmem.ui.documents import describe
from ccmem.ui.places import Places
from ccmem.ui.theme import Ui

HELP = """ccm (also mem): what is in Claude Code's memory, and how it is being used

  ccm                      one screen: is it working, what is in memory, this week's use

Is it working
  ccm status               hooks, open sessions, meaning search (GPU or CPU, memory), index
  ccm background           rebuilds, cards, vectors, summaries, scrubbing: runs, time, failures
  ccm speed                how long each search makes Claude wait, day by day

What is in memory
  ccm contents             notes by kind and age, session summaries, growth, size on disk
  ccm search <words>       notes and summaries that match
  ccm note <name>          one note: its text, its sessions, how often it was pasted
  ccm entity <INV-123|#711>  notes and sessions naming a ticket or PR

How it is used
  ccm usage                searches and pastes per day, most pasted, used or ignored, disputed
  ccm sessions             open and recent sessions, connected or needing a restart
  ccm session <name>       what one session was given, after what, whether it was used
  ccm explore              browse sessions and their pastes, with the full text (interactive)
  ccm try [line]           type a line, see every candidate and what would be pasted
  ccm timeline             everything ccmem did, in time order
  ccm tail [session]       watch searches and pastes live

Cost and safety
  ccm cost                 Haiku spend per day and in total
  ccm redaction            secrets scrubbed from transcripts, and the backups that hold them

Upkeep
  ccm index [--notes|--sessions|--all]   rebuild the search indexes
  ccm cards [--all]        write cards for new or changed notes
  ccm dedupe [--apply]     notes that repeat or contradict each other; --apply merges
  ccm dedupe --list        merges so far and open contradictions
  ccm dedupe --undo <id>|--undo-all   put merged notes back
  ccm dedupe --undo-cross-folder      put back merges across memory folders
  ccm restated [--check]   summary items that restate a memory note; --check checks new ones

Listings take --json; --details adds scores. Output is plain text in a pipe or with NO_COLOR.
ccm <command> --help shows a command's options."""


def places_of(locations: Locations) -> Places:
    return Places(status=status_locations(locations), data_dir=locations.data_dir,
                  share_dir=locations.share_dir, vectors=locations.vectors)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ccm", description=HELP, usage="ccm [command] ...",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", metavar="command")

    def command(name: str, help_text: str, days: int | None = None) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--json", action="store_true", help="the data as JSON")
        if days is not None:
            sub.add_argument("--days", type=int, default=days, help=f"window (default {days})")
        return sub

    command("overview", "one screen: working, contents, this week")
    command("status", "hooks, open sessions, meaning search, index")
    command("background", "background jobs: runs, durations, failures", days=7)
    command("speed", "hook time per event, day by day", days=7)
    command("contents", "notes, summaries, growth and size on disk")
    search = command("search", "notes and summaries that match")
    search.add_argument("query", nargs="+")
    search.add_argument("-k", type=int, default=5, help="how many (default 5)")
    search.add_argument("--folder", help="one project folder, e.g. home-alice")
    search.add_argument("--details", action="store_true", help="rank scores")
    search.add_argument("--retriever", choices=[r.value for r in SearchRetriever],
                        default=SearchRetriever.LEXICAL.value, help="search method (testing)")
    search.add_argument("--model", choices=[m.value for m in EmbeddingModel],
                        default=EmbeddingModel.BGE_SMALL.value,
                        help="embedding model for --retriever hybrid")
    command("note", "one note with its sessions and use").add_argument(
        "note", help="file name, name or note id (after `--` when it starts with a dash)")
    command("entity", "notes and sessions naming a ticket or PR").add_argument("entity")
    command("usage", "searches, pastes and their outcomes", days=7)
    command("sessions", "open and recent sessions", days=1)
    session = command("session", "what one session was given and left behind")
    session.add_argument("session", help="name, id start or full id")
    session.add_argument("--full", action="store_true", help="the pasted text and every item")
    session.add_argument("--searches", action="store_true",
                         help="also the searches that pasted nothing, and why")
    session.add_argument("--details", action="store_true", help="relevance probability")
    commands.add_parser("explore", help="browse sessions and pastes (interactive)")
    tryout = command("try", "see what the hook would paste for a line")
    tryout.add_argument("line", nargs="*", help="the line; none opens the interactive search")
    tryout.add_argument("--details", action="store_true",
                        help="keyword strength, names matched, rank scores")
    command("timeline", "everything ccmem did, in time order", days=1).add_argument(
        "--searches", action="store_true", help="also searches that pasted nothing")
    commands.add_parser("tail", help="watch searches and pastes live").add_argument(
        "session", nargs="?", help="only this session")
    command("cost", "Haiku spend per day and in total", days=14)
    command("redaction", "transcript scrubbing and its backups")
    index = command("index", "rebuild the notes index and/or the session list")
    index.add_argument("--notes", action="store_true")
    index.add_argument("--sessions", action="store_true")
    index.add_argument("--all", action="store_true")
    index.add_argument("--reason", default="by hand", help="why the rebuild ran, for the log")
    cards = command("cards", "write cards for new or changed notes and list the rest")
    cards.add_argument("--all", action="store_true", help="also print every card's text")
    cards.add_argument("--reason", default="by hand", help="why the run started, for the log")
    cards.add_argument("--check-notes", action="store_true",
                       help="then check new or changed notes for duplicates and "
                            "contradictions (the background job, which holds the cards lock)")
    dedupe = command("dedupe", "find notes that repeat or contradict each other and merge "
                               "the repeats")
    dedupe.add_argument("--dry-run", action="store_true",
                        help="show what would merge and what contradicts (the default)")
    dedupe.add_argument("--apply", action="store_true",
                        help="merge the groups and mark the contradictions")
    dedupe.add_argument("--list", action="store_true",
                        help="merges so far and open contradictions")
    dedupe.add_argument("--undo", metavar="MERGE_ID", help="put one merge back")
    dedupe.add_argument("--undo-all", action="store_true", help="put every merge back")
    dedupe.add_argument("--undo-cross-folder", action="store_true",
                        help="put back every merge that took a note from another memory "
                             "folder, then merge again the members that share a folder")
    dedupe.add_argument("--force", action="store_true",
                        help="undo even when the kept note changed since the merge")
    restated = command("restated", "summary items that restate a memory note, which paste "
                                    "the note instead")
    restated.add_argument("--check", action="store_true",
                          help="first check the lesson items not checked yet (Haiku)")
    commands.add_parser("help", help="this command list")
    return parser


def restated_places(locations: Locations) -> dict[str, Path]:
    return {"episodes_dir": locations.episodes_dir, "store": locations.data_dir / "restated.sqlite",
            "vectors_path": locations.vectors, "projects_root": locations.projects_root,
            "activity_log": locations.state_dir / "activity.jsonl"}


def run_restated(args: argparse.Namespace, locations: Locations) -> str:
    """mem restated: every summary item found to restate a memory note, after checking the
    new ones with --check."""
    from ccmem import restated

    lines = []
    if args.check:
        run = restated.check_items(**restated_places(locations), reason="by hand")
        lines.append(f"checked {run.checked} items: {len(run.matches)} restate a note, "
                     f"{run.without_vectors} wait for vectors, {len(run.failures)} failed, "
                     f"${run.cost_usd:.3f}, {run.seconds} s")
        lines += [f"  FAILED {failure}" for failure in run.failures]
    places = restated_places(locations)
    matches = restated.stored_matches(places["store"], places["episodes_dir"])
    if args.json:
        return json.dumps([asdict(m) for m in matches], indent=2, ensure_ascii=False)
    lines.append(f"{len(matches)} summary items restate a memory note:")
    for match in matches:
        lines += [f"- {match.item_text}", f"  = {match.note_id}: {match.reason}"]
    return "\n".join(lines)


def dedupe_places(locations: Locations):
    from ccmem.dedupe import DedupePlaces

    return DedupePlaces(projects_root=locations.projects_root,
                        dedupe_dir=locations.data_dir / "dedupe", vectors=locations.vectors,
                        cache_dir=locations.data_dir / "cache", state_dir=locations.state_dir)


def rebuild_for(locations: Locations) -> Callable[[str, bool], None]:
    from ccmem.dedupe import rebuild_after_change

    return lambda reason, holding: rebuild_after_change(reason, holding, locations)


def run_dedupe(args: argparse.Namespace, locations: Locations) -> str:
    """mem dedupe: the dry run (default), --apply, --list, --undo, --undo-all and
    --undo-cross-folder."""
    from ccmem import dedupe

    places = dedupe_places(locations)
    rebuild = rebuild_for(locations)
    try:
        if args.undo:
            dedupe.undo(args.undo, places, force=args.force, rebuild=rebuild)
            return f"merge {args.undo} undone; its notes are kept apart from now on"
        if args.undo_all:
            ids = dedupe.undo_all(places, force=args.force, rebuild=rebuild)
            return (f"{len(ids)} merges undone: {', '.join(ids)}" if ids
                    else "no merges to undo")
        if args.undo_cross_folder:
            split = dedupe.undo_cross_folder(places, force=args.force, rebuild=rebuild)
            lines = [f"{len(split.undone)} merges across memory folders undone"
                     + (f": {', '.join(split.undone)}" if split.undone else "")]
            for record in split.remerged:
                lines.append(f"  merged again in one folder: keep {dedupe.short(record.survivor)}"
                             + "".join(f", absorb {dedupe.short(a['note_id'])}"
                                       for a in record.absorbed))
            return "\n".join(lines)
    except dedupe.DedupeError as error:
        raise MemError(str(error)) from error
    if args.list:
        found = dedupe.history(places.dedupe_dir)
        if args.json:
            return json.dumps(asdict(found), indent=2, ensure_ascii=False, default=str)
        return dedupe.render_history(found)
    if args.apply:
        run = dedupe.apply_backlog(places, rebuild=rebuild)
        notes = dedupe.load_notes(places.projects_root)
    else:
        run, notes = dedupe.plan_backlog(places)
    if args.json:
        return json.dumps(asdict(run), indent=2, ensure_ascii=False, default=str)
    return dedupe.render_plan(run, notes, applied=args.apply)


def is_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def run(argv: Sequence[str] | None = None, locations: Locations | None = None,
        ui: Ui | None = None, write: Callable[[str], None] | None = None) -> str:
    """The output of one mem command. Commands that run until stopped (explore, tail, an
    interactive try) write as they go and return an empty string."""
    from ccmem import sessionlog
    from ccmem.ui import (
        background,
        contents,
        cost,
        health,
        live,
        lookup,
        overview,
        redaction,
        sessions,
        speed,
        tryout,
        usage,
    )

    args = build_parser().parse_args(list(argv or []) or ["overview"])
    locations = locations or Locations()
    ui = ui or Ui.for_stream()
    write = write or emit
    places = places_of(locations)
    stores = Stores(locations)
    result: Any
    render: Callable[[Any], list[RenderableType]]

    def sources() -> sessionlog.LogSources:
        return sessionlog.LogSources.read(places.status)

    match args.command:
        case "overview":
            result = overview.gather_overview(places, sources())
            render = lambda view: overview.render_overview(view, ui)
        case "status":
            result = health.gather_status(places)
            render = lambda view: health.render_status(view, ui)
        case "background":
            result = background.gather_background(sources(), args.days)
            render = lambda view: background.render_background(view, ui)
        case "speed":
            result = speed.gather_speed(sources().recalls, args.days)
            render = lambda view: speed.render_speed(view, ui)
        case "contents":
            result = contents.gather_contents(places)
            render = lambda view: contents.render_contents(view, ui)
        case "usage":
            result = usage.gather_usage(sources(), args.days)
            render = lambda view: usage.render_usage(view, ui)
        case "cost":
            result = cost.gather_cost(places.cache_dir, sources().activity, days=args.days)
            render = lambda view: cost.render_cost(view, ui)
        case "redaction":
            result = redaction.gather_redaction(places)
            render = lambda view: redaction.render_redaction(view, ui)
        case "sessions":
            result = sessions.gather_session_list(sources(), args.days)
            render = lambda view: sessions.render_session_list(view, ui)
        case "session":
            try:
                result = sessions.gather_session(sources(), args.session,
                                                 full=args.full or args.json)
            except sessions.SessionNotFound as error:
                raise MemError(str(error)) from error
            full, searches, details = args.full, args.searches, args.details
            render = lambda page: sessions.render_session(
                page, ui, full, searches, details)
        case "timeline":
            from ccmem import status as sidecar

            result = sidecar.gather_log(places.status, args.days * 24, args.searches)
            if args.json:
                return json.dumps([asdict(line) for line in result], indent=2,
                                  ensure_ascii=False)
            return ui.render(live.render_timeline(result, ui))
        case "tail":
            session_id = None
            if args.session:
                try:
                    session_id = sessions.resolve(sources(), args.session)
                except sessions.SessionNotFound as error:
                    raise MemError(str(error)) from error
            live.tail(places.status, session_id, ui, write)
            return ""
        case "explore":
            from ccmem.ui.explore import run_explorer

            if not is_terminal():
                raise MemError("mem explore needs a terminal; mem session <name> --full "
                               "prints the same in text")
            run_explorer(sources())
            return ""
        case "try":
            from ccmem.repl import RecallRepl

            line = " ".join(args.line)
            if not locations.notes_index.is_file():
                raise MemError(f"no notes index at {locations.notes_index}; "
                               "run: mem index --notes")
            repl = RecallRepl(locations.notes_index)
            if line:
                result = tryout.answer(repl, line)
                if not isinstance(result, tryout.TryResult):
                    raise MemError(result or "nothing to search")
                details = args.details
                render = lambda found: tryout.render_try(found, ui, details)
            elif is_terminal() and not args.json:
                from ccmem.ui.explore import TRY_TAB, run_explorer

                run_explorer(sources(), initial=TRY_TAB)
                return ""
            else:
                tryout.run_lines(repl, ui, sys.stdin, write, args.details)
                return ""
        case "search":
            result = run_search(stores, " ".join(args.query), args.k, args.folder,
                                SearchRetriever(args.retriever), EmbeddingModel(args.model))
            details = args.details
            titles = describe(locations.notes_index, (h.note_id for h in result.hits))
            render = lambda found: lookup.render_search(found, titles, ui, details)
        case "note":
            try:
                result = note_detail(stores, args.note)
            except NoteParseError as error:
                raise MemError(str(error)) from error
            use = lookup.note_use(sources(), result.note_id)
            if args.json:
                return json.dumps(asdict(result) | {"use": asdict(use)}, indent=2,
                                  ensure_ascii=False)
            return ui.render(lookup.render_note(result, use, ui))
        case "entity":
            result = entity_result(stores, args.entity)
            titles = describe(locations.notes_index, (n.note_id for n in result.notes))
            render = lambda found: lookup.render_entity(found, titles, ui)
        case "index":
            everything = args.all or not (args.notes or args.sessions)
            runs = run_index(locations, args.notes or everything, args.sessions or everything,
                             args.reason)
            if args.json:
                return json.dumps([asdict(r) for r in runs], indent=2, ensure_ascii=False)
            return render_index(runs)
        case "cards":
            found = cards_result(locations, args.all, args.reason)
            checked = None
            if args.check_notes:
                from ccmem import dedupe, restated

                checked = dedupe.check_written(dedupe_places(locations), holding_cards_lock=True,
                                               rebuild=rebuild_for(locations))
                restated.check_items(**restated_places(locations), reason=args.reason)
            if args.json:
                return json.dumps(asdict(found), indent=2, ensure_ascii=False)
            if checked is None:
                return render_cards(found)
            return (render_cards(found) + f"\nmemory check: {len(checked.checked)} notes checked, "
                    f"{len(checked.merges)} merges, {len(checked.contradictions)} contradictions")
        case "dedupe":
            return run_dedupe(args, locations)
        case "restated":
            return run_restated(args, locations)
        case "help" | None:
            return HELP
    if getattr(args, "json", False):
        return json.dumps(asdict(result), indent=2, ensure_ascii=False, default=str)
    return ui.render(render(result))


def emit(text: str) -> None:
    print(text, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else list(argv)
    try:
        output = run(arguments)
    except KeyboardInterrupt:
        return 130
    except MemError as error:
        print(f"mem: {error}", file=sys.stderr)
        return 1
    try:
        if output:
            print(output)
    except BrokenPipeError:
        sys.stderr.close()
    return 0
