<p align="center"><img src="docs/logo.png" alt="ccmem: a pixel hermit crab whose shell is a stack of sticky notes tied with red string" width="240"></p>

<h1 align="center">ccmem</h1>

<p align="center"><b>Every session carries the notes on its back.</b><br>
Claude Code sessions that remember what earlier sessions learned.</p>

A Claude Code session is a crab without a shell: it crawls out fresh every time, with
nothing on its back. ccmem is the shell. Every lesson, correction and dead end gets
written on a sticky note and stacked up, and the next session carries the pile, tied
together with a red reminder string that tugs before anything hard to undo.

Without it, a session re-reads code to work out things a session
worked out last week, repeats mistakes you already corrected, and asks questions you
already answered. ccmem fixes that: it indexes every memory note and every past session,
and when a prompt or tool call touches something a past session learned, it pastes just
that piece into the session, short and with a pointer to the source.

```
you:    how do I get into the staging database again

ccmem:  [memory recall: reference_staging_db_access.md, written 2026-11-30 (today)]
        The staging database password is never in .env: run `vault login -method=oidc`,
        then `vault read secret/staging/db`. A 403 means the OIDC token expired; log in
        again rather than asking for a new role.
        Check: Verify the vault path and login method still apply.
        [full note: ~/.claude/projects/-home-alice/memory/reference_staging_db_access.md]
```

Claude sees that before it starts on the prompt. You don't have to explain it again.

## How it works

```
 session saves a note ──► background: card (Haiku), index, meaning vectors, repeat check
 session ends ──────────► scrub secrets from the transcript ──► Haiku summary of what it
                          learned (facts, decisions, corrections, dead ends, open threads)
                          ──► judge each paste it got: used, ignored or contradicted

 you type a prompt ─┐
 Claude runs a tool ┴──► keyword + name search ─┐   (main thread only; subagents' tool
                                                    calls are not searched)
                         meaning search (GPU) ──┴──► relevance score per memory ──► paste
                                                     the few that clear the bar
```

- **Two kinds of memory.** Notes Claude Code saves in `~/.claude/projects/*/memory/`, and
  summaries of every past session, written at session end.
- **Search.** SQLite full-text search with ticket, PR, host and site names weighted up,
  fused with meaning search (`bge-small-en-v1.5`, in the `ccm.d` daemon, about 15 ms).
- **Relevance.** Each candidate gets one probability of helping with this prompt, from a
  small fitted model: meaning closeness, shared keywords, name matches, age and how useful
  it has been. It pastes if the probability is 0.25 or more and at least 70% of the best
  match's. There's no fixed count, a 4,000-character ceiling, and nothing pastes twice into
  one context.
- **Scope.** Whatever its probability, a memory is skipped when it isn't about this work:
  open threads from past sessions (status, not lessons), items about tickets or PRs the
  session isn't on, notes from another project's folder unless a name matches, weak matches
  on a short prompt, and anything the last three sessions only ignored. At most two items
  of one past session paste at once, three per context. When several past sessions hold the
  same lesson, only the newest one's copy pastes. A summary item that restates a memory
  note gives way to the note: Haiku checks each new decision, correction and dead end
  against its three nearest notes once, in the background (`ccm restated` lists the
  matches).
- **Short, not truncated.** A note pastes as a ~70-word card Haiku wrote for it, plus a
  `Check:` line saying what may have gone stale and the full path. A past session pastes
  only the items that cleared the bar.
- **It learns.** Every paste is judged when the session compacts or ends. Sessions run
  without a transcript are never summarised or judged; `ccm status` lists them. Memories that keep getting
  ignored sink. Contradicted ones are kept but carry a `Disputed:` line from then on.
- **One note per fact.** When a note is saved, its nearest neighbours in the same project
  are checked: repeats are merged, and disagreements are marked disputed, never silently
  resolved. Every merge can be undone.
- **Reminders before what's hard to undo.** Before a commit, push, merge, PR review,
  posted comment or message, or deploy, ccmem pastes whether your latest message asks for
  it, what you said about it earlier in the session, and the CLAUDE.md lines and feedback
  notes on it. It never blocks the command.
- **Measured against repeats.** Once a day a background job marks which of your
  corrections repeat one from an earlier session; `ccm usage` shows them by week, with the
  reminders given.
- **Secrets stay out.** Transcripts are redacted before any model sees them.

## The `ccm` command

`ccm` (or `mem`) shows what is in memory and whether it's helping. Run `ccm` on its own
for one screen: is it working, what's in memory, this week's use, and what needs
attention.

| When you want to... | Run |
|---|---|
| Check everything is working | `ccm`, `ccm status` |
| See why a memory was or wasn't pasted | `ccm try "<prompt>"` (or plain `mem` for an interactive prompt) |
| Watch it live while you work | `ccm tail [session]` |
| Find what's known about something | `ccm search <words>`, `ccm entity INV-123`, `ccm note <name>` |
| See what one session was given and whether it used it | `ccm session <name>` |
| Browse sessions and pastes with the full text | `ccm explore` |
| Check pastes are helping, and how often you repeat a correction | `ccm usage` |
| See which sessions are connected | `ccm sessions` |
| Check background jobs ran | `ccm background` |
| Check hook speed | `ccm speed` |
| See Haiku spend | `ccm cost` |
| Check what was scrubbed from transcripts | `ccm redaction` |
| Review repeated or contradicting notes | `ccm dedupe --list`, `ccm dedupe --undo <id>` |
| Rebuild by hand | `ccm index`, `ccm cards` |

Listings take `--json`; `--details` adds the scoring. Output is plain text in a pipe or with
`NO_COLOR`.

## Install

Linux with systemd, Python 3.13, [uv](https://docs.astral.sh/uv/) and `jq`. An NVIDIA GPU
is optional; meaning search runs on the CPU without one.

```sh
git clone https://github.com/robert-inviol/ccmem ~/src/ccmem
cd ~/src/ccmem
uv sync

# the CLI
mkdir -p ~/.local/bin
printf '#!/bin/sh\nexec %s/.venv/bin/python -m ccmem.cli "$@"\n' "$PWD" > ~/.local/bin/ccm
chmod +x ~/.local/bin/ccm && ln -sf ccm ~/.local/bin/mem

ccm index --all                      # build the index from existing notes and sessions
scripts/install-meaning-service.sh   # the ccm.d daemon (systemd user unit)
scripts/install-job-units.sh         # background job units (index, cards, scrub, summary, repeats)
scripts/install-hooks.sh             # hooks in ~/.claude/settings.json (backed up first)
```

The first full index of a large history is heavy. Run it under a memory and CPU cap on a
laptop, for example
`systemd-run --user --scope -p CPUQuota=400% -p MemoryMax=8G ccm index --all`.

Background work runs as systemd user units in the `ccm-jobs` slice, capped at 4 CPUs and
8 GB together; the hook starts them and a failed start shows in `ccm status`. Their logs:
`journalctl --user -u 'ccm-*'`.

Hooks load only in sessions started after install, so restart open sessions
(`ccm sessions` lists the ones still unconnected). Session summaries, cards and judging use
the `claude` CLI with Haiku; expect a few dollars a week.

| To... | Do |
|---|---|
| Turn pasting off but keep logging | `CCM_INJECT=0` in the environment |
| Remove the hooks | `scripts/install-hooks.sh --remove` |
| Remove the daemon | `scripts/install-meaning-service.sh --remove` |
| Remove the job units | `scripts/install-job-units.sh --remove` |

## Vocabulary

ccmem knows a few words of your work from `data/vocabulary.toml`, a local file that stays
out of git: your name (used in the prompts, reminders and reports), teammates, repo names,
customer or site codes, GitHub orgs and ticket prefixes. These names weigh more in search
and decide which past session is about which ticket. Copy
[`vocabulary.example.toml`](vocabulary.example.toml) to start; every key is optional.
Without the file ccmem still learns repo names and site codes from your notes, and calls
you "the user". A file that doesn't parse stops ccmem with the reason.

## Where things live

| What | Where |
|---|---|
| Code | `src/ccmem/`, CLI views in `src/ccmem/ui/` |
| Index, vectors, cards, summaries, usefulness record, vocabulary | `data/` (gitignored: it holds text from your sessions) |
| Logs, daemon socket | `~/.local/state/ccmem/` |
| Redaction backups | `~/.local/share/ccmem/` (plaintext, secrets included) |
| Redaction key | `~/.config/ccmem/hmac.key` |

## Tests

```sh
uv run pytest
```

Tests use temp folders, a fake meaning service and a stub `claude`, so they never touch
your real memory or spend money.

## Limits

- Hooks don't run inside dev containers. Those sessions get only their folder's
  `MEMORY.md`, which is why notes are never merged across project folders.
- The relevance model was fitted on agent-labelled questions. Scope rules on top of it were
  set from the first day of judged pastes, a small sample.
- Notes that copy outside state (ticket status, what's deployed) go stale. ccmem pastes them
  with a `Check:` line, but the source system is always the truth.
