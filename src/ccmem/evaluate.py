"""Run the retrieval grid over the label sets and write results and a report.

    uv run python -m ccmem.evaluate [--sets missed_recall paraphrase ...] [--grid quick|full]

Grid: representation x retriever x embedding model x cue kind (Q1 prompt only, Q2 prompt
plus tool events). LLM_SELECT runs only on a fixed sample of cues because every query is a
Haiku call. Writes data/results/results.jsonl (one row per cue per config) and
data/results/REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ccmem.paths import DATA_DIR, INDEX_PATH
from ccmem.types import Cue, EmbeddingModel, Hit, Representation, Retriever

LABELS_DIR = DATA_DIR / "labels"
RESULTS_DIR = DATA_DIR / "results"
DEFAULT_SETS = ("missed_recall", "paraphrase", "hand", "ack")
TOP_K = 10
TORCH_THREADS = 4
LLM_SAMPLE_SIZE = 60
LLM_CONCURRENCY = 3
INJECTION_KEEP_FRACTION = 0.8
"""The score threshold keeps this fraction of correct top-1 hits on positive cues."""

MODEL_RETRIEVERS = frozenset({Retriever.VECTOR, Retriever.HYBRID, Retriever.HYBRID_GRAPH})


class CueKind(StrEnum):
    Q1 = "Q1"
    Q2 = "Q2"


@dataclass(frozen=True)
class Label:
    id: str
    set: str
    split: str
    prompt: str
    tool_events: tuple[str, ...]
    relevant: tuple[str, ...]

    def cue(self, kind: CueKind) -> Cue:
        events = list(self.tool_events) if kind == CueKind.Q2 else []
        return Cue(prompt=self.prompt, tool_events=events)


@dataclass(frozen=True)
class Config:
    representation: Representation
    retriever: Retriever
    model: EmbeddingModel | None
    cue_kind: CueKind

    @property
    def name(self) -> str:
        model = f"/{short_model(self.model)}" if self.model else ""
        return f"{self.representation.value}/{self.retriever.value}{model}/{self.cue_kind.value}"


def short_model(model: EmbeddingModel | None) -> str:
    return {EmbeddingModel.BGE_SMALL: "bge-small", EmbeddingModel.BGE_M3: "bge-m3"}.get(model, "-") \
        if model else "-"


# ---------------------------------------------------------------- metrics


def first_relevant_rank(got: Sequence[str], relevant: Iterable[str]) -> int | None:
    wanted = set(relevant)
    for rank, note_id in enumerate(got, start=1):
        if note_id in wanted:
            return rank
    return None


def recall_at(got: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of relevant notes in the top k, out of the most that could fit (min(|rel|, k))."""
    wanted = set(relevant)
    if not wanted:
        raise ValueError("recall needs at least one relevant note")
    return len(wanted & set(got[:k])) / min(len(wanted), k)


def reciprocal_rank(got: Sequence[str], relevant: Iterable[str]) -> float:
    rank = first_relevant_rank(got, relevant)
    return 1.0 / rank if rank else 0.0


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile; fraction in [0, 1]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def injection_threshold(correct_top_scores: Sequence[float],
                        keep_fraction: float = INJECTION_KEEP_FRACTION) -> float | None:
    """Score that keeps keep_fraction of the correct top-1 hits: the (1 - keep) percentile."""
    if not correct_top_scores:
        return None
    return percentile(correct_top_scores, 1.0 - keep_fraction)


def injects(scores: Sequence[float], threshold: float | None) -> bool:
    return threshold is not None and bool(scores) and scores[0] >= threshold


@dataclass
class Summary:
    n: int
    recall3: float
    recall5: float
    mrr: float

    @classmethod
    def of(cls, rows: list[dict]) -> Summary:
        positive = [r for r in rows if r["relevant"]]
        if not positive:
            return cls(0, float("nan"), float("nan"), float("nan"))
        return cls(
            n=len(positive),
            recall3=statistics.fmean(recall_at(r["got"], r["relevant"], 3) for r in positive),
            recall5=statistics.fmean(recall_at(r["got"], r["relevant"], 5) for r in positive),
            mrr=statistics.fmean(reciprocal_rank(r["got"], r["relevant"]) for r in positive),
        )


# ---------------------------------------------------------------- labels and grid


def load_labels(sets: Iterable[str], labels_dir: Path = LABELS_DIR) -> list[Label]:
    labels: list[Label] = []
    for set_name in sets:
        path = labels_dir / f"{set_name}.jsonl"
        if not path.exists():
            print(f"no label file {path}, skipping", file=sys.stderr)
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            labels.append(Label(
                id=row["id"], set=row.get("set", set_name), split=row.get("split", "test"),
                prompt=row["cue"]["prompt"], tool_events=tuple(row["cue"].get("tool_events", [])),
                relevant=tuple(row["relevant"]),
            ))
    return labels


def index_has_summaries(path: Path = INDEX_PATH) -> bool:
    db = sqlite3.connect(path)
    try:
        return bool(db.execute("SELECT count(*) FROM note WHERE summary IS NOT NULL").fetchone()[0])
    finally:
        db.close()


def build_grid(grid: str, with_summaries: bool) -> list[Config]:
    representations = [Representation.R0_NAME_DESCRIPTION, Representation.R1_BODY,
                       Representation.R2_CHUNKS]
    if grid == "full" and with_summaries:
        representations.append(Representation.R3_SUMMARY)
    if grid == "quick":
        retrievers = [Retriever.ENTITY, Retriever.BM25, Retriever.LEXICAL_HYBRID,
                      Retriever.VECTOR, Retriever.HYBRID]
        models = [EmbeddingModel.BGE_SMALL]
    else:
        retrievers = [Retriever.ENTITY, Retriever.BM25, Retriever.LEXICAL_HYBRID,
                      Retriever.VECTOR, Retriever.HYBRID, Retriever.HYBRID_GRAPH]
        models = [EmbeddingModel.BGE_SMALL, EmbeddingModel.BGE_M3]
    configs: list[Config] = []
    for representation in representations:
        for retriever in retrievers:
            if retriever == Retriever.ENTITY and representation == Representation.R2_CHUNKS:
                continue
            for model in (models if retriever in MODEL_RETRIEVERS else [None]):
                for kind in CueKind:
                    configs.append(Config(representation, retriever, model, kind))
    return configs


def llm_sample(labels: list[Label], size: int = LLM_SAMPLE_SIZE) -> list[Label]:
    """A fixed sample of positive cues spread across sets, plus every no-answer cue.
    Same labels on every run."""
    by_set: dict[str, list[Label]] = defaultdict(list)
    for label in labels:
        if label.relevant:
            by_set[label.set].append(label)
    rng = random.Random(7)
    sample: list[Label] = []
    per_set = max(1, size // max(1, len(by_set)))
    for set_name in sorted(by_set):
        pool = sorted(by_set[set_name], key=lambda l: l.id)
        sample.extend(rng.sample(pool, min(per_set, len(pool))))
    sample.extend(l for l in labels if not l.relevant)
    return sample


# ---------------------------------------------------------------- running


def run_config(config: Config, labels: list[Label], search, concurrency: int = 1) -> list[dict]:
    def one(label: Label) -> dict:
        started = time.perf_counter()
        hits: list[Hit] = search(label.cue(config.cue_kind), config.retriever,
                                 config.representation, config.model, k=TOP_K)
        latency_ms = (time.perf_counter() - started) * 1000
        got = [h.note_id for h in hits]
        return {
            "label_id": label.id, "set": label.set, "split": label.split,
            "config": config.name, "representation": config.representation.value,
            "retriever": config.retriever.value, "model": short_model(config.model),
            "cue_kind": config.cue_kind.value, "relevant": list(label.relevant),
            "got": got, "scores": [round(h.score, 5) for h in hits],
            "rank": first_relevant_rank(got, label.relevant), "latency_ms": round(latency_ms, 2),
        }

    if concurrency == 1:
        return [one(label) for label in labels]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, labels))


def warm_up(config: Config, search) -> None:
    search(Cue("warm up the index"), config.retriever, config.representation, config.model, k=1)


def run_grid(configs: list[Config], labels: list[Label], llm_labels: list[Label],
             search) -> list[dict]:
    rows: list[dict] = []
    for position, config in enumerate(configs, start=1):
        warm_up(config, search)
        started = time.perf_counter()
        rows.extend(run_config(config, labels, search))
        print(f"[{position}/{len(configs)}] {config.name}: {time.perf_counter() - started:.1f}s",
              file=sys.stderr)
    for kind in CueKind:
        config = Config(Representation.R0_NAME_DESCRIPTION, Retriever.LLM_SELECT, None, kind)
        started = time.perf_counter()
        rows.extend(run_config(config, llm_labels, search, concurrency=LLM_CONCURRENCY))
        print(f"[llm] {config.name}: {time.perf_counter() - started:.1f}s", file=sys.stderr)
    return rows


# ---------------------------------------------------------------- report


def folder_of(note_id: str) -> str:
    return note_id.split("/", 1)[0]


def group(rows: Iterable[dict], *keys: str) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return grouped


def fmt(value: float) -> str:
    return "-" if value != value else f"{value:.3f}"


def table(header: Sequence[str], body: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def latency_stats(rows: list[dict]) -> dict[str, tuple[float, float, int]]:
    stats = {}
    for (retriever, model), items in sorted(group(rows, "retriever", "model").items()):
        values = [r["latency_ms"] for r in items]
        stats[f"{retriever}/{model}"] = (percentile(values, 0.5), percentile(values, 0.95), len(values))
    return stats


def thresholds(rows: list[dict]) -> dict[str, float | None]:
    """Per config, the injection threshold from correct top-1 hits on train positives
    (all positives when a config has no train rows)."""
    result = {}
    for (config,), items in group(rows, "config").items():
        positives = [r for r in items if r["relevant"] and r["set"] != "hand"]
        train = [r for r in positives if r["split"] == "train"] or positives
        correct = [r["scores"][0] for r in train if r["rank"] == 1]
        rank_based = items[0]["retriever"] == Retriever.HYBRID_GRAPH.value
        result[config] = None if rank_based else injection_threshold(correct)
    return result


def label_text(labels_by_id: dict[str, Label], label_id: str, kind: str) -> str:
    label = labels_by_id[label_id]
    prompt = " ".join(label.prompt.split())[:220]
    text = f"prompt: `{prompt.replace('`', "'")}`"
    if kind == CueKind.Q2.value and label.tool_events:
        events = "; ".join(e.replace("`", "'")[:120] for e in label.tool_events[-3:])
        text += f"<br>tools: `{events}`"
    return text


def short_id(note_id: str) -> str:
    folder, _, filename = note_id.partition("/")
    home = str(Path.home()).replace("/", "-")
    tag = folder.removeprefix(home).strip("-") or "home"
    return f"{tag}:{filename.rsplit('/', 1)[-1]}"


def write_report(rows: list[dict], labels: list[Label], path: Path, notes: list[str]) -> None:
    labels_by_id = {l.id: l for l in labels}
    grid_rows = [r for r in rows if r["retriever"] != Retriever.LLM_SELECT.value]
    llm_rows = [r for r in rows if r["retriever"] == Retriever.LLM_SELECT.value]
    out: list[str] = ["# Memory retrieval evaluation", ""]
    out += notes + [""]

    out += label_quality_lines()
    out += ["## Label sets", ""]
    counts = group(labels_for_counts(labels), "set", "split")
    sets = sorted({s for s, _ in counts})
    out.append(table(
        ["set", "train", "test", "no-answer rows"],
        [[s, len(counts.get((s, "train"), [])), len(counts.get((s, "test"), [])),
          sum(1 for l in labels if l.set == s and not l.relevant)] for s in sets],
    ))
    out.append("")

    def ranking(set_name: str, split: str | None, limit: int = 12) -> tuple[list[tuple], list[str]]:
        selected = [r for r in grid_rows if r["set"] == set_name and (split is None or r["split"] == split)]
        summaries = [(config, Summary.of(items)) for (config,), items in group(selected, "config").items()]
        summaries = [s for s in summaries if s[1].n]
        summaries.sort(key=lambda item: (-item[1].recall3, -item[1].mrr, item[0]))
        lines = [table(["config", "n", "recall@3", "recall@5", "MRR"],
                       [[c, s.n, fmt(s.recall3), fmt(s.recall5), fmt(s.mrr)] for c, s in summaries[:limit]])]
        return summaries, lines

    best: dict[str, str] = {}
    for set_name, split, title in [
        ("missed_recall", "test", "Missed recall, test split (last 30 days)"),
        ("missed_recall", "train", "Missed recall, train split"),
        ("paraphrase", None, "Paraphrase, all notes"),
        ("hand", None, "Hand set"),
    ]:
        summaries, lines = ranking(set_name, split)
        if not summaries:
            continue
        best[f"{set_name}/{split}"] = summaries[0][0]
        out += [f"## {title}: top configs by recall@3", ""] + lines + [""]
        baseline = [s for s in summaries if s[0].startswith("r0/")]
        if baseline:
            b = baseline[0]
            out.append(f"Best R0 (baseline representation): `{b[0]}` recall@3 {fmt(b[1].recall3)}, "
                       f"MRR {fmt(b[1].mrr)}; best overall `{summaries[0][0]}` recall@3 "
                       f"{fmt(summaries[0][1].recall3)}, MRR {fmt(summaries[0][1].mrr)}.")
            out.append("")

    out += ["## Retriever x representation (missed recall test, Q2 / paraphrase, Q1)", ""]
    body = []
    for (rep, retriever, model), items in sorted(group(grid_rows, "representation", "retriever", "model").items()):
        mr = Summary.of([r for r in items if r["set"] == "missed_recall" and r["split"] == "test" and r["cue_kind"] == "Q2"])
        pp = Summary.of([r for r in items if r["set"] == "paraphrase" and r["cue_kind"] == "Q1"])
        body.append([rep, retriever, model, fmt(mr.recall3), fmt(mr.mrr), fmt(pp.recall3), fmt(pp.mrr)])
    out.append(table(["rep", "retriever", "model", "MR r@3", "MR MRR", "para r@3", "para MRR"], body))
    out.append("")

    out += ["## Q1 vs Q2 (missed recall test, recall@3)", ""]
    body = []
    mr_test = [r for r in grid_rows if r["set"] == "missed_recall" and r["split"] == "test"]
    by_base = group(mr_test, "representation", "retriever", "model", "cue_kind")
    for (rep, retriever, model) in sorted({k[:3] for k in by_base}):
        q1 = Summary.of(by_base.get((rep, retriever, model, "Q1"), []))
        q2 = Summary.of(by_base.get((rep, retriever, model, "Q2"), []))
        body.append([f"{rep}/{retriever}/{model}", fmt(q1.recall3), fmt(q2.recall3),
                     fmt(q2.recall3 - q1.recall3)])
    out.append(table(["config", "Q1", "Q2", "Q2 - Q1"], body))
    out.append("")

    best_mr = best.get("missed_recall/test")
    if best_mr:
        out += [f"## Per folder, `{best_mr}`", ""]
        body = []
        items = [r for r in grid_rows if r["config"] == best_mr]
        for set_name in ("missed_recall", "paraphrase", "hand"):
            per_folder: dict[str, list[dict]] = defaultdict(list)
            for r in items:
                if r["set"] == set_name:
                    for folder in {folder_of(n) for n in r["relevant"]}:
                        per_folder[folder].append(r)
            for folder, folder_rows in sorted(per_folder.items()):
                s = Summary.of(folder_rows)
                body.append([set_name, folder, s.n, fmt(s.recall3), fmt(s.recall5), fmt(s.mrr)])
        out.append(table(["set", "folder", "n", "recall@3", "recall@5", "MRR"], body))
        out.append("")

    out += ["## False injection", "",
            f"Threshold per config: the score that keeps {INJECTION_KEEP_FRACTION:.0%} of correct "
            "top-1 hits on train positives. Injection = top-1 score at or above it. `ack` rows are "
            "short acknowledgements (\"continue\", \"do it\") mined from transcripts, a proxy for "
            "no-answer cues; `hand` rows with relevant: [] are the real measure once filled.", ""]
    limits = thresholds(grid_rows + llm_rows)
    body = []
    shortlist = sorted({v for v in best.values()} | {
        c for c in limits if c.endswith("/Q1") and ("/entity/" in c or "/bm25/" in c or "/hybrid/" in c)
        and c.startswith(("r1/", "r2/"))
    } | {c for c in limits if "llm_select" in c})
    for config in shortlist:
        items = [r for r in rows if r["config"] == config]
        empty = [r for r in items if not r["relevant"]]
        positive = [r for r in items if r["relevant"] and r["set"] == "missed_recall"]
        limit = limits.get(config)
        if "llm_select" in config:
            fi = [bool(r["got"]) for r in empty]
            pos = [bool(r["got"]) for r in positive]
            limit_text = "any pick"
        else:
            fi = [injects(r["scores"], limit) for r in empty]
            pos = [injects(r["scores"], limit) for r in positive]
            limit_text = "none (rank-based or no correct hits)" if limit is None else f"{limit:.4f}"
        body.append([config, limit_text, f"{sum(fi)}/{len(fi)}" if fi else "-",
                     f"{sum(pos)}/{len(pos)}" if pos else "-"])
    out.append(table(["config", "threshold", "no-answer cues injected", "missed-recall cues injected"], body))
    out.append("")

    out += ["## Latency per query (ms)", "",
            "Wall time of one search() call, after a warm-up query per config. VECTOR and HYBRID "
            "include embedding the cue.", ""]
    body = [[k, f"{p50:.1f}", f"{p95:.1f}", n] for k, (p50, p95, n) in latency_stats(rows).items()]
    out.append(table(["retriever/model", "p50", "p95", "queries"], body))
    out.append("")

    if llm_rows:
        sample_ids = {r["label_id"] for r in llm_rows}
        out += ["## LLM_SELECT on a sample", "",
                f"LLM_SELECT (Haiku over the R0 manifest) ran on {len(sample_ids)} cues only, "
                "sampled evenly across label sets with a fixed seed; other configs are scored on "
                "the same cues here for comparison.", ""]
        compare = sorted({c for c in best.values()} | {r["config"] for r in llm_rows})
        body = []
        for config in compare:
            items = [r for r in rows if r["config"] == config and r["label_id"] in sample_ids]
            for set_name in sorted({r["set"] for r in items}):
                s = Summary.of([r for r in items if r["set"] == set_name])
                if s.n:
                    body.append([config, set_name, s.n, fmt(s.recall3), fmt(s.mrr)])
        out.append(table(["config", "set", "n", "recall@3", "MRR"], body))
        out.append("")

    if best_mr:
        out += [f"## Failure examples, `{best_mr}`", ""]
        misses = [r for r in grid_rows if r["config"] == best_mr and r["set"] == "missed_recall"
                  and r["split"] == "test" and (r["rank"] is None or r["rank"] > 3)]
        rng = random.Random(3)
        for r in rng.sample(misses, min(6, len(misses))):
            out.append(f"- {label_text(labels_by_id, r['label_id'], r['cue_kind'])}<br>"
                       f"expected: {', '.join(short_id(n) for n in r['relevant'])}<br>"
                       f"got: {', '.join(short_id(n) for n in r['got'][:3]) or '(nothing)'}"
                       f" (rank of first relevant: {r['rank'] or '>10'})")
        out.append("")
    best_pp = best.get("paraphrase/None")
    if best_pp:
        out += [f"## Paraphrase failure examples, `{best_pp}`", ""]
        misses = [r for r in grid_rows if r["config"] == best_pp and r["set"] == "paraphrase"
                  and (r["rank"] is None or r["rank"] > 3)]
        rng = random.Random(4)
        for r in rng.sample(misses, min(5, len(misses))):
            out.append(f"- {label_text(labels_by_id, r['label_id'], 'Q1')}<br>"
                       f"expected: {', '.join(short_id(n) for n in r['relevant'])}<br>"
                       f"got: {', '.join(short_id(n) for n in r['got'][:3]) or '(nothing)'}"
                       f" (rank: {r['rank'] or '>10'})")
        out.append("")

    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def label_quality_lines(labels_dir: Path = LABELS_DIR) -> list[str]:
    """Facts about how the mined labels were made that bound how far to trust them."""
    lines = ["## Label caveats", ""]
    missed = labels_dir / "missed_recall.jsonl"
    if missed.exists():
        rows = [json.loads(l) for l in missed.read_text().splitlines() if l.strip()]
        tool = sum(1 for r in rows if r.get("mention") == "tool")
        multi = sum(1 for r in rows if len(r["relevant"]) > 1)
        notes = {n for r in rows for n in r["relevant"]}
        lines.append(
            f"- missed_recall: {tool}/{len(rows)} cues were mined from a mention in a tool call "
            "after the prompt, not in the prompt itself, so Q1 often carries no entity at all; "
            f"{multi} cues have more than one relevant note; {len(notes)} distinct notes are "
            "covered. Labels are entity co-occurrence, not judged relevance: some are noise.")
    paraphrase = labels_dir / "paraphrase.jsonl"
    if paraphrase.exists():
        rows = [json.loads(l) for l in paraphrase.read_text().splitlines() if l.strip()]
        leaks = sum(1 for r in rows if r.get("leaks_entity"))
        lines.append(
            f"- paraphrase: written by Haiku from the note itself, so wording overlaps the note "
            f"and BM25 does well; {leaks}/{len(rows)} queries still contain one of the note's "
            "entities. The split is by note creation date.")
    lines.append("")
    return lines


def labels_for_counts(labels: list[Label]) -> list[dict]:
    return [{"set": l.set, "split": l.split} for l in labels]


def build_notes(index_path: Path, grid: str, configs: int, llm_count: int) -> list[str]:
    notes = [f"Grid `{grid}`: {configs} configs over every label, plus LLM_SELECT on "
             f"{llm_count} sampled cues (x Q1/Q2). recall@k = relevant notes in the top k over "
             "min(relevant, k); MRR uses the first relevant note in the top 10."]
    try:
        db = sqlite3.connect(index_path)
        info = dict(db.execute("SELECT key, value FROM build_info"))
        db.close()
        shown = {k: v for k, v in info.items() if k != "vocabulary" and len(v) < 300}
        if shown:
            notes.append("Index build_info: " + ", ".join(f"{k}={v}" for k, v in sorted(shown.items())))
    except sqlite3.Error as error:
        notes.append(f"Index build_info unreadable: {error}")
    return notes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", nargs="+", default=list(DEFAULT_SETS))
    parser.add_argument("--grid", choices=["quick", "full"], default="quick")
    parser.add_argument("--llm-sample", type=int, default=LLM_SAMPLE_SIZE)
    parser.add_argument("--report-only", action="store_true",
                        help="rewrite REPORT.md from the existing results.jsonl")
    args = parser.parse_args(argv)

    labels = load_labels(args.sets)
    if not labels:
        sys.exit("no labels found")
    results_path = RESULTS_DIR / "results.jsonl"
    if args.report_only:
        rows = [json.loads(line) for line in results_path.read_text().splitlines() if line]
        configs = {r["config"] for r in rows if r["retriever"] != Retriever.LLM_SELECT.value}
        llm_count = len({r["label_id"] for r in rows if r["retriever"] == Retriever.LLM_SELECT.value})
        write_report(rows, labels, RESULTS_DIR / "REPORT.md",
                     build_notes(INDEX_PATH, args.grid, len(configs), llm_count))
        return

    import torch

    torch.set_num_threads(TORCH_THREADS)
    from ccmem.search import search

    configs = build_grid(args.grid, index_has_summaries())
    llm_labels = llm_sample(labels, args.llm_sample) if args.llm_sample else []
    print(f"{len(labels)} labels, {len(configs)} configs, {len(llm_labels)} LLM_SELECT cues",
          file=sys.stderr)
    rows = run_grid(configs, labels, llm_labels, search)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    write_report(rows, labels, RESULTS_DIR / "REPORT.md",
                 build_notes(INDEX_PATH, args.grid, len(configs), len(llm_labels)))
    print(f"wrote {RESULTS_DIR / 'results.jsonl'} and {RESULTS_DIR / 'REPORT.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
