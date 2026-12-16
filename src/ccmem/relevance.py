"""One relevance score per pasteable unit: the estimated probability that it helps with
the prompt.

A unit is what the hook pastes whole: a memory note's card, or one item of a session
summary. Its signals are turned into a handful of named features and combined by a
logistic model whose weights live in relevance_weights.json, fitted on the recall-quality
experiment's hand-labelled cues (experiments/recall_quality/fit_relevance.py). There are
two models: one for when the meaning search ran, and one for keywords and names alone, used
when the meaning service is down.

The usefulness feature (ccmem.usefulness, as log-odds) is not fitted: the labelled cues
carry no usefulness evidence, so its weight is set by hand in the weights file.

This module loads only the standard library, so the hook can use it.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path

from ccmem.meaning import item_key

WEIGHTS_PATH = Path(__file__).with_name("relevance_weights.json")
WEIGHTS_ENV = "CCM_RELEVANCE_WEIGHTS"
"""Path of another weights file, used in place of WEIGHTS_PATH when set."""
SIMILARITY_CENTRE = 0.65
SIMILARITY_SCALE = 0.05
"""A similarity feature is (similarity - SIMILARITY_CENTRE) / SIMILARITY_SCALE."""
KEYWORD_CAP = 6.0
NAMES_CAP = 3
ITEM_UNIT_MARK = "#item:"


class UnitKind(StrEnum):
    RULE = "rule"
    REFERENCE = "reference"
    STATE = "state"
    NO_CARD = "no card"
    FACT = "fact"
    DECISION = "decision"
    CORRECTION = "correction"
    DEAD_END = "dead end"
    OPEN_THREAD = "open thread"

    @property
    def is_item(self) -> bool:
        return self in ITEM_KINDS


ITEM_KINDS = frozenset({UnitKind.FACT, UnitKind.DECISION, UnitKind.CORRECTION,
                        UnitKind.DEAD_END, UnitKind.OPEN_THREAD})
KIND_FEATURES = {
    UnitKind.RULE: "kind_rule",
    UnitKind.REFERENCE: "kind_reference",
    UnitKind.NO_CARD: "kind_no_card",
    UnitKind.FACT: "item_fact",
    UnitKind.DECISION: "item_decision",
    UnitKind.CORRECTION: "item_correction",
    UnitKind.DEAD_END: "item_dead_end",
    UnitKind.OPEN_THREAD: "item_open_thread",
}
"""A note with a state card has no kind feature: it is the base the others differ from."""
MEANING_FEATURES = ("unit_similarity", "document_similarity")
LEXICAL_FEATURES = ("keyword_strength", "cue_keyword_strength", "name_in_prompt",
                    "name_in_tools_only", "names_matched", "item_names_match",
                    "item_shared_words", "age")
TOOL_SENSITIVE_FEATURES = ("cue_keyword_strength", "names_matched")
"""Lexical features that unrelated tool calls move; the meaning model leaves them out."""
FEATURES_WITH_MEANING = (*MEANING_FEATURES, "item_gap", "item_rank",
                         *(f for f in LEXICAL_FEATURES if f not in TOOL_SENSITIVE_FEATURES),
                         "document_items", *KIND_FEATURES.values())
FEATURES_WITHOUT_MEANING = (*LEXICAL_FEATURES, "document_items", *KIND_FEATURES.values())
USEFULNESS_FEATURE = "usefulness"


def item_unit_id(session_id: str, item_line: str) -> str:
    """The unit id of a session-summary item: stable while the item's text is."""
    return f"episodes/{session_id}{ITEM_UNIT_MARK}{item_key(item_line)}"


def is_item_unit(unit_id: str) -> bool:
    return ITEM_UNIT_MARK in unit_id


@dataclass(frozen=True)
class Signals:
    """What is known about one unit for one prompt."""

    kind: UnitKind
    keyword_strength: float
    """BM25 score per word of the typed prompt, from the keyword search of the prompt."""
    cue_keyword_strength: float
    """BM25 score per word over the prompt and the last tool calls."""
    name_in_prompt: bool
    """A strong name match (ticket, PR, host, site) in the typed prompt."""
    name_in_tools_only: bool
    """A strong name match only once the tool calls are added."""
    names_matched: int
    """Matched names (tickets, PRs, paths, identifiers; not people) over the prompt and
    tool calls."""
    item_names_match: bool
    """A summary item that itself names a matched ticket, PR or name."""
    item_shared_words: float
    """Share of the typed prompt's words that a summary item contains; 0 for a note."""
    age_days: float
    unit_similarity: float | None = None
    """Meaning similarity of the unit itself (a note's card, a summary item); None when the
    meaning search did not return it."""
    document_similarity: float | None = None
    best_item_similarity: float | None = None
    """For a summary item, the similarity of the closest item of its document."""
    item_rank: int | None = None
    """For a summary item, how many items of its document are closer in meaning; None when
    the meaning search did not return its document, which counts as last."""
    document_items: int = 0
    """For a summary item, how many items its document has; 0 for a note."""
    usefulness: float = 0.0
    """Log-odds of the unit's usefulness record; 0 is neutral."""


def similarity_feature(similarity: float) -> float:
    return (similarity - SIMILARITY_CENTRE) / SIMILARITY_SCALE


def features(signals: Signals, with_meaning: bool, similarity_floor: float) -> dict[str, float]:
    """Named feature values. A similarity the meaning search did not return counts as
    similarity_floor, the lowest similarity it did return."""
    values: dict[str, float] = {}
    if with_meaning:
        document = (signals.document_similarity if signals.document_similarity is not None
                    else similarity_floor)
        unit = signals.unit_similarity if signals.unit_similarity is not None else document
        values["unit_similarity"] = similarity_feature(unit)
        values["document_similarity"] = similarity_feature(document)
        values["item_gap"] = (
            (signals.best_item_similarity - signals.unit_similarity) / SIMILARITY_SCALE
            if signals.kind.is_item and signals.unit_similarity is not None
            and signals.best_item_similarity is not None else 0.0)
        rank = signals.item_rank if signals.item_rank is not None else signals.document_items
        values["item_rank"] = math.log1p(rank) if signals.kind.is_item else 0.0
    values["keyword_strength"] = min(signals.keyword_strength, KEYWORD_CAP) / 2
    values["cue_keyword_strength"] = min(signals.cue_keyword_strength, KEYWORD_CAP) / 2
    values["name_in_prompt"] = float(signals.name_in_prompt)
    values["name_in_tools_only"] = float(signals.name_in_tools_only)
    values["names_matched"] = float(min(signals.names_matched, NAMES_CAP))
    values["item_names_match"] = float(signals.item_names_match)
    values["item_shared_words"] = signals.item_shared_words
    values["age"] = math.log1p(max(signals.age_days, 0.0))
    values["document_items"] = math.log1p(signals.document_items)
    for kind, name in KIND_FEATURES.items():
        values[name] = float(signals.kind is kind)
    return values


@dataclass(frozen=True)
class LogisticModel:
    intercept: float
    weights: dict[str, float]

    def logit(self, values: dict[str, float]) -> float:
        return self.intercept + sum(weight * values.get(name, 0.0)
                                    for name, weight in self.weights.items())


@dataclass(frozen=True)
class RelevanceWeights:
    with_meaning: LogisticModel
    without_meaning: LogisticModel
    usefulness_weight: float
    bar: float
    """Least probability a unit needs to be pasted when the meaning search ran."""
    bar_without_meaning: float
    """Least probability under the keyword-and-name model, used when the service is down."""
    relative: float
    """A unit is dropped when its probability is below this share of the best unit's."""
    ceiling_chars: int
    """Safety ceiling on one event's paste."""
    trained_on: str = ""

    def model(self, with_meaning: bool) -> LogisticModel:
        return self.with_meaning if with_meaning else self.without_meaning

    def bar_for(self, with_meaning: bool) -> float:
        return self.bar if with_meaning else self.bar_without_meaning

    @classmethod
    def from_json(cls, data: dict) -> RelevanceWeights:
        models = data["models"]
        return cls(
            with_meaning=LogisticModel(float(models["with_meaning"]["intercept"]),
                                       dict(models["with_meaning"]["weights"])),
            without_meaning=LogisticModel(float(models["without_meaning"]["intercept"]),
                                          dict(models["without_meaning"]["weights"])),
            usefulness_weight=float(data["usefulness_weight"]), bar=float(data["bar"]),
            bar_without_meaning=float(data["bar_without_meaning"]),
            relative=float(data["relative"]), ceiling_chars=int(data["ceiling_chars"]),
            trained_on=str(data.get("trained_on", "")))

    def to_json(self) -> dict:
        return {"trained_on": self.trained_on, "bar": self.bar,
                "bar_without_meaning": self.bar_without_meaning, "relative": self.relative,
                "ceiling_chars": self.ceiling_chars, "usefulness_weight": self.usefulness_weight,
                "models": {"with_meaning": asdict(self.with_meaning),
                           "without_meaning": asdict(self.without_meaning)}}


@cache
def read_weights(path: Path) -> RelevanceWeights:
    return RelevanceWeights.from_json(json.loads(path.read_text(encoding="utf-8")))


def load_weights() -> RelevanceWeights:
    """The weights in CCM_RELEVANCE_WEIGHTS when set, else in WEIGHTS_PATH."""
    return read_weights(Path(os.environ.get(WEIGHTS_ENV) or WEIGHTS_PATH))


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


@dataclass(frozen=True)
class Score:
    probability: float
    features: dict[str, float]
    contributions: dict[str, float]
    """Each feature's weight times its value, with usefulness as its own entry."""


def score(signals: Signals, weights: RelevanceWeights, with_meaning: bool,
          similarity_floor: float) -> Score:
    model = weights.model(with_meaning)
    values = features(signals, with_meaning, similarity_floor)
    contributions = {name: weight * values.get(name, 0.0)
                     for name, weight in model.weights.items()}
    contributions[USEFULNESS_FEATURE] = weights.usefulness_weight * signals.usefulness
    logit = model.intercept + sum(contributions.values())
    return Score(probability=sigmoid(logit), features=values, contributions=contributions)


def _reason(name: str, contribution: float, signals: Signals) -> str:
    up = contribution > 0
    match name:
        case "unit_similarity":
            value = (signals.unit_similarity if signals.unit_similarity is not None
                     else signals.document_similarity)
            said = f" {value:.2f}" if value is not None else " (not in the meaning top 20)"
            return ("close in meaning" if up else "far in meaning") + said
        case "document_similarity":
            value = signals.document_similarity
            said = f" {value:.2f}" if value is not None else " (not in the meaning top 20)"
            return ("its document is close in meaning" if up
                    else "its document is far in meaning") + said
        case "keyword_strength":
            return (f"shares strong keywords with the prompt ({signals.keyword_strength:.1f} "
                    "per word)" if up else "few shared keywords")
        case "cue_keyword_strength":
            return ("shares keywords with the prompt and tool calls" if up
                    else "few keywords in common with the tool calls")
        case "name_in_prompt":
            return "a ticket, PR or name in the prompt matches"
        case "name_in_tools_only":
            return "a ticket, PR or name matches, but only in tool calls"
        case "names_matched":
            return f"{signals.names_matched} matched names or identifiers"
        case "item_names_match":
            return "the item itself names the matched ticket, PR or name"
        case "item_gap":
            return ("one of the closest items of its session" if up
                    else "other items of its session are closer in meaning")
        case "item_shared_words":
            return (f"the item shares {signals.item_shared_words:.0%} of the prompt's words"
                    if up else "the item shares few of the prompt's words")
        case "item_rank":
            if signals.item_rank is None:
                return "its session is not in the meaning top 20, so the item counts as last"
            if up:
                return "the closest item of its session"
            return (f"{signals.item_rank} item{'s' if signals.item_rank != 1 else ''} of its "
                    "session closer in meaning")
        case "document_items":
            return (f"its session summary has {signals.document_items} items" if not up
                    else f"its session summary has only {signals.document_items} items")
        case "age":
            return f"{signals.age_days:.0f} days old"
        case "usefulness":
            return "helped when pasted before" if up else "ignored or found wrong before"
    return f"a {signals.kind.value} " + ("(counts for it)" if up else "(counts against it)")


def reasons(scored: Score, signals: Signals, limit: int = 3) -> list[str]:
    """The features that moved the probability most, in plain words with their effect on
    the log-odds."""
    ranked = sorted(((name, value) for name, value in scored.contributions.items()
                     if abs(value) >= 0.05), key=lambda entry: -abs(entry[1]))
    return [f"{_reason(name, value, signals)} ({value:+.1f})" for name, value in ranked[:limit]]
