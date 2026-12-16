"""Run background jobs as detached processes. Keep every test's activity log, cards, card cache, meaning vectors, redaction key and
usefulness record out of the real state, data and config folders, point the meaning-service socket at a path where nothing listens,
put a `claude` that always fails first on PATH, so no test reaches a model or the real
service, and score units with fixed test weights rather than the fitted ones."""

import json
import os
import stat
import tempfile
from pathlib import Path

import pytest

os.environ["CCM_VOCABULARY"] = str(Path(__file__).with_name("vocabulary.toml"))
os.environ["TZ"] = "Pacific/Auckland"
"""Every test, and every ccmem process a test starts, reads the fictional test vocabulary."""

from ccmem import (
    activity,
    cards,
    hook,
    jobs,
    meaning,
    outcomes,
    redact,
    relevance,
    restated,
    usefulness,
)
from ccmem.relevance import LogisticModel, RelevanceWeights

TEST_WEIGHTS = RelevanceWeights(
    with_meaning=LogisticModel(intercept=-4.0, weights={
        "unit_similarity": 1.0, "document_similarity": 0.5, "name_in_prompt": 4.0,
        "name_in_tools_only": 5.0, "keyword_strength": 1.0, "item_names_match": 1.0}),
    without_meaning=LogisticModel(intercept=-4.0, weights={
        "name_in_prompt": 5.0, "name_in_tools_only": 5.0, "keyword_strength": 1.0,
        "item_names_match": 1.0}),
    usefulness_weight=1.0, bar=0.3, bar_without_meaning=0.3, relative=0.5,
    ceiling_chars=4000, trained_on="tests")
"""Weights the tests reason about: a strong name match in the prompt or the tool calls
pastes, a meaning similarity of 0.81 pastes on its own, 0.72 does not."""


@pytest.fixture(autouse=True)
def private_activity_log(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(activity, "ACTIVITY_LOG",
                        tmp_path_factory.mktemp("state") / "activity.jsonl")


@pytest.fixture(autouse=True)
def private_cards(tmp_path_factory, monkeypatch):
    data = tmp_path_factory.mktemp("data")
    monkeypatch.setattr(cards, "CARDS_DIR", data / "cards")
    monkeypatch.setattr(cards, "CARD_CACHE", data / "cache" / "cards")
    monkeypatch.setattr(hook, "CARDS_DIR", data / "cards")


@pytest.fixture(autouse=True)
def private_hmac_key(tmp_path_factory, monkeypatch):
    """A redaction key of the test's own, so no test reads or creates the real one."""
    monkeypatch.setenv(redact.KEY_FILE_ENV, str(tmp_path_factory.mktemp("key") / "hmac.key"))


@pytest.fixture(autouse=True)
def private_vectors(tmp_path_factory, monkeypatch):
    """No meaning vectors unless a test writes them, so paste-time near-copy checks never
    read the real store."""
    monkeypatch.setattr(hook, "VECTORS_PATH",
                        tmp_path_factory.mktemp("vectors") / "meaning-vectors.sqlite")


@pytest.fixture(autouse=True)
def private_restatements(tmp_path_factory, monkeypatch):
    """No item is found to restate a note unless a test stores it."""
    data = tmp_path_factory.mktemp("restated")
    monkeypatch.setattr(restated, "RESTATED_PATH", data / "restated.sqlite")
    monkeypatch.setattr(restated, "RESTATED_CACHE", data / "cache")
    monkeypatch.setattr(hook, "RESTATED_PATH", data / "restated.sqlite")


@pytest.fixture(autouse=True)
def detached_jobs(tmp_path_factory, monkeypatch):
    """Jobs run as detached processes, not systemd units, and queue their requests in a
    state folder of the test's own; hooks run as subprocesses inherit the runner."""
    monkeypatch.setenv(jobs.RUNNER_ENV, jobs.Runner.DETACHED.value)
    monkeypatch.setattr(jobs, "STATE_DIR", tmp_path_factory.mktemp("jobs-state"))


@pytest.fixture(autouse=True)
def no_model(tmp_path_factory, monkeypatch):
    bin_dir = tmp_path_factory.mktemp("bin")
    fake = bin_dir / "claude"
    fake.write_text("#!/bin/sh\necho 'no model in tests' >&2\nexit 1\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


@pytest.fixture(autouse=True)
def no_meaning_service(monkeypatch):
    """A short private socket path (unix socket paths are limited to about 100 bytes) with
    no service behind it; tests that want a service start a fake one there."""
    folder = tempfile.mkdtemp(prefix="msc-")
    monkeypatch.setenv(meaning.SOCKET_ENV, os.path.join(folder, "m.sock"))
    yield
    for name in os.listdir(folder):
        os.unlink(os.path.join(folder, name))
    os.rmdir(folder)


@pytest.fixture(autouse=True)
def private_usefulness(tmp_path_factory, monkeypatch):
    store = tmp_path_factory.mktemp("usefulness") / "usefulness.sqlite"
    monkeypatch.setenv("CCM_USEFULNESS", str(store))
    monkeypatch.setattr(usefulness, "USEFULNESS_PATH", store)
    monkeypatch.setattr(outcomes, "USEFULNESS_PATH", store)
    monkeypatch.setattr(outcomes, "OUTCOME_CACHE", store.parent / "cache")
    return store


@pytest.fixture(autouse=True)
def test_weights(tmp_path_factory, monkeypatch):
    """TEST_WEIGHTS for recall in the test process and in hook subprocesses."""
    path = tmp_path_factory.mktemp("weights") / "weights.json"
    path.write_text(json.dumps(TEST_WEIGHTS.to_json()))
    monkeypatch.setenv(relevance.WEIGHTS_ENV, str(path))
    return TEST_WEIGHTS
