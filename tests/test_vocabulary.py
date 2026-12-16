from pathlib import Path

import pytest

from ccmem.entities import EntityExtractor, EntityKind, Vocabulary
from ccmem.vocabulary import LocalVocabulary, VocabularyError, load_vocabulary, parse_vocabulary

EXAMPLE = Path(__file__).resolve().parents[1] / "vocabulary.example.toml"


def test_a_missing_vocabulary_file_is_an_empty_vocabulary(tmp_path: Path):
    vocabulary = load_vocabulary(tmp_path / "vocabulary.toml")
    assert vocabulary == LocalVocabulary()
    assert vocabulary.user_label == "the user"
    assert vocabulary.transcript_label == "USER"
    assert vocabulary.reader_possessive == "your"


def test_the_example_vocabulary_parses():
    vocabulary = load_vocabulary(EXAMPLE)
    assert vocabulary.user_name == "alice"
    assert vocabulary.ticket_prefixes == ("ACME",)
    assert vocabulary.transcript_label == "ALICE"


@pytest.mark.parametrize("text, problem", [
    ("people = [", "does not parse"),
    ('colour = "blue"', "unknown keys: colour"),
    ('people = "bob"', "people must be a list"),
    ("user_name = 3", "user_name must be"),
])
def test_a_malformed_vocabulary_fails_loudly(text: str, problem: str):
    with pytest.raises(VocabularyError, match=problem):
        parse_vocabulary(text, "vocabulary.toml")


def test_an_extractor_without_repos_or_sites_finds_no_empty_names():
    found = EntityExtractor(Vocabulary(repos=set(), sites=set())).extract("plain words here")
    assert not any(e.value == "" for e in found)
    assert not any(e.kind in (EntityKind.REPO, EntityKind.SITE) for e in found)
