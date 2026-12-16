from pathlib import Path

import pytest

from ccmem import llm, search as search_module
from ccmem.build import build_index
from ccmem.chunking import chunk_body, estimate_tokens
from ccmem.entities import Entity, EntityExtractor, EntityKind, Vocabulary, path_matches
from ccmem.llm import Summary, Usage
from ccmem.notes import load_corpus, parse_note_text
from ccmem.search import search
from ccmem.types import Cue, EmbeddingModel, Representation, Retriever

FIXTURE_NOTES = {
    "project_cd_iteration.md": """---
name: project-cd-iteration
description: "INV-2427 events-ingestion CD iteration 2, PR #711 in acme-hive"
metadata:
  type: project
  modified: 2026-10-07T23:25:03.400Z
---
Content hashes in `pipelines/scripts/deploy_plan.py` replace commit diffs. The gateway
deploys before the analysers. See [[reference-deploy-gate]].
""",
    "reference_deploy_gate.md": """---
name: reference-deploy-gate
description: merge is not live for acme-app; check the deploy state before claiming done
type: reference
---
A merged pull request is not deployed. Look at the release pipeline environment records.
""",
    "feedback_nz_times.md": """---
name: feedback-nz-times
description: quote times in New Zealand local time, never UTC
metadata:
  type: feedback
---
Write NZDT or NZST times such as 2:08 pm in replies and Teams posts. Never quote UTC.
""",
    "project_heat_pump.md": """---
name: project-heat-pump
description: heat pump control app over ECHONET Lite
metadata:
  type: project
---
A small web app on the home network sets the heat pump temperature and fan speed
through ECHONET Lite at 192.168.111.49. Integer degrees only.
""",
    "project_bunmad.md": """---
name: project-bunmad
description: ergonomics camera calibration queue
metadata:
  type: project
---
BUN-MAD North and South Ergonomics cameras are calibrated. Framing settled with carol.
Hosts: updates.acme.com.
""",
}


def fake_summariser(texts: dict[str, str]) -> tuple[dict[str, Summary], dict[str, str], Usage]:
    summaries = {
        note_id: Summary(summary=text.split("\n", 2)[1], entities=[], kind="state")
        for note_id, text in texts.items()
    }
    return summaries, {}, Usage()


@pytest.fixture(scope="module")
def fixture_index(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("corpus")
    folder = "-proj/memory"
    (root / folder).mkdir(parents=True)
    for filename, text in FIXTURE_NOTES.items():
        (root / folder / filename).write_text(text)
    (root / folder / "MEMORY.md").write_text("# index\n")
    notes, failures = load_corpus(root, (folder,))
    assert not failures
    out = tmp_path_factory.mktemp("index") / "index.sqlite"
    report = build_index(notes, out, [EmbeddingModel.BGE_SMALL], summariser=fake_summariser)
    assert report.notes == 5
    assert report.resolved_links == 1
    search_module.open_index(out)
    return out


def test_parse_frontmatter_body_and_links():
    note = parse_note_text(FIXTURE_NOTES["project_cd_iteration.md"], "f/memory",
                           Path("/x/f/memory/project_cd_iteration.md"))
    assert note.id == "f/memory/project_cd_iteration.md"
    assert note.name == "project-cd-iteration"
    assert note.kind == "project"
    assert note.as_of.startswith("2026-10-07")
    assert note.links == ("reference-deploy-gate",)
    assert note.body.startswith("Content hashes")


def test_parse_top_level_type_and_invalid_yaml():
    text = '---\nname: x\ndescription: "a" means b: c\ntype: feedback\n---\nbody\n'
    note = parse_note_text(text, "f", Path("/f/x.md"))
    assert note.kind == "feedback"
    assert note.description.startswith('"a" means b')


def test_parse_without_frontmatter_uses_filename_and_heading():
    note = parse_note_text("# Errands Details\n\nbus\n", "f", Path("/f/errands.md"))
    assert note.name == "errands"
    assert note.description == "Errands Details"


def test_entity_extraction_normalises():
    extractor = EntityExtractor(Vocabulary.learn(["BUN-MAD and BUN-MAD", "acme_orders_api x2 acme-orders-api"]))
    found = extractor.extract(
        "inv-2427: see acme-hive PR #711, ~/src/worktrees/x/deploy_plan.py on "
        "updates.acme.com at BUN-MAD with Bob; also acme_orders_api"
    )
    assert Entity(EntityKind.TICKET, "INV-2427") in found
    assert Entity(EntityKind.PR, "#711") in found
    assert Entity(EntityKind.PR, "acme-hive#711") in found
    assert Entity(EntityKind.REPO, "acme-hive") in found
    assert Entity(EntityKind.REPO, "acme-orders-api") in found
    assert Entity(EntityKind.PATH, "~/src/worktrees/x/deploy_plan.py") in found
    assert Entity(EntityKind.FILE, "deploy_plan.py") in found
    assert Entity(EntityKind.HOST, "updates.acme.com") in found
    assert Entity(EntityKind.SITE, "BUN-MAD") in found
    assert Entity(EntityKind.PERSON, "bob") in found


def test_entity_extraction_skips_markdown_headings_and_colours():
    found = EntityExtractor().extract("## 2026 notes\ncolour #ff00aa and issue #12ab")
    assert not [e for e in found if e.kind == EntityKind.PR]


def test_path_matching_by_prefix_or_suffix():
    assert path_matches("/home/vscode/src/hive/pipelines/scripts/deploy_plan.py".replace("/home/vscode", "~"),
                        "pipelines/scripts/deploy_plan.py")
    assert path_matches("~/src/worktrees/inv-1/a.py", "~/src/worktrees/inv-1")
    assert not path_matches("~/a", "~/b")


def test_chunking_respects_headings_and_size():
    body = "# Top\n\nintro\n\n## Part A\n\n" + ("word " * 500) + "\n\n## Part B\n\nshort tail\n"
    chunks = chunk_body(body)
    assert chunks[0].text.startswith("Top\nintro")
    assert all(estimate_tokens(c.text) <= 320 for c in chunks)
    assert chunks[-1].text == "Top > Part B\nshort tail"
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def _top(cue: Cue, retriever: Retriever, representation=Representation.R1_BODY,
         model: EmbeddingModel | None = EmbeddingModel.BGE_SMALL) -> str:
    hits = search(cue, retriever, representation, model, k=3)
    assert hits, f"{retriever} returned nothing"
    return Path(hits[0].note_id).name


def test_entity_retriever(fixture_index):
    assert _top(Cue("what is the state of inv-2427?"), Retriever.ENTITY) == "project_cd_iteration.md"
    assert _top(Cue("calibrate cameras", ["Bash: ssh BUN-MAD"]), Retriever.ENTITY) == "project_bunmad.md"


def test_entity_retriever_matches_paths_by_suffix(fixture_index):
    cue = Cue("fix this", ["Edit /home/vscode/src/acme-hive/pipelines/scripts/deploy_plan.py"])
    assert _top(cue, Retriever.ENTITY) == "project_cd_iteration.md"


@pytest.mark.parametrize("representation", list(Representation))
def test_bm25_retriever(fixture_index, representation):
    cue = Cue("set the heat pump temperature")
    assert _top(cue, Retriever.BM25, representation) == "project_heat_pump.md"


@pytest.mark.parametrize("representation", list(Representation))
def test_vector_retriever(fixture_index, representation):
    cue = Cue("what timezone should I use when I write a time in a message?")
    assert _top(cue, Retriever.VECTOR, representation) == "feedback_nz_times.md"


def test_hybrid_puts_entity_hit_first(fixture_index):
    cue = Cue("heat pump settings and PR #711")
    hits = search(cue, Retriever.HYBRID, Representation.R1_BODY, EmbeddingModel.BGE_SMALL)
    assert Path(hits[0].note_id).name == "project_cd_iteration.md"
    assert Path(hits[1].note_id).name == "project_heat_pump.md"


def test_hybrid_graph_pulls_in_linked_note(fixture_index):
    cue = Cue("INV-2427")
    hits = search(cue, Retriever.HYBRID_GRAPH, Representation.R1_BODY, EmbeddingModel.BGE_SMALL)
    names = [Path(h.note_id).name for h in hits[:2]]
    assert names == ["project_cd_iteration.md", "reference_deploy_gate.md"]


def test_vector_needs_model(fixture_index):
    with pytest.raises(ValueError):
        search(Cue("x"), Retriever.VECTOR, Representation.R1_BODY, None)


def test_llm_select_maps_filenames(fixture_index, monkeypatch):
    seen = {}

    def fake_select(cue_text: str, manifest: str) -> list[str]:
        seen["manifest"] = manifest
        return ["-proj/memory/project_heat_pump.md", "not-a-note.md"]

    monkeypatch.setattr(llm, "select_memories", fake_select)
    hits = search(Cue("heat pump"), Retriever.LLM_SELECT, Representation.R0_NAME_DESCRIPTION, None)
    assert [Path(h.note_id).name for h in hits] == ["project_heat_pump.md"]
    assert "heat pump control app over ECHONET Lite" in seen["manifest"]


def test_cue_is_redacted_before_search(fixture_index, monkeypatch):
    seen = {}

    def fake_select(cue_text: str, manifest: str) -> list[str]:
        seen["cue"] = cue_text
        return []

    monkeypatch.setattr(llm, "select_memories", fake_select)
    secret = "sk-ant-api03-" + "a1b2c3d4e5" * 5
    search(Cue(f"token {secret}"), Retriever.LLM_SELECT, Representation.R0_NAME_DESCRIPTION, None)
    assert secret not in seen["cue"]
    assert "[REDACTED:" in seen["cue"]
