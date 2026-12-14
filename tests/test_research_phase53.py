import json
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import perf_counter
import pytest

pytestmark = pytest.mark.private_replay

from backend.debate_memory import DebateMemory
from backend.debate_models import Synthesis
from backend.research import ResearchCoordinator
from backend.research_documents import DocumentLink, DocumentPassage, ProcessedDocument
from backend.research_models import Evidence, ResearchLimits, ResearchSource


ARCHIVE = Path(__file__).resolve().parents[1] / "reports" / "fas-5.2-live-2026-12-09.json"
DIGEST = "3ee812669617fca468204e255850ab5f9411b82e31d17be152e37fb88a4e1e11"


def archived():
    raw = ARCHIVE.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    data = json.loads(raw)
    result = data["result"]
    coordinator = ResearchCoordinator(None, None, ResearchLimits())
    for item in result["research"]["sources"]:
        doc = item["document"]
        processed = ProcessedDocument(**{
            **doc,
            "passages": tuple(DocumentPassage(**{**p, "headings": tuple(p["headings"])}) for p in doc["passages"]),
            "links": tuple(DocumentLink(**{**link, "headings": tuple(link["headings"])}) for link in doc["links"]),
        }) if doc else None
        coordinator.sources[item["url"]] = ResearchSource(**{**item, "document": processed})
    coordinator.evidence = {
        item["id"]: Evidence(**item) for item in result["research"]["evidence"]
    }
    audit = next(item for item in result["context_audit"] if item["round_id"] == 0)
    visible = {key: coordinator.evidence[key].claim_id for key in audit["evidence_ids"]}
    synthesis = Synthesis.model_validate_json(json.dumps(result["synthesis"]))
    return data["question"], coordinator, visible, synthesis


def test_archived_citation_text_normalizes_but_scope_and_support_stay_separate():
    _, coordinator, visible, synthesis = archived()
    assert coordinator.validate_synthesis(synthesis, visible) == ()
    result = coordinator.assess_synthesis_support(synthesis, visible)
    assert result.preliminary
    assert len(result.citation_matches) == 2
    assert all(item.status == "NORMALIZED_EXACT" for item in result.citation_matches)
    assert all(item.claim_support == "PARTIALLY_SUPPORTS" for item in result.citation_matches)
    assert ":c:" in result.citation_matches[0].original_text
    assert ":c:" not in result.citation_matches[0].visible_text


def test_reference_only_displays_saved_excerpt_and_rejects_wrong_claim():
    _, coordinator, visible, synthesis = archived()
    old = synthesis.source_citations[0]
    reference = old.model_copy(update={"quote": None})
    new = synthesis.model_copy(update={"source_citations": (reference,)})
    assert coordinator.validate_synthesis(new, visible) == ()
    match, = coordinator.assess_synthesis_support(new, visible).citation_matches
    assert match.reference_only and match.status == "EXACT_ORIGINAL"
    assert match.original_text == coordinator.evidence[old.evidence_id].excerpt
    invalid = new.model_copy(update={"source_citations": (reference.model_copy(update={"claim_id": "A11"}),)})
    assert len(coordinator.validate_synthesis(invalid, visible)) == 2


def test_real_quote_does_not_cover_opposite_prose_or_rewritten_number():
    _, coordinator, visible, synthesis = archived()
    item = coordinator.evidence["E1"]
    text = "The engine supports snapshot isolation in version 2.3."
    coordinator.evidence[item.id] = replace(item, claim=text, excerpt=text, claim_support="SUPPORTS")
    source = next(value for value in coordinator.sources.values() if value.id == item.source_id)
    coordinator.sources[source.url] = replace(source, text=text)
    citation = synthesis.source_citations[0].model_copy(update={"quote": None})
    for prose in (
        "The engine does not support snapshot isolation in version 2.3.",
        "The engine supports snapshot isolation in version 2.4.",
    ):
        model = synthesis.model_copy(update={"direct_answer": f"{prose} [S2:A10]", "source_citations": (citation,)})
        assert coordinator.validate_synthesis(model, visible) == ()
        assert "A10" not in coordinator.assess_synthesis_support(model, visible).linked_claims


def test_archived_unrequested_subquestion_is_retrieved_from_existing_documents():
    question, coordinator, _, _ = archived()
    coordinator.sources = {key: val for key, val in coordinator.sources.items() if val.id in ("S2", "S9")}
    assert coordinator.run_round(question, DebateMemory(), (), Decimal("0"), Event(), perf_counter() + 10)
    gaps = [item for item in coordinator.evidence_gaps() if item.central_subquestion]
    assert len(gaps) == 2
    default = next(item for item in gaps if "förvalt" in item.claim)
    assert any("not enabled by default" in coordinator.evidence[key].excerpt.lower() for key in default.evidence_ids)
    assert coordinator.searches == coordinator.documents == 0
    assert coordinator.result().committed_usd == 0
