import json
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import perf_counter

from backend.debate_memory import DebateMemory
from backend.debate_models import Synthesis
from backend.research import ResearchCoordinator, _literal_assertion
from backend.research_documents import DocumentLink, process_text
from backend.research_intent import analyze_intent
from backend.research_models import ResearchLimits, ResearchNeed, ResearchSource, SourceCitation
from backend.research_provider import FetchedDocument, SearchHit, SearchResponse
from backend.research_quality import assess_source
from backend.research_retrieval import retrieve
from test_debate import SYNTHESIS
from test_debate_context import Round, turn
import pytest

pytestmark = pytest.mark.private_replay


ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "fas-5-live-2026-12-04.json": "696bc7243cb6c5e34d43ef73fefb7ceea93ea9b68eb8f4ce5530bd4f9c9e6f44",
    "fas-5.1-live-2026-12-06.json": "e088faa59d2371b01d2b1614038031f08a43188d40e76eb8898bcba04d41822c",
}


def test_both_saved_sessions_replay_with_fetched_text_and_original_scope():
    for name, digest in ARCHIVES.items():
        raw = (ROOT / "reports" / name).read_bytes()
        assert sha256(raw).hexdigest() == digest
        data = json.loads(raw)
        question = data["question"]
        intent = analyze_intent(question)
        research = data["result"]["research"]
        expected = 0
        archived_default = []
        for obj in research["sources"]:
            source = ResearchSource(**obj)
            if source.text:
                expected += 1
            for entry in research["requests"]:
                claim = entry["need"]["claim"]
                query = entry["need"]["query"]
                coarse = assess_source(source, claim, query, intent)
                result = retrieve(source, question, claim, query, intent, coarse)
                if "3.15.2" in (source.title or ""):
                    assert not result.selected
                assert all(item.passage.text in source.text for item in result.selected)
                assert not any("Table of Contents" in item.passage.text for item in result.selected)
                if name.startswith("fas-5.1") and source.id == "S1" and entry["id"] == "R1":
                    archived_default = [item for item in result.selected if "defaults to Py_MOD_GIL_USED" in item.passage.text]
        assert expected == (5 if name.startswith("fas-5.1") else 4)
        if name.startswith("fas-5.1"):
            assert archived_default
            assert any(item.scope_confirmed for item in archived_default)


class Fixture:
    root = "https://docs.example.org/guide/current"
    previous = "https://docs.example.org/guide/5.2"

    def __init__(self):
        self.visited = []
        self.searches = 0

    def quote_search(self, query, limit):
        return Decimal("0.004")

    def search(self, query, limit, timeout):
        self.searches += 1
        return SearchResponse((SearchHit(self.root, source_type="official_docs"),), None)

    def quote_fetch(self, url):
        return Decimal(0)

    def fetch_bounded(self, url, timeout, max_bytes):
        self.visited.append((url, max_bytes))
        title = "WidgetKit 6.0" if url == self.root else "WidgetKit 5.2"
        text = f"{title} enables snapshot isolation by default."
        document = process_text(text, original_url=url, title=title)
        if url == self.root:
            document = replace(document, links=(
                DocumentLink(self.previous + "#isolation", "WidgetKit 5.2 snapshot isolation"),
                DocumentLink("https://127.0.0.1/5.2", "WidgetKit 5.2"),
            ))
        return FetchedDocument(url, text, title, document=document, downloaded_bytes=200)


def _session(fixture, limits=ResearchLimits()):
    question = "Does WidgetKit 5.2 enable snapshot isolation by default?"
    claim = "WidgetKit 5.2 enables snapshot isolation by default."
    need = ResearchNeed(claim=claim, query="WidgetKit snapshot isolation", purpose="Check configured defaults",
                        priority=3, preferred_source="official_docs", supports="Release notes say enabled",
                        contradicts="Release notes say disabled")
    pending = turn(1, "chatgpt", Round.ANALYSIS, claim, claims=(claim,), research_requests=(need,))
    memory = DebateMemory((pending,))
    engine = ResearchCoordinator(fixture, fixture, limits)
    engine.run_round(question, memory, (pending,), Decimal("0.20"), Event(), perf_counter() + 10)
    return engine


def test_same_origin_navigation_keeps_scope_anchor_and_budget():
    fixture = Fixture()
    engine = _session(fixture)
    research = engine.result()
    assert [url for url, _ in fixture.visited] == [fixture.root, fixture.previous]
    assert research.searches == fixture.searches == research.linked_documents == 1
    assert research.document_bytes_accounted == 400 and research.reserved_usd == Decimal("0.004")
    assert research.source_assessments[0].status == "VERSION_MISMATCH"
    assert research.evidence_gaps[0].status == "SUPPORTED"
    original, scoped = research.sources
    assert scoped.discovered_from == original.id and scoped.discovery_anchor == fixture.previous + "#isolation"
    item, = research.evidence
    assert scoped.text[item.passage_start:item.passage_end] == item.excerpt
    assert item.claim_support == "SUPPORTS"
    citation = SourceCitation(source_id=item.source_id, evidence_id=item.id, claim_id=item.claim_id, quote=item.excerpt)
    synth = Synthesis.model_validate_json(json.dumps(SYNTHESIS)).model_copy(update={
        "direct_answer": f"{item.claim} [{item.source_id}:{item.claim_id}]",
        "source_citations": (citation,),
    })
    visible = engine.snapshot().visible
    assert engine.validate_synthesis(synth, visible) == ()
    assert not engine.assess_synthesis_support(synth, visible).preliminary


def test_research_byte_limit_stops_navigation_being_admitted():
    fixture = Fixture()
    engine = _session(fixture, replace(ResearchLimits(), max_total_document_bytes=200))
    result = engine.result()
    assert fixture.visited == [(fixture.root, 200)]
    assert result.document_bytes_accounted == 200 and result.linked_documents == 0
    assert "Den gemensamma datagränsen för dokument nåddes." in result.limitations


def test_bounded_citation_assertion_preserves_relation_and_number():
    quote = "WidgetKit 5.2 requires declared support before enabling snapshot isolation."
    assert _literal_assertion("WidgetKit 5.2 requires declared support", quote)
    assert not _literal_assertion("Declared support requires WidgetKit 5.2", quote)
    assert not _literal_assertion("WidgetKit 5.3 requires declared support", quote)
    assert not _literal_assertion("WidgetKit 5.2 does not require declared support", quote)
