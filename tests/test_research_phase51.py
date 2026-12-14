import json
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import perf_counter

import pytest

pytestmark = pytest.mark.private_replay

from backend.debate_models import DebateTurn, Synthesis
from backend.debate_memory import DebateMemory
from backend.research import ResearchCoordinator
from backend.research_exa import ExaSearchError
from backend.research_intent import analyze_intent, plan_query
from backend.research_models import ResearchLimits, ResearchNeed, SourceCitation
from backend.research_provider import DocumentUnavailable, FetchedDocument, SearchHit, SearchResponse
from test_debate import SYNTHESIS
from test_debate_context import Round, turn


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports" / "fas-5-live-2026-12-04.json"
ARCHIVE_SHA256 = "696bc7243cb6c5e34d43ef73fefb7ceea93ea9b68eb8f4ce5530bd4f9c9e6f44"


class Fixture:
    def __init__(self, documents):
        self.documents = documents
        self.queries = []

    def quote_search(self, query, limit):
        return Decimal("0.004")

    def search(self, query, limit, timeout):
        self.queries.append(query)
        document = self.documents[min(len(self.queries) - 1, len(self.documents) - 1)]
        return SearchResponse((SearchHit(document.url, document.title, source_type="official_docs"),), None)

    def quote_fetch(self, url):
        return Decimal(0)

    def fetch(self, url, timeout):
        return next(item for item in self.documents if item.url == url)


def _round(engine, question, memory, turns):
    return engine.run_round(question, memory, turns, Decimal("0.50"), Event(), perf_counter() + 10)


def test_archived_scope_mismatch_schedules_one_bounded_correction():
    raw = ARCHIVE.read_bytes()
    assert sha256(raw).hexdigest() == ARCHIVE_SHA256
    log = json.loads(raw)
    original = log["result"]["research"]["sources"][0]
    archived = log["result"]["research"]["requests"][0]
    need = ResearchNeed.model_validate_json(json.dumps(archived["need"]))
    source = FetchedDocument(original["url"], original["text"], original["title"])
    provider = Fixture([source])
    engine = ResearchCoordinator(provider, provider, ResearchLimits(max_searches=2, usd=Decimal("0.008")))
    first = turn(1, "chatgpt", Round.ANALYSIS, "En versionsbunden kontroll behövs.", research_requests=(need,))
    second = turn(2, "claude", Round.REVIEW, "Utvärdera versionskravet.")
    memory = DebateMemory((first, second))
    assert not _round(engine, log["question"], memory, (first,))
    assert engine.result().source_assessments[0].status == "VERSION_MISMATCH"
    assert len(provider.queries) == 1
    assert not _round(engine, log["question"], memory, (second,))
    assert len(provider.queries) == 2 and all("3.13" in query for query in provider.queries)
    assert engine.result().queries[-1].corrective
    assert engine.result().evidence == ()
    assert engine.result().reserved_usd == Decimal("0.008")
    assert engine.result().queries[0].original_query == archived["need"]["query"]


def test_early_round_keeps_one_search_for_followup():
    doc = FetchedDocument(
        "https://example.org/batteries", "Battery storage reduced peak demand in the measured April trial.",
        "Battery storage April trial",
    )
    provider = Fixture([doc])
    engine = ResearchCoordinator(provider, provider, replace(ResearchLimits(), max_searches=2))
    needs = tuple(ResearchNeed(
        claim=f"Battery storage reduced peak demand during {section}.",
        query=f"battery storage peak demand {section}", purpose="Check results", priority=3,
        preferred_source="primary", supports="Measured reduction", contradicts="No reduction",
    ) for section in ("April", "November"))
    first = turn(1, "chatgpt", Round.ANALYSIS, "Check the trials.", research_requests=needs)
    memory = DebateMemory((first,))
    _round(engine, "How does battery storage affect peak demand?", memory, (first,))
    assert len(provider.queries) == 1
    assert any(item.action == "deferred" for item in engine.result().queries)


def test_full_saved_session_replays_all_archived_needs_and_selected_fetched_material():
    raw = ARCHIVE.read_bytes()
    assert sha256(raw).hexdigest() == ARCHIVE_SHA256
    log = json.loads(raw)
    original = log["result"]
    question = log["question"]
    sources = original["research"]["sources"]
    intent = analyze_intent(question)
    for request in original["research"]["requests"]:
        need = request["need"]
        plan = plan_query(intent, need["query"], need["claim"], need["preferred_source"])
        assert "3.13" in plan.query

    class ArchiveProvider(Fixture):
        def search(self, query, limit, timeout):
            self.queries.append(query)
            # Reuse the exact historical discovery results, viewed in their original batches.
            groups = tuple(dict.fromkeys(source["query"] for source in sources))
            chosen = groups[min(len(self.queries) - 1, len(groups) - 1)]
            return SearchResponse(tuple(
                SearchHit(source["url"], source["title"], source_type=source["source_type"])
                for source in sources if source["query"] == chosen
            )[:limit], None)

        def fetch(self, url, timeout):
            source = next(item for item in sources if item["url"] == url)
            if source["status"] != "fetched":
                raise DocumentUnavailable("ARCHIVED_FAILURE", "Recorded document failure.")
            return FetchedDocument(url, source["text"], source["title"])

    provider = ArchiveProvider([])
    engine = ResearchCoordinator(provider, provider, ResearchLimits(max_searches=4, usd=Decimal("0.016")))
    memory = DebateMemory()
    for row in original["rounds"][:-1]:
        turns = tuple(DebateTurn.model_validate_json(json.dumps(item)) for item in row)
        for item in turns:
            memory.remember(item)
        _round(engine, question, memory, turns)
    audit = engine.result()
    assert all("3.13" in value for value in provider.queries)
    assert any(query.corrective and query.action == "searched" for query in audit.queries)
    assert any(item.status == "VERSION_MISMATCH" for item in audit.source_assessments)
    assert not any(item.source_relevance == "RELEVANT" for item in audit.evidence)
    assert not any("Table of Contents" in item.excerpt for item in audit.evidence)
    old_synthesis = Synthesis.model_validate_json(json.dumps(original["synthesis"]))
    citation = engine.assess_synthesis_support(old_synthesis, engine.snapshot().visible)
    assert citation.preliminary and citation.missing_claims
    print({"searches": len(provider.queries), "documents": audit.documents, "claims": len(citation.central_claims),
           "assessments": [(item.source_id, item.status) for item in audit.source_assessments]})


@pytest.mark.parametrize("relationship", ["supports", "contradicts", "missing"])
def test_version_scoped_external_citation_and_preliminary_status(relationship):
    question = "Does WidgetKit 3.13 enable snapshot isolation by default?"
    claim = "WidgetKit 3.13 enables snapshot isolation by default."
    text = ("WidgetKit 3.13 does not enable snapshot isolation by default." if relationship == "contradicts"
            else claim)
    doc = FetchedDocument("https://example.org/widgetkit/3.13/reference", text, "WidgetKit 3.13 reference")
    provider = Fixture([doc])
    engine = ResearchCoordinator(provider, provider, replace(ResearchLimits(), max_searches=1))
    need = ResearchNeed(claim=claim, query="WidgetKit snapshot isolation", purpose="Check configured defaults",
                        priority=3, preferred_source="official_docs", supports="Release notes say enabled",
                        contradicts="Release notes say disabled")
    first = turn(1, "chatgpt", Round.ANALYSIS, claim, claims=(claim,), research_requests=(need,))
    assert _round(engine, question, DebateMemory((first,)), (first,))
    item, = engine.result().evidence
    citation = SourceCitation(source_id=item.source_id, evidence_id=item.id, claim_id=item.claim_id, quote=item.excerpt)
    synth = Synthesis.model_validate_json(json.dumps(SYNTHESIS)).model_copy(update={
        "direct_answer": f"{claim} [{citation.source_id}:{citation.claim_id}]" if relationship != "missing" else claim,
        "source_citations": (citation,) if relationship != "missing" else (),
    })
    visible = engine.snapshot().visible
    assert engine.validate_synthesis(synth, visible) == ()
    audit = engine.assess_synthesis_support(synth, visible)
    assert audit.preliminary is (relationship != "supports")
    assert audit.missing_claims == ((item.claim_id,) if audit.preliminary else ())


@pytest.mark.parametrize(("http_status", "category"), [(401, "AUTHENTICATION"), (429, "RATE_LIMIT"), (502, "PROVIDER_ERROR")])
def test_provider_failures_are_reported_separately_and_never_repeat_same_query(http_status, category):
    class Broken(Fixture):
        def search(self, query, limit, timeout):
            self.queries.append(query)
            raise ExaSearchError(http_status)

    provider = Broken([])
    engine = ResearchCoordinator(provider, provider, ResearchLimits())
    need = ResearchNeed(claim="Battery storage changes demand.", query="battery storage demand",
                        purpose="Measure demand", priority=3, preferred_source="primary",
                        supports="A change", contradicts="No change")
    first = turn(1, "chatgpt", Round.ANALYSIS, "Need demand evidence.", research_requests=(need,))
    memory = DebateMemory((first,))
    assert not _round(engine, "Does battery storage change demand?", memory, (first,))
    assert not _round(engine, "Does battery storage change demand?", memory, (first,))
    assert len(provider.queries) == 1
    charge, = engine.result().charges
    assert (charge.category, charge.http_status, charge.actual_usd) == (category, http_status, None)
