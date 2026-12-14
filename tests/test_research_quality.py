import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.private_replay

from backend.research_intent import analyze_intent
from backend.research_models import ResearchSource
from backend.research_quality import SourceRelevance, assess_source, equivalent_evidence


def source(text, *, title="Technical reference", date=None, url="https://example.com/reference"):
    return ResearchSource("S1", title, url, None, date, None, "official_docs", "", "fetched", text)


@pytest.mark.parametrize("title,url", [
    ("ExampleApp 3.15.2 documentation", "https://example.com/current"),
    ("Documentation", "https://example.com/versions/3.15.2/reference"),
])
def test_identified_wrong_version_remains_background(title, url):
    question = "What does ExampleApp 3.13 say about re-enabling worker locks?"
    result = assess_source(
        source("Worker locks are re-enabled when extensions use shared state.", title=title, url=url),
        "Worker locks are re-enabled by extensions.", "ExampleApp 3.13 worker locks", analyze_intent(question),
    )
    assert result.status is SourceRelevance.VERSION_MISMATCH
    assert result.excerpt is None


def test_version_scoped_content_yields_an_exact_body_excerpt():
    body = "Table of contents Worker Locks Extension Reference. Worker locks are re-enabled when extensions use shared state."
    result = assess_source(
        source(body, title="ExampleApp 3.13.4 documentation"), "Worker locks are re-enabled by extensions.",
        "ExampleApp 3.13 worker locks", analyze_intent("What does ExampleApp 3.13 say about worker locks?"),
    )
    assert result.status is SourceRelevance.RELEVANT
    assert result.excerpt == "Worker locks are re-enabled when extensions use shared state."


def test_table_of_contents_alone_and_unrelated_body_do_not_yield_evidence():
    question = "What enables work sharing in ExampleApp?"
    claim = "Worker sharing requires synchronized locking."
    for text in (
        "Theme Auto Light Dark Table of Contents Worker Sharing Synchronized Locking API Reference.",
        "The annual awards recognized artists for sculpture and painting.",
        "Worker sharing synchronized locking is the topic of this documentation.",
    ):
        result = assess_source(source(text), claim, "worker sharing synchronized locking", analyze_intent(question))
        assert result.status is SourceRelevance.INSUFFICIENT_CONTENT
        assert result.excerpt is None


def test_date_and_geographic_scope_mismatch():
    period = analyze_intent("How did river sediment change between 2020 and 2022?")
    old = source("The measured river sediment increased by 15 percent.", date="2016-09-11")
    assert assess_source(old, "River sediment increased.", "river sediment changes", period).status is SourceRelevance.DATE_MISMATCH
    place = analyze_intent("How many libraries closed in Sweden?")
    wrong_place = source("Five public libraries closed in France during a consolidation.", title="Report for France")
    assert assess_source(wrong_place, "Public libraries closed.", "libraries closing", place).status is SourceRelevance.SCOPE_MISMATCH


def test_near_duplicate_detection_preserves_numbers_and_negation():
    base = "Researchers observed that average ice mass declined steadily in all monitored regions during winter."
    variant = "Researchers observed that the average ice mass steadily declined in all monitored regions during winter."
    assert equivalent_evidence(base, variant)
    assert not equivalent_evidence(base, variant.replace("declined", "did not decline"))
    assert not equivalent_evidence("The tax rate is 5 percent.", "The tax rate is 8 percent.")


def test_recorded_live_sources_refuse_wrong_python_version_without_editing_archive():
    project = Path(__file__).resolve().parents[1]
    archive = json.loads((project / "reports" / "fas-5-live-2026-12-04.json").read_text(encoding="utf-8"))
    intent = analyze_intent(archive["question"])
    expected = {"S1", "S7", "S8"}
    for item in archive["result"]["research"]["sources"]:
        if item["id"] in expected:
            result = assess_source(ResearchSource(**item), "Import of a C extension can re-enable GIL.", item["query"], intent)
            assert result.status is SourceRelevance.VERSION_MISMATCH
            assert result.excerpt is None
            expected.remove(item["id"])
    assert not expected
