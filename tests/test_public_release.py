from decimal import Decimal

from backend.citation_text import CitationMatch, match_citation
from backend.debate_models import DEBATE_PROFILES
from backend.research_documents import process_text
from backend.research_intent import analyze_intent, plan_query
from backend.research_models import ResearchNeed


def test_public_profile_and_citation_checks_use_synthetic_data():
    assert DEBATE_PROFILES["standard"].budget_usd == Decimal("0.25")
    source = "CPython 3.13 is not enabled by default."
    assert match_citation(source, source) is CitationMatch.EXACT_ORIGINAL


def test_public_document_processing_preserves_visible_text_without_archives():
    document = process_text(
        "<h1>WidgetKit 3.13</h1><p>Enabled by default.</p>",
        original_url="https://example.org/widgetkit/3.13",
        title="WidgetKit 3.13",
    )
    assert "Enabled by default." in document.text
    assert document.original_url.endswith("/3.13")


def test_public_query_planning_keeps_version_scope():
    need = ResearchNeed(
        claim="WidgetKit 3.13 is enabled by default.",
        query="WidgetKit 3.13 default",
        purpose="Check the default",
        priority=3,
        preferred_source="official_docs",
        supports="The official reference says enabled",
        contradicts="The official reference says disabled",
    )
    query = plan_query(
        analyze_intent("Is WidgetKit 3.13 enabled by default?"),
        need.query,
        need.claim,
        need.preferred_source,
    )
    assert "3.13" in query.query
