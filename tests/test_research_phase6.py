from backend.research_documents import DocumentPassage, ProcessedDocument
from backend.research_intent import analyze_intent
from backend.research_models import ResearchSource
from backend.research_quality import SourceRelevance, assess_source


def test_section_version_can_override_wrong_document_title():
    source = ResearchSource(
        "S1", "Runtime 3.12 reference", "https://example.test/runtime", None, None, None,
        "official_docs", "free threaded 3.13", "fetched",
        "Free-threaded mode in Python 3.13 is available when explicitly selected.",
    )
    result = assess_source(source, "Python 3.13 free-threaded mode", "Python 3.13 free-threaded", analyze_intent("Is Python 3.13 free-threaded by default?"))
    assert result.status in (SourceRelevance.RELEVANT, SourceRelevance.PARTIALLY_RELEVANT)
