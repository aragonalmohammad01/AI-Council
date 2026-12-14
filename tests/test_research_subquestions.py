import json
from pathlib import Path

from backend.research_documents import DocumentPassage, ProcessedDocument
from backend.research_intent import analyze_intent
from backend.research_models import ResearchSource
from backend.research_quality import assess_source
from backend.research_retrieval import retrieve
from backend.research_subquestions import detect_subquestions, subquestion_query
import pytest

pytestmark = pytest.mark.private_replay


ROOT = Path(__file__).resolve().parents[1]


def test_identifies_original_swedish_facets_and_keeps_scope_in_local_query():
    question = (
        "Är CPython 3.13:s free-threaded läge förvalt, och under vilka villkor kan ett C-tillägg återaktivera GIL?"
    )
    primary, condition = detect_subquestions(question)
    assert primary == "Är CPython 3.13:s free-threaded läge förvalt"
    assert condition == "under vilka villkor kan ett C-tillägg återaktivera GIL"
    first_query = subquestion_query(question, primary)
    assert "CPython" in first_query and "3.13" in first_query and "default" in first_query
    assert "default" not in subquestion_query(question, condition)


def test_preserves_coordination_in_quotes_and_does_not_split_noun_lists():
    question = 'What did the group mean by “When does charging start, and when does it stop?”, and who pays the fee?'
    assert detect_subquestions(question) == (
        'What did the group mean by “When does charging start, and when does it stop?”', "who pays the fee",
    )
    assert detect_subquestions("What are the safety risks of lead and mercury in tap water?") == (
        "What are the safety risks of lead and mercury in tap water",
    )
    assert detect_subquestions("What happened from 2021 to 2023; where were the measurements taken?") == (
        "What happened from 2021 to 2023", "where were the measurements taken",
    )
    assert detect_subquestions("Gäller ändringen i Sverige? Och i vilka andra länder gäller den?") == (
        "Gäller ändringen i Sverige", "i vilka andra länder gäller den",
    )


def test_uses_separate_local_queries_for_public_health_measurements():
    question = "What was measured in Stockholm in 2024, and why did the institute revise its threshold?"
    measured, explanation = detect_subquestions(question)
    queries = [subquestion_query(question, clause) for clause in (measured, explanation)]
    assert "measured" in queries[0] and "threshold" not in queries[0]
    assert "threshold" in queries[1] and "measured" not in queries[1]
    assert all("Stockholm" in query and "2024" in query for query in queries)


def test_reads_existing_archived_documents_for_separate_default_status_facet():
    archive = json.loads((ROOT / "reports" / "fas-5.2-live-2026-12-09.json").read_text(encoding="utf-8"))
    question = archive["question"]
    intent = analyze_intent(question)
    default_question, _ = detect_subquestions(question)
    query = subquestion_query(question, default_question)
    for source_id in ("S2", "S9"):
        row = next(item for item in archive["result"]["research"]["sources"] if item["id"] == source_id)
        saved = row["document"]
        passages = tuple(DocumentPassage(**{**item, "headings": tuple(item["headings"])}) for item in saved["passages"])
        document = ProcessedDocument(**{**saved, "passages": passages, "links": ()})
        source = ResearchSource(**{**row, "document": document})
        scope = assess_source(source, default_question, query, intent)
        result = retrieve(source, default_question, default_question, query, intent, scope, passages=passages)
        assert any(
            item.scope_confirmed and "not enabled by default" in item.passage.text
            for item in result.selected
        ), [(item.passage.text, item.reasons) for item in result.selected]
