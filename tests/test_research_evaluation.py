import json
from pathlib import Path

import pytest

from backend.research_evaluation import evaluate_retrieval, ranking_metrics


_FIXTURE = Path(__file__).parent / "fixtures" / "retrieval_phase52.json"


def test_ranking_metrics_count_missing_slots_and_do_not_credit_duplicate_ranks():
    actual = ranking_metrics(("x", "a", "a", "b"), {"a", "b"}, cutoff=3)
    assert actual == pytest.approx((0.5, 1 / 3, 0.5))
    assert ranking_metrics((), {"a"}, cutoff=3) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        ranking_metrics((), set(), cutoff=1)


def test_labeled_benchmark_spans_multiple_topics_and_exercises_quality_metrics():
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert fixture["kind"] == "synthetic_labeled_document_passages"
    cases = fixture["cases"]
    assert len(cases) >= 8
    assert {case["topic"] for case in cases} >= {"software", "science", "geography", "historical", "standards"}
    assert all(case["passages"] and len({p["id"] for p in case["passages"]}) == len(case["passages"])
               for case in cases)
    results = evaluate_retrieval(cases, cutoff=3)
    assert results.total_cases == len(cases)
    assert results.ranked_cases >= 5
    assert results.expected_supported_claims >= 5
    assert results.version_cases >= 2
    assert results.current.recall > results.legacy.recall
    assert results.current.version_agreement == 1
    assert results.current.scope_agreement >= results.legacy.scope_agreement
    assert results.current.relevant_evidence_share > 0
    assert results.current.central_support_coverage > 0
    assert results.current.unsupported_claims_passed < results.legacy.unsupported_claims_passed
