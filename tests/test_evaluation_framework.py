from decimal import Decimal

from backend.evaluation_framework import BenchmarkCase, EvaluationRun, aggregate_metrics, default_benchmark_cases


def test_metrics_compare_equal_questions_and_record_budget():
    case = BenchmarkCase("math-1", "mathematics", "What is 2+2?", expected="4", qualitative=False)
    run = EvaluationRun(case_id=case.id, system="council", answer="4", correctness=1.0,
                        reasoning_quality=0.8, source_support=0.0, completeness=1.0,
                        tokens=40, cost=Decimal("0.01"), latency=0.4, budget=Decimal("0.10"))
    metrics = aggregate_metrics((run,))
    assert metrics.correctness == 1.0 and metrics.reasoning_quality == 0.8
    assert metrics.total_cost == Decimal("0.01") and metrics.total_tokens == 40


def test_default_benchmarks_cover_required_domains_without_provider_rankings():
    cases = default_benchmark_cases()
    assert {case.domain for case in cases} == {
        "programming", "mathematics", "system_architecture", "machine_learning",
        "science", "economics", "complex_problem_solving",
    }
    assert all(case.id and case.question for case in cases)
