"""Reproducible, provider-neutral benchmark records and aggregate metrics."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    domain: str
    question: str
    expected: str | None
    qualitative: bool


@dataclass(frozen=True)
class EvaluationRun:
    case_id: str
    system: str
    answer: str
    correctness: float | None
    reasoning_quality: float
    source_support: float
    completeness: float
    tokens: int
    cost: Decimal
    latency: float
    budget: Decimal


@dataclass(frozen=True)
class EvaluationMetrics:
    correctness: float
    reasoning_quality: float
    source_support: float
    completeness: float
    total_tokens: int
    total_cost: Decimal
    mean_latency: float


def default_benchmark_cases() -> tuple[BenchmarkCase, ...]:
    """Stable, domain-balanced cases for offline comparison setup."""
    return (
        BenchmarkCase("programming-1", "programming", "Explain why a lock is needed here.", None, True),
        BenchmarkCase("mathematics-1", "mathematics", "What is 2+2?", "4", False),
        BenchmarkCase("architecture-1", "system_architecture", "Choose a cache invalidation strategy.", None, True),
        BenchmarkCase("ml-1", "machine_learning", "How should a classifier be evaluated? ", None, True),
        BenchmarkCase("science-1", "science", "State the evidence needed for a causal claim.", None, True),
        BenchmarkCase("economics-1", "economics", "What is the difference between nominal and real growth?", None, True),
        BenchmarkCase("complex-1", "complex_problem_solving", "Design a falsifiable plan for an ambiguous goal.", None, True),
    )


def aggregate_metrics(runs: tuple[EvaluationRun, ...]) -> EvaluationMetrics:
    if not runs:
        raise ValueError("At least one evaluation run is required.")
    count = len(runs)
    correctness = sum(item.correctness or 0.0 for item in runs) / count
    return EvaluationMetrics(
        correctness, sum(item.reasoning_quality for item in runs) / count,
        sum(item.source_support for item in runs) / count,
        sum(item.completeness for item in runs) / count,
        sum(item.tokens for item in runs), sum((item.cost for item in runs), Decimal("0")),
        sum(item.latency for item in runs) / count,
    )
