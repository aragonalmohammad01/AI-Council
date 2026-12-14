"""Reproduce the offline comparison of labeled document passage retrieval."""

import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from .research_intent import analyze_intent
from .research_models import ResearchSource
from .research_quality import SourceRelevance, assess_source
from .research_retrieval import ClaimSupport, retrieve


_RELEVANT = {"SUPPORTS", "PARTIALLY_SUPPORTS", "CONTRADICTS"}
_CONFLICTS = {SourceRelevance.VERSION_MISMATCH, SourceRelevance.DATE_MISMATCH, SourceRelevance.SCOPE_MISMATCH}


@dataclass(frozen=True)
class RetrievalMetrics:
    recall: float
    precision: float
    mrr: float
    scope_agreement: float
    version_agreement: float
    relevant_evidence_share: float
    central_support_coverage: float
    unsupported_claims_passed: int


@dataclass(frozen=True)
class Evaluation:
    cutoff: int
    total_cases: int
    ranked_cases: int
    version_cases: int
    expected_supported_claims: int
    legacy: RetrievalMetrics
    current: RetrievalMetrics


@dataclass(frozen=True)
class _Span:
    id: str
    judgment: str
    start: int
    end: int


@dataclass(frozen=True)
class _Run:
    ranked_labels: tuple[str, ...]
    direct_labels: tuple[str, ...]
    scope_ok: bool


def ranking_metrics(labels: Iterable[str], relevant: set[str], cutoff: int) -> tuple[float, float, float]:
    """Score emitted rank slots at K. Repeated matches to one gold span get no extra credit."""
    if cutoff < 1 or not relevant:
        raise ValueError("A positive cutoff and at least one relevant label are required.")
    hits = set()
    first = 0
    for rank, label in enumerate(labels, 1):
        if rank > cutoff:
            break
        if label in relevant:
            hits.add(label)
            first = first or rank
    return len(hits) / len(relevant), len(hits) / cutoff, 1 / first if first else 0.0


def _assemble(passages: list[dict]) -> tuple[str, tuple[_Span, ...]]:
    offset = 0
    spans = []
    for passage in passages:
        end = offset + len(passage["text"])
        spans.append(_Span(passage["id"], passage["judgment"], offset, end))
        offset = end + 2
    return "\n\n".join(passage["text"] for passage in passages), tuple(spans)


def _label(start: int, end: int, spans: tuple[_Span, ...]) -> str:
    def overlap(span: _Span) -> int:
        return max(0, min(span.end, end) - max(span.start, start))

    best = max(spans, key=overlap)
    return best.id if overlap(best) else ""


def _run(case: dict, cutoff: int) -> tuple[tuple[_Span, ...], _Run, _Run]:
    text, spans = _assemble(case["passages"])
    doc = case["document"]
    question, claim, query = case["question"], case["claim"], case["query"]
    intent = analyze_intent(question)
    source = ResearchSource(
        "S1", doc["title"], doc["url"], None, doc["published_at"], None,
        doc["source_type"], query, "fetched", text,
    )
    assessment = assess_source(source, claim, query, intent)
    scoped = assessment.status not in _CONFLICTS
    legacy_labels = ()
    if assessment.excerpt:
        start = text.find(assessment.excerpt)
        legacy_labels = (_label(start, start + len(assessment.excerpt), spans) if start >= 0 else "",)
    legacy = _Run(legacy_labels, legacy_labels if assessment.status is SourceRelevance.RELEVANT else (), scoped)
    result = retrieve(source, question, claim, query, intent, assessment, limit=cutoff)
    current_labels = tuple(_label(row.passage.start, row.passage.end, spans) for row in result.selected)
    current_direct = tuple(label for label, row in zip(current_labels, result.selected, strict=True)
                           if row.status is ClaimSupport.SUPPORTS)
    current = _Run(current_labels, current_direct, scoped or bool(current_labels))
    return spans, legacy, current


def evaluate_retrieval(cases: list[dict], cutoff: int = 3) -> Evaluation:
    """Compare phase 5.1 single-excerpt behavior and phase 5.2 on the same labels."""
    if not cases or not 1 <= cutoff <= 10:
        raise ValueError("Provide evaluation cases and a cutoff in [1, 10].")
    evaluated = tuple((case, *_run(case, cutoff)) for case in cases)
    ranked_count = sum(any(span.judgment in _RELEVANT for span in spans) for _, spans, _, _ in evaluated)
    support_count = sum(any(span.judgment == "SUPPORTS" for span in spans) for _, spans, _, _ in evaluated)
    version_count = sum(case["document"]["version_constrained"] for case in cases)

    def average(values):
        return sum(values) / len(values) if values else 0.0

    def summarize(method: int) -> RetrievalMetrics:
        score = []
        scope_cases = []
        version_cases = []
        total_evidence = relevant_evidence = covered_claims = unsupported_claims = 0
        for case, spans, *runs in evaluated:
            run = runs[method]
            relevant = {span.id for span in spans if span.judgment in _RELEVANT}
            support = {span.id for span in spans if span.judgment == "SUPPORTS"}
            if relevant:
                score.append(ranking_metrics(run.ranked_labels, relevant, cutoff))
            total_evidence += len(run.ranked_labels)
            relevant_evidence += sum(label in relevant for label in run.ranked_labels)
            covered_claims += bool(support.intersection(run.direct_labels))
            unsupported_claims += bool(set(run.direct_labels) - support)
            scope_ok = run.scope_ok == case["document"]["in_scope"]
            scope_cases.append(scope_ok)
            if case["document"]["version_constrained"]:
                version_cases.append(scope_ok)
        recall, precision, mrr = (average([row[index] for row in score]) for index in range(3))
        return RetrievalMetrics(
            recall, precision, mrr, average(scope_cases), average(version_cases),
            relevant_evidence / total_evidence if total_evidence else 0.0,
            covered_claims / support_count if support_count else 0.0, unsupported_claims,
        )

    return Evaluation(cutoff, len(cases), ranked_count, version_count, support_count, summarize(0), summarize(1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local retrieval against labeled fixture passages.")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--cutoff", type=int, default=3)
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    print(json.dumps(asdict(evaluate_retrieval(fixture["cases"], args.cutoff)), indent=2))


if __name__ == "__main__":
    main()
