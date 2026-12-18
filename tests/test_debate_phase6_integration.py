from types import SimpleNamespace

from backend.argument_evaluation import EvaluationOrigin
from backend.consensus import evaluate_memory
from backend.debate_memory import DebateMemory
from backend.debate_models import StopReason
from backend.debate_working import build_synthesis_context


def test_live_memory_adapter_produces_deterministic_assessments_for_synthesis():
    argument = SimpleNamespace(
        id="A1", agent_id="chatgpt", description="Use an idempotency key.",
        status=SimpleNamespace(value="ACTIVE"),
    )
    memory = SimpleNamespace(arguments=(argument,))
    review = SimpleNamespace(
        claim_id="A1", relation=SimpleNamespace(value="SUPPORTS"),
    )
    result = evaluate_memory(memory, (SimpleNamespace(review=review),))
    assert result[0].origin is EvaluationOrigin.DETERMINISTIC
    assert result[0].source_support == 1.0


def test_synthesis_context_carries_evaluation_brief_when_reserved_space_allows():
    context = build_synthesis_context(
        "Question", DebateMemory(), 4000, StopReason.MAX_ROUNDS_REACHED,
        evaluation={"common_conclusions": ["Use durable state"], "unresolved": ["RTO"]},
    )
    assert '"evaluation"' in context.content
    assert "Use durable state" in context.content
