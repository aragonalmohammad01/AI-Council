from backend.argument_evaluation import evaluate_argument
from backend.consensus import build_consensus


def test_supported_minority_is_retained_over_unsupported_majority():
    supported = evaluate_argument(
        argument_id="A1", agent_id="chatgpt", claim="Use the measured intervention.",
        evidence_relations=("SUPPORTS",), peer_agreements=0,
    )
    majority_a = evaluate_argument(
        argument_id="A2", agent_id="claude", claim="Use intuition only.", evidence_relations=(), peer_agreements=1,
    )
    majority_b = evaluate_argument(
        argument_id="A3", agent_id="gemini", claim="Use intuition only.", evidence_relations=(), peer_agreements=1,
    )
    result = build_consensus((supported, majority_a, majority_b))
    assert "Use the measured intervention." in result.common_conclusions
    assert "Use intuition only." in result.minority_or_unsupported
    assert result.agreement_count == 2


def test_conflicting_claims_and_open_questions_are_explicit():
    left = evaluate_argument(argument_id="A1", agent_id="a", claim="It works.", evidence_relations=("SUPPORTS",))
    right = evaluate_argument(argument_id="A2", agent_id="b", claim="It fails.", evidence_relations=("CONTRADICTS",))
    result = build_consensus((left, right), unresolved=("Need an independent replication.",))
    assert result.conflicts
    assert result.unresolved == ("Need an independent replication.",)
