from backend.argument_evaluation import EvaluationOrigin, evaluate_argument


def test_deterministic_evidence_beats_model_agreement_and_exposes_gaps():
    result = evaluate_argument(
        argument_id="A1", agent_id="claude", claim="The source supports the claim.",
        evidence_relations=("CONTRADICTS",), peer_agreements=2,
        assumptions=("The source is current.",), unresolved=("Date is unknown.",),
        model_judgment={"correctness": 0.9, "reasoning": 0.8},
    )
    assert result.origin is EvaluationOrigin.DETERMINISTIC
    assert dict(result.model_scores)["correctness"] == 0.9
    assert result.correctness == 0.0
    assert result.source_support == 0.0
    assert result.assumptions == ("The source is current.",)
    assert result.uncertainty


def test_argument_without_evidence_remains_unverified():
    result = evaluate_argument(
        argument_id="A2", agent_id="gemini", claim="A useful conclusion", evidence_relations=(),
    )
    assert result.origin is EvaluationOrigin.DETERMINISTIC
    assert result.correctness is None
    assert result.source_support == 0.0
    assert "evidence" in " ".join(result.uncertainty).lower()
