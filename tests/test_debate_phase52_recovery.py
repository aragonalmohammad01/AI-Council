import json
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import pytest

pytestmark = pytest.mark.private_replay

from backend.council_models import MessageStatus
from backend.debate_models import DebateTurn
from backend.debate_validation import json_text, parse_turn


_ARCHIVE = Path(__file__).resolve().parents[1] / "reports" / "fas-5.1-live-2026-12-06.json"
_ROSTER = {"chatgpt", "claude", "gemini"}


@pytest.fixture(scope="module")
def archive():
    return json.loads(_ARCHIVE.read_text(encoding="utf-8"))


def _archived_turn(archive, round_id, agent):
    rejected = next(
        turn for turn in archive["result"]["rounds"][round_id - 1]
        if turn["record"]["agent_id"] == agent
    )
    assert rejected["payload"] is None
    record = DebateTurn.model_validate_json(json.dumps(rejected)).record
    audit = next(item for item in archive["result"]["context_audit"] if item["round_id"] == round_id)
    snapshot = json.loads(archive["snapshots_by_sha256"][audit["sha256"]])
    arguments = {item["id"]: row["agent_id"] for row in snapshot["turns"] for item in row.get("arguments", [])}
    questions = {item["id"]: item["to"] for row in snapshot["turns"] for item in row.get("questions", [])}
    evidence = {item["evidence_id"]: item["claim_id"] for item in snapshot["research"]["evidence"]}
    return record, questions, dict(
        message_refs=tuple(UUID(ref) for ref in audit["references"]), arguments=arguments, visible_evidence=evidence,
    )


def _reply(archive, **content):
    template = _archived_turn(archive, 2, "gemini")[0]
    return replace(template, issue=None, status=MessageStatus.COMPLETE,
                   content=json.dumps({"conclusion": "Claim.", **content}))


def _review(**changes):
    return {
        "evidence_id": "E1", "claim_id": "A1", "relation": "SUPPORTS",
        "reasoning": "A supporting report.", "limitations": "Small sample.", **changes,
    }


def test_archived_gemini_retains_eight_visible_refs_and_the_valid_evidence_review(archive):
    record, questions, context = _archived_turn(archive, 2, "gemini")
    original = json.loads(json_text(record.content))

    turn = parse_turn(record, _ROSTER, questions, drop_invalid_refs=True, **context)

    assert turn.record.content == record.content
    assert turn.record.status is MessageStatus.PARTIAL
    assert turn.payload.conclusion == original["conclusion"]
    assert turn.payload.claims == tuple(original["claims"])
    assert turn.payload.argument_refs == tuple(original["argument_refs"][:8])
    assert len(turn.payload.argument_updates) == 2
    assert [(item.evidence_id, item.claim_id) for item in turn.payload.evidence_reviews] == [("E1", "A12")]
    assert turn.validation_errors == ("argument_refs.8: ref_limit", "argument_refs.9: ref_limit")
    assert any("A33" in note and "A35" in note for note in turn.normalizations)
    assert parse_turn(record, _ROSTER, questions, **context).payload is None


def test_archived_chatgpt_omits_local_review_identifier_without_guessing(archive):
    record, questions, context = _archived_turn(archive, 4, "chatgpt")
    original = json.loads(json_text(record.content))

    turn = parse_turn(record, _ROSTER, questions, drop_invalid_refs=True, **context)

    assert turn.record.content == record.content
    assert turn.record.status is MessageStatus.PARTIAL
    assert turn.payload.claims == tuple(original["claims"])
    assert len(turn.payload.answers) == len(turn.payload.argument_updates) == 1
    assert turn.payload.evidence_reviews == ()
    assert turn.validation_errors == ("evidence_reviews.0.claim_id: string_pattern_mismatch",)
    assert any("C-5" in note for note in turn.normalizations)
    assert parse_turn(record, _ROSTER, questions, **context).payload is None


def test_bounded_overflow_keeps_visible_tail_and_logs_missing_reference(archive):
    record = _reply(archive, argument_refs=["A99", *[f"A{i}" for i in range(1, 10)]])
    turn = parse_turn(
        record, _ROSTER, {}, arguments={f"A{i}": "claude" for i in range(1, 10)}, drop_invalid_refs=True,
    )

    assert turn.payload.argument_refs == tuple(f"A{i}" for i in range(1, 9))
    assert turn.validation_errors == ("argument_refs.0: invalid_reference", "argument_refs.9: ref_limit")


def test_quarantine_keeps_original_indices_for_later_review_failures(archive):
    record = _reply(archive, evidence_reviews=[
        _review(claim_id="C-5"), _review(evidence_id="E2"), _review(),
    ])
    turn = parse_turn(record, _ROSTER, {}, visible_evidence={"E1": "A1"}, drop_invalid_refs=True)

    assert [item.evidence_id for item in turn.payload.evidence_reviews] == ["E1"]
    assert turn.validation_errors == (
        "evidence_reviews.0.claim_id: string_pattern_mismatch", "evidence_reviews.1: invalid_reference",
    )


@pytest.mark.parametrize("changes", [
    {"argument_refs": ["A1"] * 13},
    {"argument_refs": ["A1"] * 9 + [1]},
    {"evidence_reviews": [_review(claim_id="C-5", reasoning=False)]},
    {"evidence_reviews": [_review(claim_id="C-5", extra="untrusted value")]},
    {"evidence_reviews": [_review(claim_id=5)]},
    {"evidence_reviews": [_review(claim_id="C-5")] * 9},
    {"evidence_reviews": [_review(claim_id="C-5")], "conclusion": False},
])
def test_recovery_keeps_schema_errors_for_unbounded_or_ambiguous_types(archive, changes):
    turn = parse_turn(_reply(archive, **changes), _ROSTER, {}, drop_invalid_refs=True)

    assert turn.payload is None
    assert turn.validation_errors
    assert not turn.normalizations
