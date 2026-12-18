"""Validate model replies against the debate schema and each call's visible context."""

import json
import re
from dataclasses import dataclass, field, replace
from typing import TypeVar
from uuid import UUID

from pydantic import TypeAdapter, ValidationError

from .council_models import Message, MessageStatus
from .debate_models import ArgumentStatus, ArgumentUpdate, DebatePayload, DebateTurn, Identifier, Structured, Synthesis, Text
from .research_models import EvidenceReview


_Reply = TypeVar("_Reply", bound=Structured)
_MAX_SCHEMA_ERRORS = 8
_RECOMMENDED_CLAIMS = 8
_MAX_LIST_SURPLUS = 4
_DEBATE_LIST_LIMITS = {
    "claims": 12,
    "counterarguments": 8,
    "unresolved": 8,
    "evidence_needs": 8,
    "uncertainties": 8,
    "resolved": 8,
}
_TEXT_LIST = TypeAdapter(list[Text])
_ARGUMENT_REF_LIST = TypeAdapter(list[Identifier])
_LOCAL_CLAIM_ID = re.compile(r"c[1-9][0-9]{0,3}", re.IGNORECASE | re.ASCII)
_LOCAL_REVIEW_ID = re.compile(r"[A-Z]-[1-9][0-9]{0,5}", re.IGNORECASE | re.ASCII)
_AUDITABLE_ARGUMENT_ID = re.compile(r"A[1-9][0-9]{0,5}", re.ASCII)
_ARGUMENT_REF_LIMIT = 8
_OWNER_STATUSES = {
    ArgumentStatus.ACTIVE,
    ArgumentStatus.REVISED,
    ArgumentStatus.RESOLVED,
    ArgumentStatus.WITHDRAWN,
}


@dataclass(frozen=True)
class _ShapeRecovery:
    notes: tuple[str, ...] = ()
    original_indices: dict[str, tuple[int, ...]] = field(default_factory=dict)
    omission_errors: tuple[str, ...] = ()

    def restore_error_index(self, error: str) -> str:
        location, separator, diagnostic = error.partition(": ")
        parts = location.split(".")
        indices = self.original_indices.get(parts[0])
        if not indices or len(parts) < 2 or not parts[1].isdecimal():
            return error
        parts[1] = str(indices[int(parts[1])])
        return ".".join(parts) + separator + diagnostic


def json_text(content: str) -> str:
    content = content.strip()
    if content.startswith("```json\n") and content.endswith("\n```"):
        return content.removeprefix("```json\n").removesuffix("\n```")
    return content


def _validation_error(error: dict) -> str:
    code = error["type"]
    location = error["loc"]
    if code == "extra_forbidden":
        # An unknown nested key can itself contain arbitrary model output.
        location = location[:-1]
    field = ".".join(str(part) for part in location)
    return f"{field or 'json'}: {code}"


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field.")
        result[key] = value
    return result


def _invalid_constant(_: str) -> object:
    raise ValueError("Non-finite JSON value.")


def _normalize_debate_lists(data: dict[str, object]) -> tuple[str, ...]:
    notes = []
    for field, limit in _DEBATE_LIST_LIMITS.items():
        items = data.get(field)
        if not isinstance(items, list):
            continue
        count = len(items)
        if field == "claims" and _RECOMMENDED_CLAIMS < count <= limit:
            notes.append(f"claims: kept all {count} items (recommended maximum {_RECOMMENDED_CLAIMS})")
        if not limit < count <= limit + _MAX_LIST_SURPLUS:
            continue
        try:
            _TEXT_LIST.validate_json(json.dumps(items, allow_nan=False), strict=True)
        except ValidationError:
            # Keep the original field so normal validation can report invalid items.
            continue
        data[field] = items[:limit]
        omitted = json.dumps(items[limit:])
        notes.append(f"{field}: kept {limit} of {count} items, omitted {count - limit}: {omitted}")
    return tuple(notes)


def _recover_argument_refs(
    refs: object, visible: dict[str, str],
) -> tuple[list[str], list[int], list[str], list[str]] | None:
    if not isinstance(refs, list) or not _ARGUMENT_REF_LIMIT < len(refs) <= _ARGUMENT_REF_LIMIT + _MAX_LIST_SURPLUS:
        return None
    try:
        validated = _ARGUMENT_REF_LIST.validate_json(json.dumps(refs, allow_nan=False), strict=True)
    except ValidationError:
        return None
    retained = []
    indices = []
    diagnostics = []
    overflow = []
    for index, ref in enumerate(validated):
        if ref not in visible:
            diagnostics.append(f"argument_refs.{index}: invalid_reference")
        elif len(retained) == _ARGUMENT_REF_LIMIT:
            diagnostics.append(f"argument_refs.{index}: ref_limit")
            overflow.append(ref if _AUDITABLE_ARGUMENT_ID.fullmatch(ref) else f"post {index + 1}")
        else:
            retained.append(ref)
            indices.append(index)
    notes = [f"argument_refs: kept {len(retained)} supplied references within the limit"]
    if overflow:
        notes.append(f"argument_refs: omitted visible references over the limit ({', '.join(overflow)})")
    return retained, indices, diagnostics, notes


def _bad_review_ids(review: object) -> tuple[str, ...]:
    if not isinstance(review, dict):
        return ()
    try:
        EvidenceReview.model_validate_json(json.dumps(review, allow_nan=False))
    except ValidationError as error:
        fields = []
        for entry in error.errors(include_url=False, include_context=False, include_input=False):
            location = entry["loc"]
            if entry["type"] != "string_pattern_mismatch" or location not in (("claim_id",), ("evidence_id",)):
                return ()
            value = review[location[0]]
            if not isinstance(value, str) or not 1 <= len(value) <= 64 or not value.isprintable():
                return ()
            fields.append(location[0])
        return tuple(fields)
    return ()


def _recover_debate_shapes(data: dict[str, object], arguments: dict[str, str]) -> _ShapeRecovery:
    """Keep strictly typed text and quarantine unsupported optional actions."""
    notes = []
    claims = data.get("claims")
    if isinstance(claims, list) and 0 < len(claims) <= _DEBATE_LIST_LIMITS["claims"] and all(
        isinstance(claim, dict) and claim.keys() == {"id", "text"}
        and isinstance(claim["id"], str) and _LOCAL_CLAIM_ID.fullmatch(claim["id"])
        and isinstance(claim["text"], str) for claim in claims
    ):
        local_ids = [claim["id"] for claim in claims]
        if len(set(identifier.casefold() for identifier in local_ids)) == len(claims):
            data["claims"] = [claim["text"] for claim in claims]
            notes.append(f"claims: kept text from {len(claims)} objects; discarded local IDs ({', '.join(local_ids)})")

    original_indices = {}
    omission_errors = []
    for field, limit in _DEBATE_LIST_LIMITS.items():
        items = data.get(field)
        if not isinstance(items, list) or len(items) > limit:
            continue
        # Object-shaped entries may carry instructions or identity fields; keep
        # the strict schema failure rather than guessing how to flatten them.
        if any(isinstance(item, (dict, list, tuple)) for item in items):
            continue
        retained = []
        indices = []
        for index, item in enumerate(items):
            try:
                _TEXT_LIST.validate_python([item], strict=True)
            except ValidationError:
                omission_errors.append(f"{field}.{index}: omitted_invalid_item")
            else:
                retained.append(item)
                indices.append(index)
        if len(retained) != len(items):
            data[field] = retained
            original_indices[field] = tuple(indices)
            notes.append(f"{field}: retained {len(retained)} independently valid items")
    normalized_refs = _recover_argument_refs(data.get("argument_refs"), arguments)
    if normalized_refs is not None:
        data["argument_refs"], ref_indices, errors, ref_notes = normalized_refs
        original_indices["argument_refs"] = tuple(ref_indices)
        omission_errors.extend(errors)
        notes.extend(ref_notes)

    reviews = data.get("evidence_reviews")
    if isinstance(reviews, list) and len(reviews) <= 8:
        retained_reviews = []
        review_indices = []
        for index, review in enumerate(reviews):
            fields = _bad_review_ids(review)
            if fields:
                for name in fields:
                    value = review[name]
                    alias = f" ({value})" if _LOCAL_REVIEW_ID.fullmatch(value) else ""
                    omission_errors.append(f"evidence_reviews.{index}.{name}: string_pattern_mismatch")
                    notes.append(f"evidence_reviews.{index}.{name}: omitted review with malformed reference{alias}")
            else:
                retained_reviews.append(review)
                review_indices.append(index)
        data["evidence_reviews"] = retained_reviews
        original_indices["evidence_reviews"] = tuple(review_indices)

    updates = data.get("argument_updates")
    if isinstance(updates, list) and len(updates) <= 8:
        retained = []
        update_indices = []
        for index, update in enumerate(updates):
            if isinstance(update, dict) and update.get("status") == "PARTIALLY_RESOLVED":
                # Check the rest of the action's structure without interpreting this unsupported status.
                candidate = {**update, "status": ArgumentStatus.ACTIVE}
                try:
                    ArgumentUpdate.model_validate(candidate)
                except ValidationError:
                    pass
                else:
                    notes.append(f"argument_updates.{index}.status: omitted action with unsupported PARTIALLY_RESOLVED")
                    continue
            retained.append(update)
            update_indices.append(index)
        data["argument_updates"] = retained
        original_indices["argument_updates"] = tuple(update_indices)
    return _ShapeRecovery(tuple(notes), original_indices, tuple(omission_errors))


def _parse_reply(
    record: Message, model: type[_Reply], *, recovery_arguments: dict[str, str] | None = None,
) -> tuple[_Reply | None, tuple[str, ...], tuple[str, ...], tuple[str, ...], _ShapeRecovery]:
    if not record.content or record.finish_reason != "stop" or record.status not in (
        MessageStatus.COMPLETE, MessageStatus.PARTIAL,
    ):
        return None, (), (), (), _ShapeRecovery()

    try:
        data = json.loads(
            json_text(record.content), object_pairs_hook=_unique_fields, parse_constant=_invalid_constant,
        )
    except (ValueError, RecursionError):
        return None, (), ("json: invalid",), (), _ShapeRecovery()
    if not isinstance(data, dict):
        return None, (), ("json: expected_object",), (), _ShapeRecovery()

    ignored = tuple(sorted(data.keys() - model.model_fields.keys()))
    known = {key: value for key, value in data.items() if key in model.model_fields}
    recovery = _ShapeRecovery()
    try:
        if model is DebatePayload and recovery_arguments is not None:
            recovery = _recover_debate_shapes(known, recovery_arguments)
        normalizations = _normalize_debate_lists(known) if model is DebatePayload else ()
        # JSON validation keeps strict scalars while decoding JSON arrays, UUIDs, and enums.
        return model.model_validate_json(json.dumps(known, allow_nan=False)), ignored, (), normalizations, recovery
    except ValidationError as error:
        entries = error.errors(include_url=False, include_context=False, include_input=False)
        errors = tuple(recovery.restore_error_index(_validation_error(entry)) for entry in entries[:_MAX_SCHEMA_ERRORS])
        return None, ignored, errors, (), _ShapeRecovery()
    except (ValueError, RecursionError):
        return None, ignored, ("json: invalid_value",), (), _ShapeRecovery()


def _reference_errors(
    payload: DebatePayload,
    author: str,
    recipients: tuple[str, ...],
    questions: dict[str, str],
    message_refs: tuple[UUID, ...],
    arguments: dict[str, str],
    visible_evidence: dict[str, str],
) -> tuple[str, ...]:
    errors = []
    for index, question in enumerate(payload.questions):
        if question.to not in recipients:
            errors.append(f"questions.{index}.to: invalid_recipient")
    for index, answer in enumerate(payload.answers):
        if questions.get(answer.question_id) != author:
            errors.append(f"answers.{index}.question_id: invalid_reference")
    for index, ref in enumerate(payload.message_refs):
        if ref not in message_refs:
            errors.append(f"message_refs.{index}: invalid_reference")
    for index, ref in enumerate(payload.argument_refs):
        if ref not in arguments:
            errors.append(f"argument_refs.{index}: invalid_reference")
    for index, review in enumerate(payload.evidence_reviews):
        if visible_evidence.get(review.evidence_id) != review.claim_id:
            errors.append(f"evidence_reviews.{index}: invalid_reference")

    seen = set()
    for index, update in enumerate(payload.argument_updates):
        field = f"argument_updates.{index}"
        owner = arguments.get(update.argument_id)
        if owner is None:
            errors.append(f"{field}.argument_id: invalid_reference")
        elif update.argument_id in seen:
            errors.append(f"{field}.argument_id: duplicate_target")
        elif update.status in _OWNER_STATUSES and owner != author:
            errors.append(f"{field}.status: owner_required")
        elif update.status == ArgumentStatus.REVISED and update.text is None and update.revised_conclusion is None:
            errors.append(f"{field}: revision_required")
        seen.add(update.argument_id)
    return tuple(errors)


def _without_bad_references(payload: DebatePayload, errors: tuple[str, ...]) -> DebatePayload:
    rejected: dict[str, set[int]] = {}
    for error in errors:
        field, index, *_ = error.split(":", 1)[0].split(".")
        rejected.setdefault(field, set()).add(int(index))
    return payload.model_copy(update={
        field: tuple(item for index, item in enumerate(getattr(payload, field)) if index not in indices)
        for field, indices in rejected.items()
    })


def parse_turn(
    record: Message,
    roster: set[str],
    questions: dict[str, str],
    *,
    message_refs: tuple[UUID, ...] = (),
    arguments: dict[str, str] | None = None,
    visible_evidence: dict[str, str] | None = None,
    drop_invalid_refs: bool = False,
) -> DebateTurn:
    recipients = tuple(sorted(roster - {record.agent_id}))
    payload, ignored, errors, normalizations, recovery = _parse_reply(
        record, DebatePayload, recovery_arguments=(arguments or {}) if drop_invalid_refs else None,
    )
    if payload is not None:
        errors = _reference_errors(
            payload, record.agent_id, recipients, questions, message_refs, arguments or {}, visible_evidence or {},
        )
    if payload is not None and drop_invalid_refs and (errors or recovery.notes):
        issues = [record.issue] if record.issue else []
        if errors:
            payload = _without_bad_references(payload, errors)
            errors = tuple(recovery.restore_error_index(error) for error in errors)
        if errors or recovery.omission_errors:
            issues.append("Ogiltiga referenser utelämnades. Övriga validerade fält och råsvaret bevarades.")
            errors = (*recovery.omission_errors, *errors)
        if recovery.notes:
            issues.append("Ofullständigt strukturerat debattsvar. Säker normalisering och utelämnanden har loggats.")
        record = replace(record, status=MessageStatus.PARTIAL, issue=" ".join(issues))
    elif errors:
        payload = None
        issue = "Ogiltigt strukturerat debattsvar. Råsvaret bevarades i historiken."
        if record.issue:
            issue = f"{record.issue} {issue}"
        record = replace(record, status=MessageStatus.PARTIAL, issue=issue)
    return DebateTurn(record=record, recipients=recipients, payload=payload,
                      ignored_fields=ignored, validation_errors=errors,
                      normalizations=(*recovery.notes, *normalizations) if payload is not None else ())


def parse_synthesis(record: Message) -> tuple[Synthesis | None, tuple[str, ...], tuple[str, ...]]:
    payload, ignored, errors, _, _ = _parse_reply(record, Synthesis)
    return payload, ignored, errors
