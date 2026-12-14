"""Build bounded JSON snapshots from validated debate turns."""

import json
from dataclasses import dataclass
from uuid import UUID

from .debate_models import DebateTurn, StopReason, question_id


class ContextOverflow(ValueError):
    """The original question or protected debate content exceeds the byte limit."""


@dataclass(frozen=True)
class DebateContext:
    content: str
    references: tuple[UUID, ...]
    omitted: tuple[UUID, ...]
    summarized: tuple[UUID, ...]
    question_recipients: dict[str, str]
    visible_question_recipients: dict[str, str]


def _json(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    # Keep Unicode text compact and escape any lone surrogates as JSON literals.
    return raw.encode("utf-8", errors="backslashreplace").decode("utf-8")


def _row(
    turn: DebateTurn, sections: dict[str, tuple[object, ...]], selected: set[tuple[str, int]]
) -> dict[str, object]:
    if not selected:
        return {}
    row: dict[str, object] = {
        "id": str(turn.record.id),
        "agent_id": turn.record.agent_id,
        "round_id": turn.record.round_id,
    }
    for field, values in sections.items():
        included = [value for index, value in enumerate(values) if (field, index) in selected]
        if included:
            row[field] = included[0] if field == "conclusion" else included
    return row


def _rowsize(row: dict[str, object]) -> int:
    return len(_json(row).encode("utf-8")) if row else 0


def build_context(
    question: str,
    turns: tuple[DebateTurn, ...],
    byte_limit: int,
    *,
    stop_reason: StopReason | None = None,
) -> DebateContext:
    """Select complete entries or deterministic, referenced extracts from them."""
    snapshot: dict[str, object] = {
        "original_question": question,
        "history_compacted": False,
        "turns": [],
    }
    if stop_reason is not None:
        snapshot["stop_reason"] = stop_reason.value
    if len(_json(snapshot).encode("utf-8")) > byte_limit:
        raise ContextOverflow("The original question exceeds the debate context limit.")

    ordered = sorted(turns, key=lambda turn: turn.record.round_id)
    latest: dict[str, UUID] = {}
    questions: dict[str, tuple[str, int]] = {}
    answered: set[str] = set()
    accepted_answers: dict[UUID, tuple[object, ...]] = {}
    for turn in ordered:
        if turn.payload is None:
            continue
        latest[turn.record.agent_id] = turn.record.id
        valid_answers = []
        for answer in turn.payload.answers:
            target = questions.get(answer.question_id)
            if target and target[0] == turn.record.agent_id and target[1] < turn.record.round_id:
                answered.add(answer.question_id)
                valid_answers.append({"question_id": answer.question_id, "text": answer.text})
        accepted_answers[turn.record.id] = tuple(valid_answers)
        for index, item in enumerate(turn.payload.questions):
            questions[question_id(turn, index)] = (item.to, turn.record.round_id)

    sections_by_turn = []
    full_keys = []
    protected_keys = []
    seen: set[tuple[str, str]] = set()
    for turn in ordered:
        payload = turn.payload
        sections: dict[str, tuple[object, ...]] = {}
        protected: set[tuple[str, int]] = set()
        if payload is not None:
            peer_questions = []
            for index, item in enumerate(payload.questions):
                ref = question_id(turn, index)
                peer_questions.append({
                    "id": ref, "to": item.to, "text": item.text, "answered": ref in answered,
                })
                if ref not in answered:
                    protected.add(("questions", index))
            sections = {
                "conclusion": (payload.conclusion,),
                "claims": payload.claims,
                "counterarguments": payload.counterarguments,
                "questions": tuple(peer_questions),
                "answers": accepted_answers[turn.record.id],
                "unresolved": payload.unresolved,
                "evidence_needs": payload.evidence_needs,
                "uncertainties": payload.uncertainties,
                "resolved": payload.resolved,
            }
            if latest[turn.record.agent_id] == turn.record.id:
                protected.add(("conclusion", 0))
            # Keep each turn's first claim and all distinct objections, gaps and disagreements.
            protected_sections = {
                "claims": payload.claims[:1],
                "counterarguments": payload.counterarguments,
                "unresolved": payload.unresolved,
                "evidence_needs": payload.evidence_needs,
                "uncertainties": payload.uncertainties,
                "resolved": payload.resolved,
            }
            for field, values in protected_sections.items():
                for index, value in enumerate(values):
                    if (field, value) not in seen:
                        seen.add((field, value))
                        protected.add((field, index))
        sections_by_turn.append(sections)
        protected_keys.append(protected)
        full_keys.append(
            {(field, index) for field, values in sections.items() for index in range(len(values))}
        )

    full_rows = [
        _row(turn, sections, keys)
        for turn, sections, keys in zip(ordered, sections_by_turn, full_keys)
    ]
    snapshot["turns"] = [row for row in full_rows if row]
    content = _json(snapshot)
    rows = full_rows
    if len(content.encode("utf-8")) > byte_limit:
        snapshot["history_compacted"] = True
        snapshot["turns"] = []
        rows = [
            _row(turn, sections, keys)
            for turn, sections, keys in zip(ordered, sections_by_turn, protected_keys)
        ]
        sizes = [_rowsize(row) for row in rows]
        row_count = sum(bool(row) for row in rows)
        used = len(_json(snapshot).encode("utf-8")) + sum(sizes) + max(0, row_count - 1)
        if used > byte_limit:
            raise ContextOverflow("Protected debate content exceeds the debate context limit.")

        # Spend remaining space on recent history. Keep field order within each turn.
        for position in range(len(ordered) - 1, -1, -1):
            turn = ordered[position]
            sections = sections_by_turn[position]
            selected = protected_keys[position]
            for field, values in sections.items():
                for index, value in enumerate(values):
                    key = (field, index)
                    if key in selected or (isinstance(value, str) and (field, value) in seen):
                        continue
                    candidate = _row(turn, sections, selected | {key})
                    size = _rowsize(candidate)
                    extra = size - sizes[position]
                    adding_row = not rows[position]
                    if adding_row and row_count:
                        extra += 1
                    if used + extra <= byte_limit:
                        selected.add(key)
                        rows[position] = candidate
                        sizes[position] = size
                        used += extra
                        row_count += adding_row
        snapshot["turns"] = [row for row in rows if row]
        content = _json(snapshot)

    references = []
    omitted = []
    summarized = []
    for turn, row, full_row in zip(ordered, rows, full_rows):
        if not row:
            omitted.append(turn.record.id)
            continue
        references.append(turn.record.id)
        if row != full_row:
            summarized.append(turn.record.id)
    visible = {
        item["id"]: item["to"]
        for row in rows
        for item in row.get("questions", ())
    }
    return DebateContext(
        content=content,
        references=tuple(references),
        omitted=tuple(omitted),
        summarized=tuple(summarized),
        question_recipients={ref: recipient for ref, recipient in visible.items() if ref not in answered},
        visible_question_recipients=visible,
    )
