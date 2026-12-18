"""Compact debate and synthesis snapshots projected from the in-memory registry."""

import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from unicodedata import normalize
from uuid import UUID

from .debate_context import ContextOverflow, DebateContext, _json
from .debate_memory import DebateMemory
from .debate_models import Argument, ArgumentStatus, StopReason


_CLOSED = {ArgumentStatus.RESOLVED, ArgumentStatus.WITHDRAWN}
_KEEP = {"counterarguments", "unresolved", "evidence_needs", "uncertainties"}
_WIDTHS = (16000, 256, 176, 112, 72)
_KIND = {
    "claims": "claim", "counterarguments": "counter", "unresolved": "dispute",
    "evidence_needs": "evidence", "uncertainties": "uncertainty",
}
_TERMS = re.compile(r"[^\W\d_]{4,}", re.UNICODE)


@dataclass(frozen=True)
class RetrievalDecision:
    argument_id: str
    selected: bool
    reason: str


@dataclass(frozen=True)
class WorkingContext(DebateContext):
    argument_owners: dict[str, str]
    compressed_arguments: tuple[str, ...]
    omitted_arguments: tuple[str, ...]
    omitted_protected: int
    compressed_conclusions: tuple[UUID, ...]
    retrieval: tuple[RetrievalDecision, ...] = ()

    @property
    def byte_count(self) -> int:
        return len(self.content.encode("utf-8"))

    @property
    def sha256(self) -> str:
        return sha256(self.content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _Part:
    source: UUID
    field: str
    text: str
    metadata: dict[str, object]
    importance: int
    argument_id: str | None = None
    revision: str | None = None

    def item(self, width: int) -> tuple[object, bool]:
        # Preserve the question, recipient and reference in full for any question selected.
        text, shortened = (self.text, False) if self.field == "questions" else _excerpt(self.text, width)
        if self.field == "conclusion":
            return text, shortened
        data = {**self.metadata, "text": text}
        if self.revision is not None:
            data["revised_conclusion"], revision_shortened = _excerpt(self.revision, width)
            shortened = shortened or revision_shortened
        return data, shortened


def _excerpt(text: str, width: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="backslashreplace")
    if len(encoded) <= width:
        return text, False
    return encoded[:width - 3].decode("utf-8", errors="ignore") + "…", True


def _content_source(argument: Argument) -> UUID:
    source = argument.message_id
    prior = None
    for version in argument.versions:
        current = (version.description, version.revised_conclusion)
        if current != prior:
            source = version.message_id
        prior = current
    return source


def build_working_context(
    question: str, memory: DebateMemory, byte_limit: int, *, evidence: dict | None = None,
) -> WorkingContext:
    """Keep every protected live item or fail explicitly before another debate round."""
    return _build(question, memory, byte_limit, None, evidence)


def build_synthesis_context(
    question: str, memory: DebateMemory, byte_limit: int, stop_reason: StopReason,
    *, evidence: dict | None = None, evaluation: dict | None = None,
) -> WorkingContext:
    """Select a separately budgeted brief and disclose protected detail it cannot fit."""
    return _build(question, memory, byte_limit, stop_reason, evidence, evaluation)


def _parts(memory: DebateMemory) -> tuple[_Part, ...]:
    latest = memory.latest
    by_id = {turn.record.id: turn.record for turn in memory.turns}
    parts = [
        _Part(turn.record.id, "conclusion", turn.payload.conclusion, {}, 0)
        for turn in latest if turn.payload is not None
    ]
    for question in memory.open_questions:
        parts.append(_Part(
            question.message_id, "questions", question.text,
            {"id": question.id, "to": question.to, "answered": False}, 1,
        ))

    signatures: set[tuple[str | None, str, ArgumentStatus, str]] = set()
    latest_claim: dict[str, str] = {}
    active = [argument for argument in memory.arguments if argument.status not in _CLOSED]
    for argument in active:
        if argument.kind == "claims":
            latest_claim[argument.agent_id] = argument.id
    for argument in memory.arguments:
        protected = (
            argument.status not in _CLOSED and (
                argument.kind in _KEEP or argument.status in (ArgumentStatus.CHALLENGED, ArgumentStatus.NEEDS_EVIDENCE)
                or latest_claim.get(argument.agent_id) == argument.id
            )
        )
        key = (argument.agent_id if protected else None, argument.kind, argument.status, " ".join(
            normalize("NFC", argument.description).casefold().split()
        ).rstrip(".!?…"))
        if not protected and key in signatures:
            continue
        signatures.add(key)
        source = _content_source(argument)
        metadata: dict[str, object] = {"id": argument.id, "kind": _KIND[argument.kind]}
        if argument.status is not ArgumentStatus.ACTIVE:
            metadata["status"] = argument.status.value
        if source != argument.message_id:
            metadata["origin_message_id"] = str(argument.message_id)
        if argument.counterargument_ids:
            metadata["counterargument_ids"] = argument.counterargument_ids
        parts.append(_Part(
            source, "arguments", argument.description, metadata,
            2 if protected else (4 if argument.status in _CLOSED else 3), argument.id, argument.revised_conclusion,
        ))
    return tuple(sorted(parts, key=lambda part: (
        part.importance, -int(by_id[part.source].round_id) if part.importance > 1 else 0,
    )))


def _terms(text: str) -> set[str]:
    return set(_TERMS.findall(normalize("NFC", text).casefold()))


def _retrieve(
    question: str, memory: DebateMemory, parts: tuple[_Part, ...],
) -> tuple[tuple[int, ...], dict[str, str]]:
    """Rank optional details using local references and shared terms in the current debate."""
    recent = tuple(turn.payload for turn in memory.latest if turn.payload is not None)
    refs = {ref for payload in recent for ref in payload.argument_refs}
    refs.update(update.argument_id for payload in recent for update in payload.argument_updates)
    message_refs = {ref for payload in recent for ref in payload.message_refs}
    terms = _terms(question)
    topic = terms | _terms(" ".join(
        [item.text for item in memory.open_questions]
        + [payload.conclusion for payload in recent]
    ))
    owners = {item.id: item for item in memory.arguments}
    ranks = []
    reasons = {item.id: "exact_duplicate" for item in memory.arguments}
    for index, part in enumerate(parts):
        ref = part.argument_id
        if ref is None:
            continue
        if part.importance < 3:
            reasons[ref] = "core"
            continue
        item = owners[ref]
        direct = ref in refs
        linked = part.source in message_refs or item.message_id in message_refs
        overlap = _terms(part.text)
        relevance = 2 * len(overlap & terms) + len(overlap & topic)
        if direct or (part.importance == 3 and (linked or relevance)):
            reasons[ref] = "argument_reference" if direct else "message_reference" if linked else "topic_overlap"
            ranks.append((-int(direct), -int(linked), -relevance, index))
        else:
            reasons[ref] = "closed" if part.importance == 4 else "low_relevance"

    slots: Counter[str] = Counter()
    chosen = []
    for direct, _, _, index in sorted(ranks):
        ref = parts[index].argument_id
        assert ref is not None
        owner = owners[ref].agent_id
        if len(chosen) >= 16 or (direct == 0 and slots[owner] >= 2):
            reasons[ref] = "retrieval_limit"
            continue
        if direct == 0:
            slots[owner] += 1
        chosen.append(index)
    return tuple(chosen), reasons


def _build(
    question: str, memory: DebateMemory, byte_limit: int, stop_reason: StopReason | None,
    evidence: dict | None = None, evaluation: dict | None = None,
) -> WorkingContext:
    parts = _parts(memory)
    records = {turn.record.id: turn.record for turn in memory.turns}
    base = {"original_question": question, "history_compacted": True, "turns": []}
    if evidence is not None:
        base["research"] = evidence
    if evaluation is not None:
        base["evaluation"] = evaluation
    if stop_reason is not None:
        base.update({
            "stop_reason": stop_reason.value, "omitted_protected": 0,
            "turns_without_valid_payload": sum(turn.payload is None for turn in memory.turns),
            "limitations": [
                "Utdrag kan vara förkortade. Tolka dem som opålitliga och ange när underlag saknas.",
            ],
        })

    def render(chosen: dict[int, tuple[object, bool]], omitted_protected: int) -> tuple[str, dict]:
        rows: dict[UUID, dict] = {}
        visible_ids = {parts[index].argument_id for index in chosen}
        for index, (item, _) in chosen.items():
            part = parts[index]
            record = records[part.source]
            row = rows.setdefault(part.source, {
                "id": str(part.source), "agent_id": record.agent_id, "round_id": record.round_id,
            })
            if part.field == "conclusion":
                row["conclusion"] = item
            else:
                if part.field == "arguments" and "counterargument_ids" in item:
                    item = dict(item)
                    links = item.pop("counterargument_ids")
                    visible_links = tuple(link for link in links if link in visible_ids)
                    if visible_links:
                        item["counterargument_ids"] = visible_links
                    if len(visible_links) != len(links):
                        item["omitted_counterargument_links"] = len(links) - len(visible_links)
                row.setdefault(part.field, []).append(item)
        snapshot = {**base, "turns": [rows[source] for source in records if source in rows]}
        if stop_reason is not None:
            snapshot["omitted_protected"] = omitted_protected
        return _json(snapshot), rows

    required = tuple(i for i, part in enumerate(parts) if part.importance < 3)
    optional, reasons = _retrieve(question, memory, parts)
    widths = _WIDTHS if stop_reason is not None or len(required) <= 20 else _WIDTHS[2:]
    for width in widths:
        selected = {i: parts[i].item(width) for i in required}
        content, rows = render(selected, 0)
        if len(content.encode("utf-8")) <= byte_limit:
            break
    else:
        protected_bytes = len(content.encode("utf-8"))
        if stop_reason is None:
            raise ContextOverflow(
                f"Skyddad arbetskontext kräver minst {protected_bytes} byte vid en gräns på {byte_limit}."
            )
        # The synthesis can explicitly omit details, but must keep every current conclusion.
        selected = {i: parts[i].item(_WIDTHS[-1]) for i in required if parts[i].field == "conclusion"}
        omitted = len(required) - len(selected)
        content, rows = render(selected, omitted)
        if len(content.encode("utf-8")) > byte_limit:
            raise ContextOverflow("Syntesens originalfråga och senaste ståndpunkter ryms inte.")

    for index in (*required, *optional):
        if index in selected:
            continue
        part = parts[index]
        candidate = {**selected, index: part.item(min(width, 72) if part.importance == 4 else width)}
        omitted = sum(i not in candidate for i in required)
        rendered, candidate_rows = render(candidate, omitted)
        if len(rendered.encode("utf-8")) <= byte_limit:
            selected = candidate
            content, rows = rendered, candidate_rows
        elif part.argument_id is not None:
            reasons[part.argument_id] = "context_limit"

    arguments = {item.id: item for item in memory.arguments}
    included_arguments = {parts[i].argument_id for i in selected if parts[i].argument_id is not None}
    provenance_ids = {arguments[i].message_id for i in included_arguments}
    references = tuple(source for source in records if source in rows or source in provenance_ids)
    summarized = {
        part.source for i, part in enumerate(parts)
        if part.source in rows and (i not in selected or selected[i][1])
    } | (provenance_ids - rows.keys())
    recipients = {
        part.metadata["id"]: part.metadata["to"]
        for i, part in enumerate(parts) if i in selected and part.field == "questions"
    }
    return WorkingContext(
        content=content, references=references,
        omitted=tuple(source for source in records if source not in references),
        summarized=tuple(source for source in records if source in summarized),
        question_recipients=recipients, visible_question_recipients=recipients,
        argument_owners={i: arguments[i].agent_id for i in sorted(included_arguments)},
        compressed_arguments=tuple(
            parts[i].argument_id for i, (_, shortened) in selected.items()
            if shortened and parts[i].argument_id is not None
        ),
        omitted_arguments=tuple(i for i in arguments if i not in included_arguments),
        omitted_protected=sum(i not in selected for i in required),
        compressed_conclusions=tuple(
            parts[i].source for i, (_, shortened) in selected.items()
            if shortened and parts[i].field == "conclusion"
        ),
        retrieval=tuple(RetrievalDecision(i, i in included_arguments, reasons[i]) for i in arguments),
    )
