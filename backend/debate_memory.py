"""Keep source debate turns and derive the argument and question registries."""

from dataclasses import replace
from unicodedata import normalize
from uuid import UUID

from .council_models import Message
from .debate_models import (
    Argument,
    ArgumentStatus,
    ArgumentUpdate,
    ArgumentVersion,
    DebateTurn,
    OpenQuestion,
    question_id,
)


_ARGUMENT_FIELDS = ("claims", "counterarguments", "unresolved", "evidence_needs", "uncertainties")
_PEER_UPDATES = {ArgumentStatus.CHALLENGED, ArgumentStatus.NEEDS_EVIDENCE}
_CLOSED = {ArgumentStatus.RESOLVED, ArgumentStatus.WITHDRAWN}


def _normalized(text: str) -> str:
    return " ".join(normalize("NFC", text).casefold().split()).rstrip(".!?…").rstrip()


class DebateMemory:
    """Derive deterministic session state from turns in engine submission order."""

    def __init__(self, turns: tuple[DebateTurn, ...] = ()):
        self._turns: list[DebateTurn] = []
        self._latest: dict[str, DebateTurn] = {}
        self._arguments: dict[str, Argument] = {}
        self._argument_ids: dict[tuple[str, str, str], str] = {}
        self._questions: dict[str, OpenQuestion] = {}
        for turn in turns:
            self.remember(turn)

    @property
    def turns(self) -> tuple[DebateTurn, ...]:
        return tuple(self._turns)

    @property
    def latest(self) -> tuple[DebateTurn, ...]:
        return tuple(self._latest.values())

    @property
    def arguments(self) -> tuple[Argument, ...]:
        return tuple(self._arguments.values())

    @property
    def open_questions(self) -> tuple[OpenQuestion, ...]:
        return tuple(self._questions.values())

    @property
    def common_positions(self) -> tuple[str, ...]:
        if len(self._latest) < 2:
            return ()
        positions = []
        for turn in self._latest.values():
            payload = turn.payload
            assert payload is not None
            texts = {}
            for text in (payload.conclusion, *payload.claims):
                if key := _normalized(text):
                    texts.setdefault(key, text)
            positions.append(texts)
        first, *others = positions
        shared = set(first).intersection(*others)
        return tuple(text for key, text in first.items() if key in shared)

    def remember(self, turn: DebateTurn) -> None:
        self._turns.append(turn)
        payload = turn.payload
        if payload is None:
            return

        record = turn.record
        self._latest[record.agent_id] = turn
        for answer in payload.answers:
            question = self._questions.get(answer.question_id)
            if question and question.to == record.agent_id and question.round_id < record.round_id:
                del self._questions[answer.question_id]
        for index, question in enumerate(payload.questions):
            ref = question_id(turn, index)
            self._questions[ref] = OpenQuestion(
                ref, record.agent_id, question.to, question.text, record.id, record.round_id,
            )

        for update in payload.argument_updates:
            self._apply_update(record, update)
        for kind in _ARGUMENT_FIELDS:
            for text in getattr(payload, kind):
                self._remember_argument(record, kind, text)

        resolved = {_normalized(text) for text in payload.resolved}
        if resolved:
            for argument in self._arguments.values():
                if (
                    argument.agent_id == record.agent_id
                    and argument.status not in _CLOSED
                    and _normalized(argument.description) in resolved
                ):
                    self._record_version(argument, record.id, status=ArgumentStatus.RESOLVED)

    def _remember_argument(self, record: Message, kind: str, text: str) -> str:
        key = (record.agent_id, kind, _normalized(text))
        if ref := self._argument_ids.get(key):
            argument = self._arguments[ref]
            if argument.versions[-1].message_id != record.id:
                if argument.status in _CLOSED and kind in ("unresolved", "evidence_needs", "uncertainties"):
                    status = ArgumentStatus.NEEDS_EVIDENCE if kind == "evidence_needs" else ArgumentStatus.ACTIVE
                    self._record_version(argument, record.id, status=status)
                else:
                    self._record_version(argument, record.id)
            return ref

        ref = f"A{len(self._arguments) + 1}"
        status = ArgumentStatus.NEEDS_EVIDENCE if kind == "evidence_needs" else ArgumentStatus.ACTIVE
        self._argument_ids[key] = ref
        self._arguments[ref] = Argument(
            id=ref, agent_id=record.agent_id, message_id=record.id, kind=kind, description=text,
            status=status, counterargument_ids=(), revised_conclusion=None,
            versions=(ArgumentVersion(record.id, text, status),),
        )
        return ref

    def _apply_update(self, record: Message, update: ArgumentUpdate) -> None:
        argument = self._arguments.get(update.argument_id)
        if argument is None or argument.message_id == record.id:
            return
        if record.agent_id != argument.agent_id and (
            update.status not in _PEER_UPDATES or argument.status in _CLOSED
        ):
            return

        changes = {}
        if update.status is ArgumentStatus.REVISED:
            if update.text is not None:
                changes["description"] = update.text
                key = (argument.agent_id, argument.kind, _normalized(update.text))
                self._argument_ids.setdefault(key, argument.id)
            if update.revised_conclusion is not None:
                changes["revised_conclusion"] = update.revised_conclusion
        if update.status is ArgumentStatus.CHALLENGED and update.text is not None:
            ref = self._remember_argument(record, "counterarguments", update.text)
            if ref != argument.id and ref not in argument.counterargument_ids:
                changes["counterargument_ids"] = (*argument.counterargument_ids, ref)

        # A challenge by the author can repeat the target counterargument's text.
        argument = self._arguments[argument.id]
        self._record_version(argument, record.id, status=update.status, **changes)

    def _record_version(self, argument: Argument, message_id: UUID, **changes) -> None:
        current = replace(argument, **changes)
        version = ArgumentVersion(
            message_id, current.description, current.status, current.revised_conclusion,
            current.counterargument_ids,
        )
        self._arguments[argument.id] = replace(current, versions=(*argument.versions, version))
