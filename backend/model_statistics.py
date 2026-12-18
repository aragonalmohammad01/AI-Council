"""Per-run operational statistics; intentionally no persistent ranking."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass
class ModelStat:
    usable_answers: int = 0
    schema_errors: int = 0
    timeouts: int = 0
    truncations: int = 0
    evidence_contributions: int = 0
    corrected_arguments: int = 0
    tokens: int = 0
    cost: Decimal = Decimal("0")
    latency: float = 0.0


class ModelStatistics:
    def __init__(self) -> None:
        self._rows: dict[str, ModelStat] = {}

    def record(self, model: str, *, usable: bool, schema_error: bool, timeout: bool,
               truncated: bool, evidence_contributions: int, corrected_arguments: int,
               tokens: int, cost: Decimal, latency: float) -> None:
        row = self._rows.setdefault(model, ModelStat())
        row.usable_answers += int(usable)
        row.schema_errors += int(schema_error)
        row.timeouts += int(timeout)
        row.truncations += int(truncated)
        row.evidence_contributions += max(0, evidence_contributions)
        row.corrected_arguments += max(0, corrected_arguments)
        row.tokens += max(0, tokens)
        row.cost += cost
        row.latency += max(0.0, latency)

    def for_model(self, model: str) -> ModelStat:
        return self._rows.get(model, ModelStat())

    def snapshot(self) -> dict[str, ModelStat]:
        return {key: ModelStat(**vars(value)) for key, value in self._rows.items()}
