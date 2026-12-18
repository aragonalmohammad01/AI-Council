from decimal import Decimal

from backend.model_statistics import ModelStatistics


def test_model_statistics_accumulates_operational_observations_without_ranking():
    stats = ModelStatistics()
    stats.record("claude", usable=True, schema_error=False, timeout=False, truncated=True,
                 evidence_contributions=2, corrected_arguments=1, tokens=120, cost=Decimal("0.02"), latency=1.5)
    stats.record("claude", usable=False, schema_error=True, timeout=False, truncated=False,
                 evidence_contributions=0, corrected_arguments=0, tokens=30, cost=Decimal("0.01"), latency=0.5)
    row = stats.for_model("claude")
    assert row.usable_answers == 1 and row.schema_errors == 1
    assert row.truncations == 1 and row.evidence_contributions == 2
    assert row.tokens == 150 and row.cost == Decimal("0.03") and row.latency == 2.0
    assert not hasattr(stats, "ranking")
