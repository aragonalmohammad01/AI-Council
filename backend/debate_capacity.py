"""Translate model, token and USD limits into conservative context-byte ceilings."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .council_models import ModelPricing, estimate_input_tokens
from .debate_models import StopReason


@dataclass(frozen=True)
class ContextCapacity:
    limit: int
    reason: StopReason


def input_capacity(model: dict[str, Any], output_tokens: int) -> int | None:
    provider = model.get("top_provider")
    provider = provider if isinstance(provider, dict) else {}
    max_output = provider.get("max_completion_tokens")
    if type(max_output) is int and max_output > 0 and output_tokens > max_output:
        return 0
    candidates = (model.get("context_length"), provider.get("context_length"))
    limits = [value for value in candidates if type(value) is int and value > 0]
    return max(0, min(limits) - output_tokens) if limits else None


def context_capacity(
    model: dict[str, Any], system_messages: list[dict[str, str]], *,
    configured_bytes: int, output_tokens: int, token_budget: int, usd_budget: Decimal | None = None,
) -> ContextCapacity:
    base = estimate_input_tokens(system_messages)
    window = input_capacity(model, output_tokens)
    upper = configured_bytes if window is None else min(configured_bytes, window - base)
    reason = StopReason.CONTEXT_LIMIT_REACHED
    tokens_left = token_budget - output_tokens - base
    if tokens_left < upper:
        upper = tokens_left
        reason = StopReason.TOKEN_LIMIT_REACHED
    if upper < 0:
        return ContextCapacity(0, reason)
    if usd_budget is None:
        return ContextCapacity(upper, reason)

    def affordable(extra: int) -> bool:
        tokens = base + extra
        prices = ModelPricing.from_catalog(model, input_tokens=tokens)
        return prices is not None and prices.cost_for_tokens(tokens, output_tokens) <= usd_budget

    if affordable(upper):
        return ContextCapacity(upper, reason)
    if not affordable(0):
        return ContextCapacity(0, StopReason.BUDGET_LIMIT_REACHED)
    lower = 0
    while lower < upper:
        candidate = (lower + upper + 1) // 2
        if affordable(candidate):
            lower = candidate
        else:
            upper = candidate - 1
    return ContextCapacity(lower, StopReason.BUDGET_LIMIT_REACHED)


def joint_context_limit(
    quotes: list[tuple[dict[str, Any], int]], ceiling: int, output_tokens: int,
    token_budget: int, usd_budget: Decimal,
) -> int:
    """Prefer a common snapshot that all agents can reserve in parallel."""
    def affordable(extra: int) -> bool:
        total_usd = Decimal(0)
        total_tokens = 0
        for model, base in quotes:
            tokens = base + extra
            rate = ModelPricing.from_catalog(model, input_tokens=tokens)
            if rate is None:
                return False
            total_usd += rate.cost_for_tokens(tokens, output_tokens)
            total_tokens += tokens + output_tokens
        return total_usd <= usd_budget and total_tokens <= token_budget

    lower, upper = 0, ceiling
    while lower < upper:
        candidate = (lower + upper + 1) // 2
        if affordable(candidate):
            lower = candidate
        else:
            upper = candidate - 1
    return lower
