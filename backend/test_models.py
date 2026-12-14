"""Estimate or run the three OpenRouter model checks from the repository root."""

import argparse
import sys
from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter
from typing import Any

from backend.openrouter import (
    OpenRouterClient,
    OpenRouterError,
    OpenRouterHTTPError,
    OpenRouterResponseError,
    amount,
    load_api_key,
    token_count,
)

MODEL_IDS = (
    "openai/gpt-5.6-terra",
    "anthropic/claude-sonnet-4.6",
    "google/gemini-3.8-flash",
)
QUESTION = "Vad är din främsta styrka som AI-assistent? Svara kort på svenska."
OUTPUT_LIMIT = 100
ESTIMATED_INPUT = 50


@dataclass(frozen=True)
class ModelEstimate:
    model: str
    cost: Decimal
    reasoning_effort: str | None


def estimate_models(catalog: list[dict[str, Any]]) -> list[ModelEstimate]:
    models = {entry["id"]: entry for entry in catalog}
    estimates = []
    for model in MODEL_IDS:
        if model not in models:
            raise OpenRouterResponseError(f"{model} saknas i OpenRouters katalog.")
        entry = models[model]
        prices = entry.get("pricing")
        if not isinstance(prices, dict):
            raise OpenRouterResponseError(f"Prisuppgifter saknas för {model}.")
        input_price = amount(prices.get("prompt"))
        output_price = amount(prices.get("completion"))
        request_price = amount(prices.get("request", 0))
        if input_price is None or output_price is None or request_price is None:
            raise OpenRouterResponseError(f"Ogiltiga prisuppgifter för {model}.")
        reasoning = entry.get("reasoning")
        supported = reasoning.get("supported_efforts") if isinstance(reasoning, dict) else None
        supported = supported if isinstance(supported, list) else []
        effort = next(
            (level for level in ("none", "minimal", "low") if level in supported),
            None,
        )
        cost = ESTIMATED_INPUT * input_price + OUTPUT_LIMIT * output_price + request_price
        estimates.append(ModelEstimate(model, cost, effort))
    return estimates


def run_live(client: OpenRouterClient, estimates: list[ModelEstimate]) -> int:
    client.check_key()
    costs = []
    failures = 0
    for estimate in estimates:
        start = perf_counter()
        try:
            reply = client.chat_completion(
                model=estimate.model,
                messages=[{"role": "user", "content": QUESTION}],
                max_completion_tokens=OUTPUT_LIMIT,
                allow_paid=True,
                reasoning_effort=estimate.reasoning_effort,
            )
        except OpenRouterError as exc:
            print(f"{estimate.model} ({perf_counter() - start:.3f} s) | {exc}", file=sys.stderr)
            failures += 1
            if isinstance(exc, OpenRouterHTTPError) and exc.status_code in (401, 402):
                print("Återstående anrop avbröts på grund av nyckel- eller kreditfel.", file=sys.stderr)
                break
            continue
        elapsed = perf_counter() - start

        choice = reply["choices"][0]
        answer = choice["message"].get("content")
        print(f"\n{estimate.model} | {elapsed:.3f} s")
        has_answer = isinstance(answer, str) and bool(answer.strip())
        print(answer.strip() if has_answer else "Modellen returnerade inget synligt svar.")
        if choice.get("finish_reason") == "length":
            print("Modellen nådde utdatagränsen.")

        usage = reply.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt = token_count(usage.get("prompt_tokens"))
        completion = token_count(usage.get("completion_tokens"))
        total = token_count(usage.get("total_tokens"))
        cost = amount(usage.get("cost"))
        counts = " / ".join(
            str(count) if count is not None else "saknas"
            for count in (prompt, completion, total)
        )
        print(f"Token in / ut / totalt: {counts}")
        if cost is None:
            print("Faktisk kostnad saknas i OpenRouter-svaret.")
        else:
            costs.append(cost)
            print(f"Faktisk kostnad: {cost:f} USD")
        over_limit = completion is not None and completion > OUTPUT_LIMIT
        if over_limit:
            print(f"OpenRouter rapporterade fler än {OUTPUT_LIMIT} utdatatoken.")
        if not has_answer or None in (prompt, completion, total, cost) or over_limit:
            failures += 1

    if costs:
        label = (
            "Total faktisk kostnad" if len(costs) == len(estimates)
            else "Delsumma för rapporterade kostnader"
        )
        print(f"\n{label}: {sum(costs, Decimal(0)):f} USD")
    return int(failures > 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Beräkna kostnaden för tre OpenRouter-modelltest.")
    parser.add_argument("--approved-estimate-usd", metavar="USD", help="Kör testen efter godkänd uppskattning.")
    args = parser.parse_args(argv)
    budget = amount(args.approved_estimate_usd)
    if args.approved_estimate_usd is not None and budget is None:
        parser.error("--approved-estimate-usd kräver ett icke-negativt belopp i USD.")

    try:
        with OpenRouterClient() as client:
            estimates = estimate_models(client.list_models())
        total = sum((estimate.cost for estimate in estimates), Decimal(0))
        print(f"Katalogpris för {ESTIMATED_INPUT} antagna in- och högst {OUTPUT_LIMIT} utdatatoken per modell")
        for estimate in estimates:
            print(f"{estimate.model}: {estimate.cost:f} USD")
        print(f"Uppskattad total: {total:f} USD")
        if budget is None:
            return 0
        if total > budget:
            print("Katalogpriset överstiger godkänd uppskattning.", file=sys.stderr)
            return 1
        with OpenRouterClient(load_api_key()) as client:
            return run_live(client, estimates)
    except OpenRouterError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("Den lokala konfigurationen kunde inte läsas.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
