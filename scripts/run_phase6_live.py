"""Run one approved phase 6 live session and save a secret-free report."""

from __future__ import annotations

import json
import sys
from contextlib import ExitStack
from dataclasses import fields, is_dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from threading import Event
from uuid import UUID

# Direct execution puts `scripts/` on sys.path; add the repository root before
# importing project modules so the runner behaves like `python -m` invocations.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import load_local_setting
from backend.council_models import DEFAULT_AGENTS, Agent
from backend.debate import DebateCouncil
from backend.debate_models import DEBATE_PROFILES
from backend.openrouter import OpenRouterClient, load_api_key
from backend.research_exa import ExaResearchProvider
from backend.research_models import ResearchLimits
from backend.research_provider import PublicDocumentReader


QUESTION = "Vilken arkitektur ger bäst spårbarhet och återställning för en distribuerad arbetskö med minst två samtidiga konsumenter?"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
REPORT_JSON = REPORTS / "fas-6.1-live-2026-12-18.json"
REPORT_MD = REPORTS / "fas-6.1-live-2026-12-18.md"


def _safe(value, secrets: tuple[str, ...]):
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, (Decimal, UUID)):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return _safe(value.value, secrets)
    if hasattr(value, "model_dump"):
        return _safe(value.model_dump(mode="json"), secrets)
    if is_dataclass(value):
        return {field.name: _safe(getattr(value, field.name), secrets) for field in fields(value)}
    if isinstance(value, dict):
        return {_safe(str(key), secrets): _safe(item, secrets) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_safe(item, secrets) for item in value]
    return value


def main() -> int:
    key = (load_api_key() or "").strip()
    exa_key = (load_local_setting("EXA_API_KEY") or "").strip()
    if not key:
        raise SystemExit("OPENROUTER_API_KEY saknas.")
    # The approved live profile caps this run at two rounds even though the
    # reusable Standard profile keeps a broader three-round default.
    settings = replace(DEBATE_PROFILES["standard"], rounds=2, output_tokens=1500, budget_usd=Decimal("0.25"))
    events: list[dict] = []
    secrets = (key, exa_key)

    def event(kind: str, **data) -> None:
        events.append({"kind": kind, **data})

    agents: tuple[Agent, ...] = DEFAULT_AGENTS
    with ExitStack() as stack:
        client = stack.enter_context(OpenRouterClient(key))
        provider = stack.enter_context(ExaResearchProvider(exa_key)) if exa_key else None
        reader = PublicDocumentReader() if provider else None
        council = DebateCouncil(
            client, settings=settings, agents=agents, research_provider=provider,
            document_reader=reader,
            research_limits=ResearchLimits(max_rounds=2, max_searches=2, usd=Decimal("0.04")),
        )
        result = council.run(
            QUESTION, allow_paid=True, cancel=Event(),
            on_start=lambda agent, round_id: event("start", agent=agent.id, round_id=round_id),
            on_turn=lambda turn: event("turn", agent=turn.record.agent_id, round_id=turn.record.round_id,
                                       status=turn.record.status, validation_errors=turn.validation_errors),
            on_decision=lambda round_id, decision: event("decision", round_id=round_id,
                                                         reason=decision.reason, detail=decision.detail),
            on_budget=lambda agent, round_id, state: event("budget", agent=agent.id, round_id=round_id,
                                                           state=state),
            on_research=lambda kind, item: event("research", research_kind=kind, item=item),
        )

    encoded = _safe({
        "phase": 6,
        "question": QUESTION,
        "profile": "standard",
        "settings": settings,
        "result": result,
        "events": events,
    }, secrets)
    REPORT_JSON.write_text(json.dumps(encoded, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# AI Council 1.0 – Fas 6 live-utvärdering",
        "",
        f"Fråga: {QUESTION}",
        "Profil: Standard · högst två rundor · budget 0,25 USD · högst två Exa-sökningar",
        "",
        f"- Stopporsak: `{result.stop_reason.value}`",
        f"- Genomförda rundor: {len(result.rounds)}",
        f"- Genereringsanrop: {result.session.call_count}",
        f"- Token: {result.session.total_tokens}",
        f"- AI-kostnad: {result.session.cost_usd}",
        f"- Total kostnad inklusive forskning: {result.total_spent_usd}",
        f"- Svarstid: {result.session.elapsed_seconds:.3f} sekunder",
        f"- Validerade argumentbedömningar: {len(result.argument_assessments)}",
        f"- Konsensusobjekt: {'ja' if result.consensus is not None else 'nej'}",
        "",
        "## Gemensamt slutsvar",
        "",
        result.synthesis.direct_answer if result.synthesis else "Ingen giltig syntes; se lokal fallback och JSON-logg.",
        "",
        "## Lokal maskinläsbar logg",
        "",
        f"`{REPORT_JSON.name}` innehåller fullständiga svar, valideringsresultat, evidens, argumentbedömningar, konsensus, modellstatistik och budgethändelser. API-nycklar filtreras bort.",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT_MD), "log": str(REPORT_JSON), "stop_reason": result.stop_reason.value,
                      "rounds": len(result.rounds), "calls": result.session.call_count,
                      "cost": str(result.total_spent_usd), "elapsed": result.session.elapsed_seconds}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
