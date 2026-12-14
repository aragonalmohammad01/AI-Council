"""Interactive entry point for the autonomous multi-round debate."""

import argparse
import signal
import sys
from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal
from threading import Event

from .council_cli import safe_text as _safe_text
from .config import load_local_setting
from .council_models import DEFAULT_AGENTS, Agent, BudgetSnapshot
from .debate import DebateCouncil, DebateResult
from .debate_models import DEBATE_PROFILES, DebateSettings, DebateTurn, RoundDecision, StopReason
from .debate_synthesis import LocalSummary
from .openrouter import OpenRouterClient, OpenRouterError, amount, load_api_key
from .research_exa import ExaResearchProvider
from .research_models import (
    AttributedReview, Evidence, QueryDecision, ResearchLimits, ResearchRequest, ResearchResult, ResearchSource,
    SourceAssessmentRecord,
)
from .research_provider import PublicDocumentReader


def safe_text(text: str, keys: str | tuple[str, ...]) -> str:
    for key in (keys,) if isinstance(keys, str) else keys:
        text = _safe_text(text, key)
    return text


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kör AI Councils autonoma debatt och separata syntes.")
    parser.add_argument("--profile", type=str.casefold, choices=(*DEBATE_PROFILES, "custom"))
    parser.add_argument("--rounds", type=int, help="Debattrundor i Custom, 1–20.")
    parser.add_argument("--output-tokens", type=int, help="Utdatatoken per anrop i Custom.")
    parser.add_argument("--budget-usd", help="Sessionsbudget i Custom.")
    parser.add_argument("--max-seconds", type=float, help="Maximal tid för sessionen, normalt 600 s.")
    parser.add_argument("--max-total-tokens", type=int, help="Sessionens tokengräns, normalt 1 000 000.")
    parser.add_argument("--context-bytes", type=int, help="Övre gräns för arbetskontext, 24 000 byte i Standard.")
    parser.add_argument("--synthesis-context-bytes", type=int, help="Övre gräns för synteskontext, 16 000 byte i Standard.")
    parser.add_argument("--synthesis-model", help="Modell-ID för syntesen, normalt ChatGPT:s valda modell.")
    parser.add_argument("--research", choices=("exa",), help="Aktivera extern sökning och hämtning efter godkännande.")
    parser.add_argument("--research-budget-usd", default="0.05", help="Forskningsutrymme inom sessionsbudgeten.")
    parser.add_argument("--research-rounds", type=int, default=3, help="Högst antal forskningsomgångar.")
    parser.add_argument("--research-searches", type=int, default=6, help="Högst antal sökanrop.")
    parser.add_argument("--research-documents", type=int, default=12, help="Högst antal dokumenthämtningar.")
    for agent in DEFAULT_AGENTS:
        parser.add_argument(f"--{agent.id}-model", default=agent.model_id, help=f"Modell-ID för {agent.name}.")
    return parser


def _settings(args: argparse.Namespace) -> tuple[str, DebateSettings]:
    custom_values = (args.rounds, args.output_tokens, args.budget_usd)
    has_custom_values = any(value is not None for value in custom_values)
    profile = args.profile or ("custom" if has_custom_values else "standard")
    if profile != "custom" and has_custom_values:
        raise ValueError("Anpassad budget, tokengräns och antal rundor kräver Custom.")
    settings = DEBATE_PROFILES.get(profile, DebateSettings())
    updates = {
        key: value for key, value in {
            "seconds": args.max_seconds, "total_tokens": args.max_total_tokens,
            "context_bytes": args.context_bytes,
            "synthesis_context_bytes": args.synthesis_context_bytes,
        }.items() if value is not None
    }
    if profile == "custom":
        rounds, output, budget = custom_values
        if args.profile == "custom":
            rounds = rounds if rounds is not None else int(input("Maximalt antal rundor (1–20) » "))
            output = output if output is not None else int(input("Utdatatoken per anrop » "))
            budget = budget if budget is not None else input("Budget i USD » ")
        if budget is not None:
            parsed = amount(budget.replace(",", "."))
            if parsed is None:
                raise ValueError("Budgeten måste vara ett ändligt, icke-negativt belopp.")
            updates["budget_usd"] = parsed
        if rounds is not None:
            updates["rounds"] = rounds
        if output is not None:
            updates["output_tokens"] = output
    return profile, replace(settings, **updates)


def _print_turn(turn: DebateTurn, agent: Agent, previous: dict[str, str], key: str | tuple[str, ...]) -> None:
    record = turn.record
    name = safe_text(agent.name, key)
    print(f"\nRunda {record.round_id} · {name} · {record.status.value}")
    if record.elapsed_seconds is not None:
        print(f"{record.elapsed_seconds:.3f} s")
    if record.usage.total_tokens is not None:
        print(f"{record.usage.total_tokens} token")
    if record.usage.cost_usd is not None:
        print(f"Debiterat {record.usage.cost_usd:f} USD")
    if record.issue:
        print(safe_text(record.issue, key))
    if turn.ignored_fields:
        print(f"Ignorerade extrafält · {safe_text(', '.join(turn.ignored_fields), key)}")
    for error in turn.validation_errors:
        print(f"Validering · {safe_text(error, key)}")
    for note in turn.normalizations:
        print(f"Normalisering · {safe_text(note, key)}")
    payload = turn.payload
    if payload is None:
        if record.content:
            print("Råsvar")
            print(safe_text(record.content, key))
        return
    old_conclusion = previous.get(agent.id)
    label = "Ändrad slutsats" if old_conclusion and old_conclusion != payload.conclusion else "Slutsats"
    print(f"{label} · {safe_text(payload.conclusion, key)}")
    previous[agent.id] = payload.conclusion
    for title, items in (
        ("Argument", payload.claims), ("Motargument", payload.counterarguments),
        ("Olösta frågor eller motsägelser", payload.unresolved),
        ("Evidensbehov", payload.evidence_needs), ("Osäkerheter", payload.uncertainties),
    ):
        for item in items:
            print(f"{title} · {safe_text(item, key)}")
    for question in payload.questions:
        print(f"{name} → {safe_text(question.to, key)} · {safe_text(question.text, key)}")
    for answer in payload.answers:
        print(f"Svar på {safe_text(answer.question_id, key)} · {safe_text(answer.text, key)}")


def _print_budget(agent: Agent, round_id: int, state: BudgetSnapshot) -> None:
    label = f"Runda {round_id}" if round_id else "Syntes"
    print(
        f"{label} · {agent.name} · faktiskt debiterat {state.spent_usd:f} USD · "
        f"reserverat {state.reserved_usd:f} USD · återstår {state.available_usd:f} USD · "
        f"nästa anrop {state.next_cost_usd:f} USD", flush=True,
    )


def _print_result(result: DebateResult, key: str | tuple[str, ...]) -> None:
    session = result.session
    print(f"\nAvslutsorsak · {result.stop_reason.value}")
    print(
        f"{len(result.rounds)} rundor · {session.call_count} genereringsanrop · "
        f"{session.total_tokens} rapporterade token · {session.elapsed_seconds:.3f} s"
    )
    print(
        f"Faktiskt debiterat {session.cost_usd:f} USD · okänd debitering för "
        f"{session.unreported_cost_calls} anrop · kvarhållet {session.reserved_usd:f} USD · "
        f"återstår {result.total_available_usd:f} USD för sessionen"
    )
    print(
        f"Syntesens förhandsreservation {result.synthesis_reservation_usd:f} USD · "
        f"{result.synthesis_reservation_bytes} kontextbyte"
    )
    for audit in result.context_audit:
        stage = f"Runda {audit.round_id}" if audit.round_id else "Syntes"
        print(f"{stage} · {audit.byte_count}/{audit.byte_limit} kontextbyte · SHA-256 {audit.sha256}")
        if audit.compressed_arguments or audit.omitted_arguments or audit.omitted_protected or audit.compressed_conclusions:
            print(
                f"Förkortade argument {len(audit.compressed_arguments)} · "
                f"förkortade slutsatser {len(audit.compressed_conclusions)} · "
                f"utelämnade argument {len(audit.omitted_arguments)} · "
                f"utelämnade skyddade poster {audit.omitted_protected}"
            )
    if result.incomplete:
        print("Resultatet är ofullständigt.")
    if result.research is not None:
        research = result.research
        print(f"Forskning · {research.rounds} omgångar · {research.searches} sökningar · {research.documents} hämtningar")
        print(f"Forskningsdebitering {research.spent_usd:f} USD · kvarhållet {research.reserved_usd:f} USD "
              f"· sammanlagd rapporterad debitering {result.total_spent_usd:f} USD")
        if research.documents:
            print(f"Dokumentdata · {research.document_bytes_accounted} byte · {research.linked_documents} länkföljningar")
        if research.evidence_gaps:
            print("Evidensbehov · " + safe_text(", ".join(
                f"{item.claim_id} {item.status}" for item in research.evidence_gaps
            ), key))
        for item in research.limitations:
            print(f"Forskningsbegränsning · {safe_text(item, key)}")
        for error in result.source_reference_errors:
            print(f"Felaktig källhänvisning · {safe_text(error, key)}")
        if result.citation_audit is not None:
            for item in result.citation_audit.limitations:
                print(f"Källstöd · {safe_text(item, key)}")
            if result.citation_audit.missing_claims:
                print(f"Utan tillräckligt källstöd · {safe_text(', '.join(result.citation_audit.missing_claims), key)}")
    if result.synthesis_issue:
        print(safe_text(result.synthesis_issue, key))
    if result.synthesis_ignored_fields:
        print(f"Ignorerade syntesfält · {safe_text(', '.join(result.synthesis_ignored_fields), key)}")
    for error in result.synthesis_validation_errors:
        print(f"Syntesvalidering · {safe_text(error, key)}")
    for title, items in (
        ("Olösta invändningar i protokollet", result.unresolved),
        ("Kvarvarande evidensbehov i protokollet", result.evidence_needs),
    ):
        for item in items:
            print(f"{title} · {safe_text(item, key)}")
    if len({text.casefold() for _, text in result.latest_conclusions}) > 1:
        print("Agenternas senaste formuleringar")
        for agent_id, conclusion in result.latest_conclusions:
            print(f"- {safe_text(agent_id, key)} · {safe_text(conclusion, key)}")
    if result.synthesis is None:
        if result.fallback is not None:
            _print_fallback(result.fallback, key)
        if result.synthesis_record and result.synthesis_record.content:
            print("Syntesens råsvar")
            print(safe_text(result.synthesis_record.content, key))
        return
    synthesis = result.synthesis
    title = "Gemensamt svar · otillräckligt verifierat" if result.citation_audit and result.citation_audit.preliminary else "Preliminärt gemensamt svar"
    print(f"\n{title}")
    print(safe_text(synthesis.direct_answer, key))
    for question in result.open_questions:
        print(f"Obesvarad till {safe_text(question.to, key)} · {safe_text(question.text, key)}")
    for title, items in (
        ("Viktigaste argument", synthesis.strongest_arguments),
        ("Gemensamma slutsatser", synthesis.shared_conclusions),
        ("Kvarvarande oenigheter", synthesis.disagreements),
        ("Alternativa lösningar", synthesis.alternatives),
        ("Osäkerheter", synthesis.uncertainties),
        ("Behöver extern verifiering", synthesis.verification_needed),
        ("Motstridig evidens", synthesis.conflicting_evidence),
        ("Forskningsbegränsningar i slutsvaret", synthesis.research_limitations),
    ):
        if items:
            print(title)
            for item in items:
                print(f"- {safe_text(item, key)}")
    if result.research is not None:
        cited = {item.source_id for item in synthesis.source_citations}
        print("Källregister · hämtning och hänvisning granskas separat")
        for source in result.research.sources:
            if source.id in cited or source.status == "fetched":
                print(safe_text(f"- {source.id} · {source.title or source.url} · {source.url} · {source.status}", key))
        if result.citation_audit is not None:
            for match in result.citation_audit.citation_matches:
                print(safe_text(f"Citat · {match.source_id}/{match.evidence_id} · {match.status}", key))
                if match.reference_only and match.original_text is not None:
                    print(safe_text(match.original_text, key))
    coverage = result.synthesis_coverage
    if coverage is not None:
        print(f"Syntesen hänvisade till {len(coverage.covered)}/{len(coverage.important)} viktiga poster i relevanta avsnitt.")
        for title, issues in (
            ("Viktiga poster som saknar hänvisning i syntesen", coverage.missing),
            ("Viktiga poster som saknades i syntesunderlaget", coverage.not_transmitted),
        ):
            if issues:
                print(title)
                for issue in issues:
                    print(f"- [{safe_text(issue.id, key)}] {safe_text(issue.text, key)}")
        if coverage.invalid_references:
            print(f"Ogiltiga syntesreferenser · {safe_text(', '.join(coverage.invalid_references), key)}")
    print(f"Debatten avslutades med {result.stop_reason.value}.")


def _print_research(kind: str, item: object, key: str, available, extra_key: str = "") -> None:
    if isinstance(item, ResearchRequest):
        message = f"{item.agent_id} · {item.id} · {item.claim_id} · {item.need.claim}"
    elif isinstance(item, QueryDecision):
        labels = {"searched": "söker", "deferred": "sparar till komplettering", "reused": "återanvänder",
                  "blocked": "stoppad", "correction_pending": "planerar korrigering"}
        message = f"{item.request_id} · {labels.get(item.action, item.action)} · {item.query} · {' '.join(item.reasons)}"
    elif isinstance(item, SourceAssessmentRecord):
        message = f"{item.source_id} · {item.claim_id} · {item.status} · {' '.join(item.reasons)}"
    elif isinstance(item, ResearchSource):
        message = f"{item.id} · {item.title or item.url} · {item.status}"
    elif isinstance(item, Evidence):
        message = f"{item.id} · {item.source_id} · {item.claim_id} · {item.claim_support} · {item.source_relevance}"
    elif isinstance(item, AttributedReview):
        message = f"{item.agent_id} bedömer {item.review.evidence_id} som {item.review.relation} · {item.review.reasoning}"
    elif isinstance(item, ResearchResult):
        message = (f"Debiterat {item.spent_usd:f} USD · reserverat {item.reserved_usd:f} USD · "
                   f"återstående sessionsutrymme {available - item.committed_usd:f} USD")
    else:
        message = str(item)
    if extra_key:
        message = message.replace(extra_key, "[skyddad]")
    print(f"Forskning · {safe_text(message, key)}", flush=True)


def _print_fallback(summary: LocalSummary, key: str | tuple[str, ...]) -> None:
    print("\nOfullständig lokal sammanställning · inget verifierat gemensamt AI-svar")
    print(
        f"{summary.stop_reason.value} · {summary.rounds} rundor · {summary.cost_usd:f} USD debiterat · "
        f"{summary.unreported_costs} anrop med okänd debitering"
    )
    for agent, conclusion in summary.conclusions:
        print(f"{safe_text(agent, key)} · {safe_text(conclusion, key)}")
    if not summary.common_positions:
        print("Inga ordagrant gemensamma ståndpunkter kunde fastställas i de senaste giltiga svaren.")
    for label, items in (
        ("Gemensam ståndpunkt", summary.common_positions),
        ("Kvarvarande oenighet", summary.disagreements),
        ("Evidensbehov", summary.evidence_needs),
    ):
        for item in items:
            print(f"{label} · {safe_text(item, key)}")
    for _, recipient, question in summary.unanswered:
        print(f"Obesvarad till {safe_text(recipient, key)} · {safe_text(question, key)}")


def main(argv: list[str] | None = None) -> int:
    parser = _arguments()
    args = parser.parse_args(argv)
    try:
        profile, settings = _settings(args)
        research_budget = amount(args.research_budget_usd.replace(",", "."))
        if research_budget is None:
            raise ValueError("Ange en giltig forskningsbudget.")
        research_limits = ResearchLimits(
            max_rounds=args.research_rounds, max_searches=args.research_searches,
            max_documents=args.research_documents, usd=min(research_budget, settings.budget_usd),
        )
        agents = tuple(
            replace(agent, model_id=getattr(args, f"{agent.id}_model").strip()) for agent in DEFAULT_AGENTS
        )
        if any(not agent.model_id for agent in agents) or (
            args.synthesis_model is not None and not args.synthesis_model.strip()
        ):
            raise ValueError("Modell-ID får inte vara tomt.")
        question = input("Skriv din fråga » ").strip()
        if not question:
            raise ValueError("Frågan får inte vara tom.")
        tokens = f"{settings.output_tokens:,}".replace(",", " ")
        print(
            f"{profile.title()} · högst {settings.rounds} rundor · {tokens} utdatatoken per anrop · "
            f"budget {settings.budget_usd:f} USD"
        )
        print(f"Högst {settings.rounds * 3} debattanrop och ett syntesanrop.")
        if args.research:
            print(f"Exa Lite · högst {research_limits.max_searches} sökningar och "
                  f"{research_limits.max_documents} publika dokument · forskningsbudget {research_limits.usd:f} USD "
                  "inom sessionens budget. Relevanta sökfraser kan skickas till Exa.")
        if input("Godkänner du den planerade kostnaden? Skriv ja » ").strip().casefold() != "ja":
            print("Ingen debatt startades.")
            return 0
    except (EOFError, KeyboardInterrupt):
        print("\nIngen debatt startades.")
        return 130
    except ValueError as exc:
        parser.error(str(exc))

    cancel = Event()
    old_handler = signal.signal(signal.SIGINT, lambda *_: cancel.set())
    try:
        key = (load_api_key() or "").strip()
        if not key:
            print("OPENROUTER_API_KEY saknas.", file=sys.stderr)
            return 1
        synthesis_model = (args.synthesis_model or agents[0].model_id).strip()
        if key in question or key in synthesis_model or any(key in agent.model_id for agent in agents):
            print("Frågan eller modell-ID innehåller API-nyckeln och kan inte användas.", file=sys.stderr)
            return 1

        print(f"\nFråga · {safe_text(question, key)}")
        previous: dict[str, str] = {}
        roster = {agent.id: agent for agent in agents}

        def working(agent: Agent, round_id: int) -> None:
            stage = f"Runda {round_id}/{settings.rounds}" if round_id else "Syntes"
            print(f"{stage} · {agent.name} ({safe_text(agent.model_id, key)}) arbetar", flush=True)

        def decision(round_id: int, value: RoundDecision) -> None:
            print(f"Rundbeslut · {value.reason or 'FORTSÄTTER'} · {value.detail}", flush=True)

        with ExitStack() as stack:
            client = stack.enter_context(OpenRouterClient(key))
            extra_key = (load_local_setting("EXA_API_KEY") or "").strip() if args.research else ""
            if args.research and (not extra_key or any(not 33 <= ord(char) <= 126 for char in extra_key)):
                print("EXA_API_KEY saknas eller har ogiltigt format.", file=sys.stderr)
                return 1
            if extra_key and any(extra_key in value for value in (question, synthesis_model, *(a.model_id for a in agents))):
                print("Frågan eller modell-ID innehåller API-nyckeln och kan inte användas.", file=sys.stderr)
                return 1
            provider = stack.enter_context(ExaResearchProvider(extra_key)) if args.research else None
            secrets = (key, extra_key)
            reader = PublicDocumentReader() if provider else None
            available_at_research = settings.budget_usd

            def research_event(kind, item):
                nonlocal available_at_research
                if kind == "available" and isinstance(item, Decimal):
                    available_at_research = item
                    return
                _print_research(kind, item, key, available_at_research, extra_key)

            result = DebateCouncil(
                client, settings=settings, agents=agents, synthesis_model=synthesis_model,
                research_provider=provider, document_reader=reader, research_limits=research_limits,
            ).run(
                question, allow_paid=True, cancel=cancel, on_start=working, on_decision=decision,
                on_budget=_print_budget, on_turn=lambda turn: _print_turn(turn, roster[turn.record.agent_id], previous, secrets),
                on_research=research_event,
                on_draining=lambda: print("Debatten avbröts med anrop som fortfarande pågick.", flush=True),
            )
        _print_result(result, secrets)
        return 130 if result.stop_reason is StopReason.CANCELLED else int(result.incomplete)
    except OpenRouterError as exc:
        print(safe_text(str(exc), key), file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("Den lokala konfigurationen kunde inte läsas.", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, old_handler)


if __name__ == "__main__":
    raise SystemExit(main())
