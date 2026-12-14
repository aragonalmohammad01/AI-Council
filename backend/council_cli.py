"""PowerShell-friendly terminal interface for the two-round AI Council."""

import argparse
import signal
import sys
from dataclasses import replace
from threading import Event

from .council import Council
from .council_models import (
    DEFAULT_AGENTS,
    PROFILES,
    Agent,
    BudgetSnapshot,
    Message,
    Round,
    Session,
    SessionStatus,
    Settings,
)
from .openrouter import OpenRouterClient, OpenRouterError, amount, load_api_key


ROUND_LABELS = {
    Round.ANALYSIS: "Självständig analys",
    Round.REVIEW: "Kollegial granskning",
}
SESSION_LABELS = {
    SessionStatus.COMPLETE: "Klar",
    SessionStatus.PARTIAL: "Ofullständig",
    SessionStatus.BUDGET_STOPPED: "Stoppad av kostnadskontrollen",
    SessionStatus.CANCELLED: "Avbruten",
}


def safe_text(text: str, api_key: str) -> str:
    if api_key:
        text = text.replace(api_key, "[skyddad]")
    return "".join(character for character in text if character.isprintable() or character in "\n\t")


def print_message(message: Message, agent: Agent, api_key: str) -> None:
    print(f"\n{ROUND_LABELS[message.round_id]} · {agent.name} ({safe_text(agent.model_id, api_key)})")
    if message.elapsed_seconds is not None:
        usage = message.usage
        counts = " / ".join(
            str(count) if count is not None else "saknas"
            for count in (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
        )
        cost = f"{usage.cost_usd:f} USD" if usage.cost_usd is not None else "kostnad saknas"
        print(f"{message.elapsed_seconds:.3f} s · token in / ut / totalt {counts} · {cost}")
    if message.content:
        print(safe_text(message.content, api_key))
    if message.finish_reason:
        print(f"Avslutsorsak · {safe_text(message.finish_reason, api_key)}")
    if message.issue:
        print(safe_text(message.issue, api_key))


def print_budget(agent: Agent, round_id: Round, snapshot: BudgetSnapshot) -> None:
    print(
        f"Budget · {agent.name} · runda {round_id.value} · "
        f"Faktiskt debiterat {snapshot.spent_usd:f} USD · "
        f"Reserverat {snapshot.reserved_usd:f} USD · "
        f"Tillgängligt {snapshot.available_usd:f} USD · "
        f"Nästa anrop uppskattas till {snapshot.next_cost_usd:f} USD",
        flush=True,
    )


def print_summary(session: Session) -> None:
    print(f"\n{SESSION_LABELS[session.status]} · session {session.id}")
    print(f"Total svarstid {session.elapsed_seconds:.3f} s · {session.call_count} av 6 genereringsanrop")
    print(
        "Rapporterade token in / ut / totalt "
        f"{session.prompt_tokens} / {session.completion_tokens} / {session.total_tokens}"
    )
    print(
        f"Faktiskt debiterat {session.cost_usd:f} USD · Reserverat {session.reserved_usd:f} USD · "
        f"Tillgängligt {session.available_usd:f} USD · Sessionsbudget {session.budget_usd:f} USD"
    )
    if session.unreported_cost_calls:
        print(
            f"Debitering saknas för {session.unreported_cost_calls} anrop. "
            f"Rapporterad kostnad plus kvarhållna reservationer {session.committed_usd:f} USD."
        )


def profile_settings(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[str, Settings]:
    overrides = args.output_tokens is not None or args.budget_usd is not None
    profile = args.profile or ("custom" if overrides else "standard")
    if profile != "custom":
        if overrides:
            parser.error("Egna budget- och tokengränser kräver profilen Custom.")
        return profile, PROFILES[profile]

    standard = PROFILES["standard"]
    output = args.output_tokens
    budget_text = args.budget_usd
    if args.profile == "custom":
        if output is None:
            try:
                output = int(input("Utdatagräns per anrop » ").strip())
            except ValueError:
                parser.error("Utdatagränsen måste vara ett positivt heltal.")
        if budget_text is None:
            budget_text = input("Sessionsbudget i USD » ").strip()
    budget = amount(budget_text.replace(",", ".")) if budget_text is not None else standard.budget_usd
    if budget is None:
        parser.error("Sessionsbudgeten måste vara ett ändligt, icke-negativt belopp.")
    try:
        return profile, Settings(
            output_tokens=output if output is not None else standard.output_tokens, budget_usd=budget,
        )
    except ValueError as exc:
        parser.error(str(exc))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kör AI Councils två rundor från terminalen.")
    parser.add_argument(
        "--profile", type=str.casefold, choices=(*PROFILES, "custom"),
        help="Diskussionsprofil, normalt Standard (1 500 utdatatoken och 0,25 USD).",
    )
    parser.add_argument("--budget-usd", metavar="USD", help="Egen sessionsbudget i USD.")
    parser.add_argument("--output-tokens", type=int, help="Egen utdatagräns per anrop.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP-timeout i sekunder per fas.")
    for agent in DEFAULT_AGENTS:
        parser.add_argument(f"--{agent.id}-model", default=agent.model_id, help=f"Modell-ID för {agent.name}.")
    args = parser.parse_args(argv)
    if not 0 < args.timeout < float("inf"):
        parser.error("Ange en positiv, ändlig timeout.")
    if any(not getattr(args, f"{agent.id}_model").strip() for agent in DEFAULT_AGENTS):
        parser.error("Modell-ID får inte vara tomt.")
    agents = tuple(
        replace(agent, model_id=getattr(args, f"{agent.id}_model").strip())
        for agent in DEFAULT_AGENTS
    )
    agents_by_id = {agent.id: agent for agent in agents}

    try:
        profile, settings = profile_settings(parser, args)
        question = input("Skriv din fråga » ").strip()
        if not question:
            print("Ingen fråga angavs.", file=sys.stderr)
            return 1
        print(
            f"{profile.title()} · sessionsbudget {settings.budget_usd:f} USD · upp till 6 anrop · "
            f"{settings.output_tokens} utdatatoken per anrop"
        )
        print("Agenter " + ", ".join(agent.name for agent in agents))
        print("Budgeten bygger på lokala reservationer. OpenRouter rapporterar den faktiska debiteringen.")
        if input("Godkänner du att köra sessionen med den här budgeten? Skriv ja » ").strip().casefold() != "ja":
            print("Ingen session startades.")
            return 0
    except (EOFError, KeyboardInterrupt):
        print("\nIngen session startades.")
        return 130

    cancel = Event()
    previous_handler = signal.signal(signal.SIGINT, lambda *_: cancel.set())
    try:
        api_key = (load_api_key() or "").strip()
        if not api_key:
            print("OPENROUTER_API_KEY saknas.", file=sys.stderr)
            return 1
        if api_key in question:
            print("Frågan innehåller API-nyckeln och kan inte skickas.", file=sys.stderr)
            return 1
        if any(api_key in agent.model_id for agent in agents):
            print("Ett modell-ID innehåller API-nyckeln och kan inte användas.", file=sys.stderr)
            return 1
        print(f"\nFråga · {safe_text(question, api_key)}")
        with OpenRouterClient(api_key, timeout=args.timeout) as client:
            session = Council(client, agents=agents, settings=settings).run(
                question, allow_paid=True, cancel=cancel,
                on_start=lambda agent, round_id: print(
                    f"{agent.name} ({safe_text(agent.model_id, api_key)}) arbetar · runda {round_id.value}",
                    flush=True,
                ),
                on_message=lambda message: print_message(message, agents_by_id[message.agent_id], api_key),
                on_budget=print_budget,
                on_draining=lambda: print(
                    "\nAvbrott begärt. Väntar på redan skickade anrop.", flush=True,
                ),
            )
        print_summary(session)
        if session.status is SessionStatus.CANCELLED:
            return 130
        return int(session.status is not SessionStatus.COMPLETE)
    except OpenRouterError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("Den lokala konfigurationen kunde inte läsas.", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    raise SystemExit(main())
