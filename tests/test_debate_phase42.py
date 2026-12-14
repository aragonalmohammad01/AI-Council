import json
import re
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

pytestmark = pytest.mark.private_replay

from backend.council import budget_snapshot
from backend.council_models import DEFAULT_AGENTS, estimate_input_tokens
from backend.debate import DebateCouncil, debate_prompt, new_record, select_working_context
from backend.debate_cli import _print_result
from backend.debate_coverage import assess_synthesis_coverage
from backend.debate_memory import DebateMemory
from backend.debate_models import DEBATE_PROFILES, DebateTurn, Question, StopReason, Synthesis
from backend.debate_synthesis import reserve_synthesis
from backend.debate_working import build_working_context
from backend.openrouter import OpenRouterClient
from test_debate import Router
from test_debate_context import Round, turn


ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "tests/fixtures/openrouter_phase42_models.json").read_text(encoding="utf-8"))
ARCHIVES = (
    "fas-4-live-2026-12-04-7b21c4e4.json",
    "fas-4.1-live-2026-12-04-699fa52b.json",
)


def _round_quote(council, question, round_id, context):
    session_id = uuid4()
    return tuple(council._plan(
        agent, new_record(session_id, agent.id, round_id, ()),
        debate_prompt(agent, round_id, question, context, council.agents, council.settings.output_tokens),
        CATALOG[agent.model_id],
    ) for agent in council.agents)


@pytest.mark.parametrize("filename", ARCHIVES)
def test_replay_archived_advanced_without_network(filename):
    archive = json.loads((ROOT / "reports" / filename).read_text(encoding="utf-8"))
    question = archive["question"]
    result = archive["result"]
    assert all(sha256(content.encode()).hexdigest() == digest
               for digest, content in archive["snapshots_by_sha256"].items())
    rounds = tuple(tuple(DebateTurn.model_validate_json(json.dumps(item)) for item in row)
                   for row in result["rounds"])
    settings = DEBATE_PROFILES["advanced"]
    council = DebateCouncil(None, settings=settings)
    first = _round_quote(council, question, 1, None)[0].record
    reserve, _ = reserve_synthesis(
        settings, CATALOG[council.synthesizer.model_id], first_call_usd=first.estimated_cost_usd,
        first_call_tokens=first.estimated_input_tokens + settings.output_tokens,
    )
    assert reserve is not None
    memory = DebateMemory()
    sizes = [len(question.encode())]
    round_quotes = [sum(call.record.estimated_cost_usd for call in _round_quote(council, question, 1, None))]
    for next_round, row in enumerate(rounds, start=2):
        for turn in row:
            memory.remember(turn)
        history = [turn.record for turn in memory.turns]
        hard, joint, preferred = council._working_capacity(
            question, next_round, CATALOG, history, reserve.usd, reserve.tokens,
        )
        context, ceiling = select_working_context(question, memory, preferred, joint, hard.limit)
        assert context.byte_count <= ceiling <= settings.context_bytes
        assert context.omitted_protected == 0
        assert context.sha256 == build_working_context(question, memory, ceiling).sha256
        calls = _round_quote(council, question, next_round, context)
        assert all(call is not None for call in calls)
        quoted = sum(call.record.estimated_cost_usd for call in calls)
        available = budget_snapshot(settings.budget_usd, tuple(history), (), None, held_usd=reserve.usd).available_usd
        assert quoted <= available
        sizes.append(context.byte_count)
        round_quotes.append(quoted)

    synthesis, messages = reserve.prepare(question, memory, StopReason.MAX_ROUNDS_REACHED)
    assert synthesis.omitted_protected == 0
    assert estimate_input_tokens(messages) + settings.output_tokens <= reserve.tokens
    previously_omitted = archive.get("verification", {}).get("omitted_synthesis_protected_details", [])
    for detail in previously_omitted:
        assert detail["id"] in synthesis.argument_owners or detail["id"] in synthesis.visible_question_recipients

    historical = (
        Synthesis.model_validate_json(json.dumps(result["synthesis"]))
        if result["synthesis"] else Synthesis(
            direct_answer="Lokalt test av underlag utan arkiverad syntes.", strongest_arguments=(),
            shared_conclusions=(), disagreements=(), alternatives=(), uncertainties=(), verification_needed=(),
        )
    )
    coverage = assess_synthesis_coverage(memory, historical, synthesis)
    assert len(coverage.important) > 0
    assert not coverage.not_transmitted
    assert len(coverage.missing) == len(coverage.important)
    print(filename, "sizes", sizes, "synthesis", synthesis.byte_count,
          "previous omissions preserved", len(previously_omitted),
          "of those shortened", sum(item["id"] in synthesis.compressed_arguments for item in previously_omitted),
          "issue IDs", len(coverage.important),
          "next maximum reservations", [str(call.record.estimated_cost_usd) for call in calls],
          "available", available, "synthesis reserve", reserve.usd,
          "historical-input reservations", sum(round_quotes))


def test_context_ceiling_allocates_less_when_future_calls_are_pending():
    settings = replace(DEBATE_PROFILES["deep"], budget_usd=Decimal("3"))
    council = DebateCouncil(None, settings=settings)
    held = Decimal("0.15")
    question = "Hur påverkas budgeten för historik?"
    early, early_joint, early_share = council._working_capacity(question, 2, CATALOG, [], held, 48000)
    late, late_joint, late_share = council._working_capacity(question, 20, CATALOG, [], held, 48000)
    assert 0 < early_share < early_joint == late_joint <= early.limit == late.limit <= settings.context_bytes
    assert late_share == late_joint
    context, used_limit = select_working_context(question, DebateMemory(), early_share, early_joint, early.limit)
    assert context.byte_count < used_limit == early_share


def test_retrieval_uses_references_and_keeps_full_registry_and_original_turns():
    source = turn(
        1, "chatgpt", Round.ANALYSIS, "Följ upp föreningens medlemmar.",
        claims=("Jämför deltagande mellan medlemsgrupper.", "Välj marinblå kulör.", "Fåglar flyttar söderut.",
                "Följ upp vilka som slutar."),
        questions=(Question(to="claude", text="Hur påverkas medlemsgrupper?"),),
        unresolved=("En närvarolista säger inget om tillhörighet.",),
    )
    latest = turn(
        2, "claude", Round.REVIEW, "Utvärdera resultat för medlemsgrupper.",
        argument_refs=("A2",),
    )
    memory = DebateMemory((source, latest))
    view = build_working_context("Hur jämför vi medlemsgrupper inom föreningen?", memory, 24000)
    decisions = {entry.argument_id: entry for entry in view.retrieval}
    assert decisions["A1"].selected and decisions["A1"].reason == "topic_overlap"
    assert decisions["A2"].selected and decisions["A2"].reason == "argument_reference"
    assert not decisions["A3"].selected and decisions["A3"].reason == "low_relevance"
    assert decisions["A4"].selected and decisions["A5"].selected
    assert view.visible_question_recipients == {f"{source.record.id}:0": "claude"}
    assert memory.turns == (source, latest)
    assert memory.arguments[0].versions[0].message_id == source.record.id
    assert view.content == build_working_context("Hur jämför vi medlemsgrupper inom föreningen?", memory, 48000).content


class GrowingRouter(Router):
    def __call__(self, request):
        response = super().__call__(request)
        if request.method == "GET":
            return response
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        match = re.search(r"Runda (\d+)", system)
        if match is None:
            return response
        round_id = int(match[1])
        agent = next(agent.id for agent in DEFAULT_AGENTS if body["model"] == agent.model_id)
        data = response.json()
        payload = {
            "conclusion": f"{agent} föreslår medlemsförsök {round_id}, där lokala grupper jämför olika kontaktvägar.",
            "claims": [
                f"Medlemsförsök {round_id}/{index} av {agent}. "
                + ("Återbesök, ansvarig kontaktperson och utvärdering per medlemsgrupp. " * (1 + index))
                for index in range(2 + round_id % 4)
            ],
            "counterarguments": [
                f"Risk för ändrad mätmetod i medlemsförsök {round_id}/{index} ({agent}). "
                + ("Följ upp vilka som avstår och om urvalet påverkas av årstiden. " * (1 + index))
                for index in range(1 + round_id % 3)
            ],
        }
        data["choices"][0]["message"]["content"] = json.dumps(payload, ensure_ascii=False)
        return httpx.Response(200, json=data)


@pytest.mark.parametrize(("profile", "rounds"), [("advanced", 5), ("expert", 10), ("deep", 20)])
def test_realistic_growing_working_context_over_all_rounds(profile, rounds, capsys):
    settings = DEBATE_PROFILES[profile]
    router = GrowingRouter()
    question = "Hur kan en förening välkomna och följa upp varje medlemsgrupp?"
    with OpenRouterClient("mock-key", transport=httpx.MockTransport(router)) as client:
        result = DebateCouncil(client, settings=settings).run(question, allow_paid=True)
    assert result.stop_reason is StopReason.MAX_ROUNDS_REACHED
    assert len(result.rounds) == rounds
    assert len(router.calls) == result.session.call_count == rounds * 3 + 1
    assert all(turn.payload for turn in result.full_history)
    assert len(result.arguments) > rounds * 12
    assert result.synthesis_coverage is not None
    assert result.synthesis_coverage.missing
    assert result.incomplete
    _print_result(result, "mock-key")
    output = capsys.readouterr().out
    assert "Resultatet är ofullständigt." in output
    assert "Viktiga poster som saknar hänvisning i syntesen" in output
    for issue in result.synthesis_coverage.missing:
        assert f"[{issue.id}] {issue.text}" in output
    for audit in result.context_audit:
        offset = (audit.round_id - 1) * 3 if audit.round_id else rounds * 3
        group = router.calls[offset:offset + (3 if audit.round_id else 1)]
        assert {sha256(call["messages"][1]["content"].encode()).hexdigest() for call in group} == {audit.sha256}
        assert audit.byte_count <= audit.byte_limit
        assert audit.omitted_protected == 0
    last_debate = result.context_audit[-2]
    assert any(item.selected and item.reason == "topic_overlap" for item in last_debate.retrieval)
    assert any(not item.selected and item.reason == "retrieval_limit" for item in last_debate.retrieval)
    print(profile, [audit.byte_count for audit in result.context_audit],
          len(result.arguments), len(result.synthesis_coverage.important))
