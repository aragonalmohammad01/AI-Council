import json
from pathlib import Path
from hashlib import sha256
import pytest
from decimal import Decimal

from backend.debate_cli import _arguments, _settings
from backend.debate_models import DEBATE_PROFILES, DebateSettings
from tests.test_debate import Router, run


def test_explicit_standard_settings_win():
    args = _arguments().parse_args(['--profile', 'standard', '--rounds', '2',
        '--output-tokens', '900', '--budget-usd', '0.12', '--max-total-tokens', '19000',
        '--research-searches', '2', '--synthesis-context-bytes', '5000'])
    _, settings = _settings(args)
    assert (settings.rounds, settings.output_tokens, settings.budget_usd,
            settings.total_tokens, settings.synthesis_context_bytes) == (2, 900, Decimal('0.12'), 19000, 5000)
    assert args.research_searches == 2
    assert DEBATE_PROFILES['standard'].rounds == 3


def test_actual_requests_stop_at_six_and_send_evaluation(capsys):
    router = Router()
    result = run(router, settings=DebateSettings(rounds=2), allow_paid=True)
    debate = [c for c in router.calls if 'SYNTES' not in c['messages'][0]['content']]
    synthesis = [c for c in router.calls if 'SYNTES' in c['messages'][0]['content']]
    assert len(debate) == 6 and len(synthesis) == 1
    brief = json.loads(synthesis[0]['messages'][1]['content'])['evaluation']
    assert set(('common_conclusions', 'strong_arguments', 'minority_or_unsupported',
                'conflicts', 'evidence_assessments', 'unresolved')) <= brief.keys()
    assert result.consensus_transmitted
    assert 'rounds=2' in capsys.readouterr().out


def test_omission_is_reported_and_synthesis_still_runs():
    router = Router()
    result = run(router, settings=DebateSettings(rounds=1, total_tokens=8000), allow_paid=True)
    assert result.synthesis is not None
    assert not result.consensus_transmitted
    assert 'omitted' in result.consensus_delivery_note
    call = router.calls[-1]
    assert 'evaluation' not in json.loads(call['messages'][1]['content'])


def test_zero_budget_dispatches_nothing():
    router = Router()
    result = run(router, settings=DebateSettings(rounds=2, budget_usd=Decimal(0)), allow_paid=True)
    assert not router.calls
    assert not result.consensus_transmitted


@pytest.mark.private_replay
def test_archived_phase6_brief_replays_without_mutating_archive():
    from backend.debate_models import DebateTurn, StopReason
    from backend.debate_memory import DebateMemory
    from backend.consensus import evaluate_memory, build_consensus
    from backend.debate_working import build_synthesis_context
    path = Path('reports/fas-6-live-2026-12-18.json')
    original = path.read_bytes()
    archive = json.loads(original)['result']
    memory = DebateMemory(tuple(DebateTurn.model_validate_json(json.dumps(t))
        for row in archive['rounds'] for t in row))
    result = build_consensus(evaluate_memory(memory))
    brief = {'common_conclusions': result.common_conclusions,
             'unresolved': result.unresolved, 'minority_or_unsupported': result.minority_or_unsupported[:3]}
    context = build_synthesis_context(archive['session']['question'], memory, 24000,
                                     StopReason.BUDGET_LIMIT_REACHED, evaluation=brief)
    assert json.loads(context.content)['evaluation']['minority_or_unsupported']
    assert sha256(path.read_bytes()).digest() == sha256(original).digest()
