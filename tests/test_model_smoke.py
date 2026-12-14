import json
from decimal import Decimal
from functools import partial

import httpx
import pytest

from backend import test_models
from backend.openrouter import OpenRouterClient


@pytest.fixture
def catalog():
    return [
        {
            "id": model,
            "pricing": {"prompt": "0.000002", "completion": "0.000012", "request": "0"},
            "reasoning": {"supported_efforts": ["high", "none", "low"]},
        }
        for model in test_models.MODEL_IDS
    ]


@pytest.fixture
def mock_api(monkeypatch, catalog):
    requests = []

    def handle(request):
        requests.append(request)
        if request.method == "GET" and request.url.path == "/api/v1/models":
            return httpx.Response(200, json={"data": catalog})
        if request.method == "GET" and request.url.path == "/api/v1/key":
            return httpx.Response(200, json={"data": {}})
        if request.method == "POST" and request.url.path == "/api/v1/chat/completions":
            return httpx.Response(200, json={
                "choices": [{"message": {}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 100, "total_tokens": 125,
                          "cost": 0.00125},
            })
        pytest.fail(f"Unexpected request: {request.method} {request.url.path}")

    monkeypatch.setattr(
        test_models, "OpenRouterClient", partial(OpenRouterClient, transport=httpx.MockTransport(handle))
    )
    monkeypatch.setattr(test_models, "load_api_key", lambda: "mock-key")
    return requests


def test_default_invocation_only_estimates(mock_api, capsys):
    assert test_models.main([]) == 0
    result = capsys.readouterr().out.splitlines()[-1]
    assert result == "Uppskattad total: 0.003900 USD"
    assert [request.method for request in mock_api] == ["GET"]


def test_price_increase_stops_before_charging(mock_api, capsys):
    assert test_models.main(["--approved-estimate-usd", "0.0038"]) == 1
    assert "överstiger godkänd uppskattning" in capsys.readouterr().err
    assert [request.method for request in mock_api] == ["GET"]


def test_lowest_catalogued_reasoning_effort(catalog):
    estimates = test_models.estimate_models(catalog)
    assert len(estimates) == 3
    assert all(estimate.cost == Decimal("0.0013") for estimate in estimates)
    assert all(estimate.reasoning_effort == "none" for estimate in estimates)


def test_approved_calls_report_metered_usage_even_when_no_answer_is_returned(mock_api, capsys):
    assert test_models.main(["--approved-estimate-usd", "0.0039"]) == 1
    assert [request.method for request in mock_api] == ["GET", "GET", "POST", "POST", "POST"]
    bodies = [json.loads(request.content) for request in mock_api[2:]]
    assert [body["model"] for body in bodies] == list(test_models.MODEL_IDS)
    for body in bodies:
        assert body["messages"] == [{
            "role": "user",
            "content": "Vad är din främsta styrka som AI-assistent? Svara kort på svenska.",
        }]
        assert body["max_completion_tokens"] == 100
        assert body["reasoning"] == {"effort": "none", "exclude": True}

    output = capsys.readouterr().out
    assert output.count("Token in / ut / totalt: 25 / 100 / 125") == 3
    assert output.count("Faktisk kostnad: 0.00125 USD") == 3
    assert output.count("Modellen returnerade inget synligt svar.") == 3
    assert "Total faktisk kostnad: 0.00375 USD" in output
    assert "mock-key" not in output
