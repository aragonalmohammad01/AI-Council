from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from backend import webapp
from backend.webapp import WebSessionStatus, app


def wait_for_events(client: TestClient, session_id: str) -> dict:
    for _ in range(50):
        state = client.get(f"/api/sessions/{session_id}").json()
        if state["done"]:
            return state
        time.sleep(0.01)
    raise AssertionError("demo session did not finish")


def test_health_profiles_and_model_catalog_are_local() -> None:
    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok", "mode": "local"}
        profiles = client.get("/api/profiles").json()
        assert {item["id"] for item in profiles} == {"quick", "standard", "advanced", "expert", "deep"}
        assert client.get("/api/models").json()[0]["model_id"] == "openai/gpt-5.6-terra"


def test_demo_uses_explicit_session_overrides_and_never_requires_paid_access() -> None:
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "Hur testar jag en kö?", "profile": "standard", "demo": True,
            "rounds": 2, "output_tokens": 512, "budget_usd": "0.10",
            "research_enabled": False, "max_searches": 0, "research_budget_usd": "0",
        })
        assert response.status_code == 202
        body = response.json()
        assert body["config"]["rounds"] == 2
        assert body["config"]["max_debate_calls"] == 6
        state = wait_for_events(client, body["session_id"])
        assert state["result"]["demo"] is True
        assert state["status"] == WebSessionStatus.COMPLETED.value
        assert any(item["type"] == "consensus" for item in state["events"])
        assert state["events"][-1]["type"] == "session_completed"
        assert all(item["demo"] for item in state["events"])


def test_paid_live_session_is_disabled_without_server_gate() -> None:
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "Betalt?", "profile": "standard", "demo": False, "allow_paid": True,
            "research_enabled": False, "max_searches": 0, "research_budget_usd": "0",
        })
        assert response.status_code == 403
        assert "avstängda" in response.json()["detail"]


def test_research_requires_a_search_limit() -> None:
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "Forskning", "demo": True, "research_enabled": True,
            "max_searches": 0, "research_budget_usd": "0.04",
        })
        assert response.status_code == 422


def test_custom_profile_accepts_bounded_explicit_values() -> None:
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "Custom", "profile": "custom", "demo": True,
            "rounds": 4, "output_tokens": 900, "budget_usd": "0.30",
        })
        assert response.status_code == 202
        assert response.json()["config"]["rounds"] == 4
        assert response.json()["config"]["max_debate_calls"] == 12


def test_sse_stream_contains_named_backend_events_and_export_is_redacted() -> None:
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={"question": "Visa händelser", "demo": True})
        session_id = response.json()["session_id"]
        state = wait_for_events(client, session_id)
        with client.stream("GET", f"/api/sessions/{session_id}/events") as stream:
            body = "".join(stream.iter_text())
        assert "event: session_started" in body
        assert "event: consensus" in body
        assert "event: synthesis" in body
        exported = client.get(f"/api/sessions/{session_id}/export")
        assert exported.status_code == 200
        assert "OPENROUTER_API_KEY" not in exported.text
        json.loads(exported.text)


def test_stop_is_idempotent_for_completed_demo() -> None:
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={"question": "Stop", "demo": True})
        session_id = response.json()["session_id"]
        wait_for_events(client, session_id)
        assert client.post(f"/api/sessions/{session_id}/stop").status_code == 200


def test_unhandled_worker_failure_is_terminal_and_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_worker(task) -> None:
        task.emit("session_started", {"session_id": str(task.id)})
        task.emit("model_started", {"agent_id": "chatgpt", "model": "synthetic"})
        raise RuntimeError("synthetic backend failure")

    monkeypatch.setattr(webapp, "run_live", broken_worker)
    monkeypatch.setenv("AICOUNCIL_ALLOW_PAID_SESSIONS", "1")
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "FelsÃ¶kning", "demo": False, "allow_paid": True,
        })
        assert response.status_code == 202
        state = wait_for_events(client, response.json()["session_id"])
        assert state["status"] == WebSessionStatus.PARTIAL.value
        assert state["error"] == "synthetic backend failure"
        assert state["error_details"]["exception_type"] == "RuntimeError"
        assert state["diagnostics"]["calls_started"] == 1
        assert state["diagnostics"]["models_contacted"] == ["synthetic"]
        assert state["status"] != WebSessionStatus.READY.value
        assert any(item["type"] == "error" for item in state["events"])


def test_failure_without_progress_is_failed_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_worker(task) -> None:
        raise ValueError("synthetic initialization failure")

    monkeypatch.setattr(webapp, "run_live", broken_worker)
    monkeypatch.setenv("AICOUNCIL_ALLOW_PAID_SESSIONS", "1")
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "Init", "demo": False, "allow_paid": True,
        })
        state = wait_for_events(client, response.json()["session_id"])
        assert state["status"] == WebSessionStatus.FAILED.value
        assert state["error_details"]["stage"] == "worker"
        assert state["diagnostics"]["calls_started"] == 0


def test_partial_state_preserves_cost_diagnostics_and_replayable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_after_response(task) -> None:
        task.emit("session_started", {"session_id": str(task.id)})
        task.emit("model_started", {"agent_id": "claude", "model": "mock/claude"})
        task.emit("model_response", {
            "agent_id": "claude",
            "record": {
                "status": "complete", "reserved_usd": "0.03",
                "usage": {"cost_usd": "0.02", "total_tokens": 40},
            },
        })
        raise TimeoutError("synthetic timeout after response")

    monkeypatch.setattr(webapp, "run_live", broken_after_response)
    monkeypatch.setenv("AICOUNCIL_ALLOW_PAID_SESSIONS", "1")
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "Replay", "demo": False, "allow_paid": True,
        })
        session_id = response.json()["session_id"]
        state = wait_for_events(client, session_id)
        assert state["status"] == WebSessionStatus.PARTIAL.value
        assert state["diagnostics"]["confirmed_cost_usd"] == "0.02"
        assert state["diagnostics"]["reserved_cost_usd"] == "0"
        assert state["diagnostics"]["unknown_cost_calls"] == 0
        assert client.get(f"/api/sessions/{session_id}/events").status_code == 200
        assert any(item["type"] == "model_response" for item in state["events"])
        assert any(item["type"] == "error" for item in state["events"])


def test_unknown_debit_keeps_reservation_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    def unknown_cost_worker(task) -> None:
        task.emit("model_started", {"agent_id": "gemini", "model": "mock/gemini"})
        task.emit("model_response", {
            "agent_id": "gemini", "record": {"reserved_usd": "0.04", "usage": {}},
        })
        raise RuntimeError("provider disconnected before billing was reported")

    monkeypatch.setattr(webapp, "run_live", unknown_cost_worker)
    monkeypatch.setenv("AICOUNCIL_ALLOW_PAID_SESSIONS", "1")
    with TestClient(app) as client:
        response = client.post("/api/sessions", json={
            "question": "Okänd debitering", "demo": False, "allow_paid": True,
        })
        state = wait_for_events(client, response.json()["session_id"])
        assert state["status"] == WebSessionStatus.PARTIAL.value
        assert state["diagnostics"]["reserved_cost_usd"] == "0.04"
        assert state["diagnostics"]["unknown_cost_calls"] == 1
