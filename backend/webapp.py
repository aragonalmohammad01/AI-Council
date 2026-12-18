"""Local FastAPI application for the AI Council graphical interface.

The web layer is deliberately thin: DebateCouncil remains the only debate
engine.  This module owns validation, background execution, SSE event delivery
and a clearly labelled, cost-free demo session.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import fields, is_dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from enum import Enum, StrEnum
from pathlib import Path
from queue import Empty, Queue
from threading import Event, RLock
from time import monotonic
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import load_local_setting
from .council_models import DEFAULT_AGENTS, Agent, BudgetSnapshot
from .debate import DebateCouncil
from .debate_models import DEBATE_PROFILES, DebateSettings, DebateTurn, RoundDecision
from .openrouter import OpenRouterClient, load_api_key
from .research_exa import ExaResearchProvider
from .research_models import ResearchLimits
from .research_provider import PublicDocumentReader


ProfileName = Literal["quick", "standard", "advanced", "expert", "deep", "custom"]


class WebSessionStatus(StrEnum):
    """Authoritative lifecycle exposed by the web API."""

    READY = "READY"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    CONNECTION_LOST = "CONNECTION_LOST"


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=20_000)
    profile: ProfileName = "standard"
    demo: bool = True
    allow_paid: bool = False
    rounds: int | None = Field(default=None, ge=1, le=20)
    output_tokens: int | None = Field(default=None, ge=1, le=20_000)
    budget_usd: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=6)
    research_enabled: bool = False
    max_searches: int = Field(default=0, ge=0, le=20)
    research_budget_usd: Decimal = Field(default=Decimal("0"), ge=0, max_digits=12, decimal_places=6)
    models: dict[str, str] = Field(default_factory=dict)
    synthesis_model: str | None = None

    @field_validator("question")
    @classmethod
    def non_blank_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Frågan får inte vara tom.")
        return value

    @field_validator("models")
    @classmethod
    def safe_model_overrides(cls, value: dict[str, str]) -> dict[str, str]:
        allowed = {agent.id for agent in DEFAULT_AGENTS}
        if set(value) - allowed:
            raise ValueError("Okänd agent i modellinställningen.")
        if any(not isinstance(model, str) or not model.strip() or len(model) > 200 for model in value.values()):
            raise ValueError("Modell-ID måste vara en kort, icke-tom text.")
        return {key: model.strip() for key, model in value.items()}


class EffectiveConfig(BaseModel):
    profile: str
    rounds: int
    output_tokens: int
    budget_usd: str
    max_debate_calls: int
    max_searches: int
    research_budget_usd: str
    synthesis_calls: int = 1
    demo: bool


class SessionTask:
    def __init__(self, request: SessionRequest, config: EffectiveConfig) -> None:
        self.id = uuid4()
        self.request = request
        self.config = config
        self.cancel = Event()
        self.done = Event()
        self.created = monotonic()
        self._lock = RLock()
        self._condition = threading.Condition(self._lock)
        self.events: list[dict[str, Any]] = []
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self.error_details: dict[str, Any] | None = None
        self.status = WebSessionStatus.READY
        self._diagnostics: dict[str, Any] = {
            "calls_started": 0,
            "calls_reported": 0,
            "models_contacted": [],
            "confirmed_cost_usd": Decimal("0"),
            "research_confirmed_cost_usd": Decimal("0"),
            "reported_total_cost_usd": None,
            "reserved_cost_usd": Decimal("0"),
            "research_reserved_cost_usd": Decimal("0"),
            "unknown_cost_calls": 0,
            "unknown_research_cost_events": 0,
            "research_events": 0,
            "last_event_id": 0,
        }

    def mark_running(self) -> None:
        with self._lock:
            if self.status is WebSessionStatus.READY:
                self.status = WebSessionStatus.RUNNING

    def has_progress(self) -> bool:
        with self._lock:
            return any(event["type"] in {
                "session_started", "round_started", "model_started", "model_response", "research",
            } for event in self.events)

    @staticmethod
    def _decimal(value: Any) -> Decimal | None:
        try:
            return Decimal(str(value)) if value is not None else None
        except Exception:
            return None

    def _observe(self, kind: str, payload: Any) -> None:
        """Collect redacted, provider-agnostic diagnostics for recovery and cost review."""
        if not isinstance(payload, dict):
            return
        if kind == "model_started":
            self._diagnostics["calls_started"] += 1
            model = payload.get("model")
            if isinstance(model, str) and model not in self._diagnostics["models_contacted"]:
                self._diagnostics["models_contacted"].append(model)
        elif kind == "model_response":
            self._diagnostics["calls_reported"] += 1
            record = payload.get("record") if isinstance(payload.get("record"), dict) else payload
            usage = record.get("usage") if isinstance(record, dict) else None
            usage = usage if isinstance(usage, dict) else {}
            cost = self._decimal(usage.get("cost_usd"))
            reserved = self._decimal(record.get("reserved_usd")) if isinstance(record, dict) else None
            if cost is not None:
                self._diagnostics["confirmed_cost_usd"] += cost
            if reserved is not None and cost is None:
                self._diagnostics["reserved_cost_usd"] += reserved
                self._diagnostics["unknown_cost_calls"] += 1
        elif kind == "budget":
            snapshot = payload.get("snapshot")
            if isinstance(snapshot, dict):
                reserved = self._decimal(snapshot.get("reserved_usd"))
                if reserved is not None:
                    self._diagnostics["reserved_cost_usd"] = reserved
        elif kind == "research":
            self._diagnostics["research_events"] += 1
            item = payload.get("item") if isinstance(payload.get("item"), dict) else payload
            cost = self._decimal(item.get("cost_usd") or item.get("spent_usd"))
            reserved = self._decimal(item.get("reserved_usd") or item.get("committed_usd"))
            if cost is not None:
                self._diagnostics["research_confirmed_cost_usd"] += cost
                self._diagnostics["confirmed_cost_usd"] += cost
            elif reserved is not None:
                self._diagnostics["research_reserved_cost_usd"] += reserved
                self._diagnostics["reserved_cost_usd"] += reserved
                self._diagnostics["unknown_research_cost_events"] += 1
        elif kind == "session_completed":
            self._diagnostics["reported_total_cost_usd"] = payload.get("cost_usd")

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            snapshot = dict(self._diagnostics)
            snapshot["models_contacted"] = list(self._diagnostics["models_contacted"])
            snapshot["remaining_budget_usd"] = str(
                Decimal(self.config.budget_usd) - Decimal(str(snapshot["confirmed_cost_usd"]))
                - Decimal(str(snapshot["reserved_cost_usd"]))
            )
            return to_jsonable(snapshot)

    def emit(self, kind: str, payload: Any = None) -> None:
        serializable = to_jsonable(payload)
        event = {
            "id": len(self.events) + 1,
            "type": kind,
            "timestamp": datetime.now().astimezone().isoformat(),
            "demo": self.request.demo,
            "payload": redact(serializable),
        }
        with self._condition:
            self._observe(kind, serializable)
            self._diagnostics["last_event_id"] = event["id"]
            self.events.append(event)
            self._condition.notify_all()

    def wait_for_events(self, cursor: int, timeout: float = 0.5) -> list[dict[str, Any]]:
        with self._condition:
            if cursor >= len(self.events) and not self.done.is_set():
                self._condition.wait(timeout)
            return self.events[cursor:]

    def finish(
        self, result: Any = None, error: str | None = None,
        *, status: WebSessionStatus | None = None, error_details: dict[str, Any] | None = None,
    ) -> None:
        with self._condition:
            self.result = redact(to_jsonable(result)) if result is not None else None
            self.error = error
            if status is not None:
                self.status = status
            elif error is not None:
                self.status = WebSessionStatus.PARTIAL if self.has_progress() else WebSessionStatus.FAILED
            elif self.status is WebSessionStatus.RUNNING:
                self.status = WebSessionStatus.COMPLETED
            self.error_details = redact(to_jsonable(error_details)) if error_details else None
            self.done.set()
            self._condition.notify_all()


class SessionManager:
    def __init__(self) -> None:
        self._tasks: dict[UUID, SessionTask] = {}
        self._lock = RLock()

    def create(self, request: SessionRequest, config: EffectiveConfig) -> SessionTask:
        task = SessionTask(request, config)
        with self._lock:
            self._tasks[task.id] = task
        return task

    def get(self, session_id: UUID) -> SessionTask:
        with self._lock:
            task = self._tasks.get(session_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Sessionen hittades inte.")
        return task

    def has_active_paid(self) -> bool:
        with self._lock:
            return any(not task.request.demo and not task.done.is_set() for task in self._tasks.values())


def to_jsonable(value: Any) -> Any:
    """Convert engine dataclasses without ever serializing a client object."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (Decimal, UUID)):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        return to_jsonable(value.model_dump(mode="python"))
    if is_dataclass(value):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    return str(value)


def redact(value: Any) -> Any:
    """Defence in depth: provider secrets never enter SSE or export responses."""
    secrets = tuple(secret for name in ("OPENROUTER_API_KEY", "EXA_API_KEY")
                    if (secret := load_local_setting(name) or ""))
    if not secrets:
        return value
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    return value


def effective_config(request: SessionRequest) -> EffectiveConfig:
    base = DEBATE_PROFILES.get(request.profile, DebateSettings())
    updates: dict[str, Any] = {}
    for name in ("rounds", "output_tokens", "budget_usd"):
        value = getattr(request, name)
        if value is not None:
            updates[name] = value
    settings = replace(base, **updates)
    max_searches = request.max_searches if request.research_enabled else 0
    research_budget = min(request.research_budget_usd, settings.budget_usd) if request.research_enabled else Decimal(0)
    return EffectiveConfig(
        profile=request.profile,
        rounds=settings.rounds,
        output_tokens=settings.output_tokens,
        budget_usd=str(settings.budget_usd),
        max_debate_calls=min(settings.rounds * 3, 60),
        max_searches=max_searches,
        research_budget_usd=str(research_budget),
        demo=request.demo,
    )


def settings_from(request: SessionRequest) -> DebateSettings:
    base = DEBATE_PROFILES.get(request.profile, DebateSettings())
    updates = {name: getattr(request, name) for name in ("rounds", "output_tokens", "budget_usd")
               if getattr(request, name) is not None}
    return replace(base, **updates)


def agents_from(request: SessionRequest) -> tuple[Agent, ...]:
    return tuple(replace(agent, model_id=request.models.get(agent.id, agent.model_id)) for agent in DEFAULT_AGENTS)


def demo_session(task: SessionTask) -> None:
    """Emit deterministic, visibly synthetic events for UI testing."""
    task.emit("session_started", {"message": "DEMO MODE – inga OpenRouter- eller Exa-anrop görs."})
    task.emit("effective_config", task.config)
    conclusions = {
        "chatgpt": "DEMO: En append-only-logg ger stark replay och spårbarhet när historik är ett hårt krav.",
        "claude": "DEMO: PostgreSQL med SKIP LOCKED är ofta proportionerligt för små transaktionella arbetsköer.",
        "gemini": "DEMO: Välj mellan logg och databas utifrån replay, retention, RPO/RTO och driftkomplexitet.",
    }
    for round_id in range(1, min(task.config.rounds, 2) + 1):
        task.emit("round_started", {"round": round_id, "max_rounds": task.config.rounds})
        for agent in DEFAULT_AGENTS:
            if task.cancel.is_set():
                task.emit("session_cancelled", {"reason": "Användaren stoppade demoläget."})
                task.finish({"status": "cancelled", "demo": True}, status=WebSessionStatus.CANCELLED)
                return
            task.emit("model_started", {"agent_id": agent.id, "model": agent.model_id, "round": round_id})
            payload = {
                "conclusion": conclusions[agent.id],
                "claims": ["DEMO: Detta är syntetiskt testdata."],
                "counterarguments": ["DEMO: Alternativet kan vara bättre vid andra krav."],
                "unresolved": ["DEMO: RPO/RTO och retention måste fastställas."],
                "uncertainties": ["DEMO: Ingen extern källa har använts."],
            }
            task.emit("model_response", {"agent_id": agent.id, "round": round_id, "status": "complete", "payload": payload})
        task.emit("round_decision", {"round": round_id, "reason": "DEMO_CONTINUES" if round_id < 2 else "DEMO_READY_FOR_SYNTHESIS"})
    task.emit("argument_evaluation", {"demo": True, "message": "DEMO: argumentbedömning simulerad."})
    task.emit("consensus", {
        "demo": True,
        "common_conclusions": ["DEMO: kraven avgör valet."],
        "minority_arguments": ["DEMO: PostgreSQL kan vara bättre för små arbetsköer."],
        "conflicts": ["DEMO: loggplattform kontra transaktionell databas."],
        "unresolved": ["DEMO: RPO/RTO, retention och leveranssemantik."],
        "transmitted": True,
    })
    task.emit("synthesis_started", {"demo": True})
    answer = "DEMO-SVAR: Välj en append-only-logg när replay och flera konsumentgrupper är centrala. Välj PostgreSQL med SKIP LOCKED när arbetskön är liten och jobbstatusen redan är transaktionell. Verifiera beslutet med RPO/RTO, retention, idempotens och restore-tester."
    task.emit("synthesis", {"demo": True, "direct_answer": answer, "uncertainties": ["DEMO: Ingen extern faktagranskning."]})
    task.emit("session_completed", {"status": "complete", "demo": True, "cost_usd": "0.00", "tokens": 0, "elapsed_seconds": 0.1})
    task.finish(
        {"status": "complete", "demo": True, "cost_usd": "0.00", "tokens": 0, "answer": answer},
        status=WebSessionStatus.COMPLETED,
    )


def run_live(task: SessionTask) -> None:
    request = task.request
    key = (load_api_key() or "").strip()
    if not key:
        task.emit("error", {"message": "OPENROUTER_API_KEY saknas i backendens miljö."})
        task.finish(
            error="OPENROUTER_API_KEY saknas.",
            status=WebSessionStatus.FAILED,
            error_details={"stage": "initialization", "exception_type": "ConfigurationError"},
        )
        return
    agents = agents_from(request)
    limits = ResearchLimits(
        max_rounds=min(settings_from(request).rounds, 20), max_searches=max(request.max_searches, 1),
        usd=min(request.research_budget_usd, settings_from(request).budget_usd),
    )
    try:
        with ExitStack() as stack:
            client = stack.enter_context(OpenRouterClient(key))
            provider = None
            reader = None
            if request.research_enabled:
                exa_key = (load_local_setting("EXA_API_KEY") or "").strip()
                if not exa_key:
                    raise ValueError("EXA_API_KEY saknas trots att forskning aktiverats.")
                provider = stack.enter_context(ExaResearchProvider(exa_key))
                reader = PublicDocumentReader()
            council = DebateCouncil(
                client, settings=settings_from(request), agents=agents,
                synthesis_model=request.synthesis_model or agents[0].model_id,
                research_provider=provider, document_reader=reader, research_limits=limits,
            )
            task.emit("session_started", {"session_id": str(task.id), "message": "Betald körning godkänd av klienten."})
            task.emit("effective_config", task.config)

            def on_start(agent: Agent, round_id: int) -> None:
                task.emit("model_started", {"agent_id": agent.id, "model": agent.model_id, "round": round_id})

            def on_turn(turn: DebateTurn) -> None:
                task.emit("model_response", turn)

            def on_decision(round_id: int, decision: RoundDecision) -> None:
                task.emit("round_decision", {"round": round_id, "decision": decision})

            def on_budget(agent: Agent, round_id: int, snapshot: BudgetSnapshot) -> None:
                task.emit("budget", {"agent_id": agent.id, "round": round_id, "snapshot": snapshot})

            def on_research(kind: str, item: object) -> None:
                task.emit("research", {"kind": kind, "item": item})

            result = council.run(
                request.question, allow_paid=True, cancel=task.cancel,
                on_start=on_start, on_turn=on_turn, on_decision=on_decision,
                on_budget=on_budget, on_research=on_research,
            )
            task.emit("argument_evaluation", result.argument_assessments)
            task.emit("consensus", {
                "result": result.consensus, "transmitted": result.consensus_transmitted,
                "delivery_note": result.consensus_delivery_note,
            })
            if result.synthesis is not None:
                task.emit("synthesis", {"synthesis": result.synthesis, "record": result.synthesis_record})
            elif result.fallback is not None:
                task.emit("synthesis_fallback", result.fallback)
            web_status = web_status_for_result(result)
            task.emit("session_completed", {
                "status": web_status.value, "engine_status": result.session.status,
                "stop_reason": result.stop_reason,
                "cost_usd": result.total_spent_usd, "tokens": result.session.total_tokens,
                "elapsed_seconds": result.session.elapsed_seconds,
            })
            task.finish(result, status=web_status)
    except Exception as exc:  # provider errors are reported without secrets
        message = str(exc)
        details = {"stage": "run_live", "exception_type": type(exc).__name__}
        task.emit("error", {"message": message, **details})
        task.finish(error=message, status=task_failure_status(task), error_details=details)


def web_status_for_result(result: Any) -> WebSessionStatus:
    """Map the debate engine's terminal status to the web lifecycle."""
    engine_status = getattr(getattr(result, "session", None), "status", None)
    value = getattr(engine_status, "value", engine_status)
    if value == "cancelled":
        return WebSessionStatus.CANCELLED
    if value == "complete" and getattr(result, "synthesis", None) is not None:
        return WebSessionStatus.COMPLETED
    return WebSessionStatus.PARTIAL


def task_failure_status(task: SessionTask) -> WebSessionStatus:
    return WebSessionStatus.PARTIAL if task.has_progress() else WebSessionStatus.FAILED


def execute_session(task: SessionTask, worker: Any) -> None:
    """Ensure unexpected worker exceptions become an inspectable terminal state."""
    task.mark_running()
    try:
        worker(task)
    except Exception as exc:
        message = str(exc)
        details = {"stage": "worker", "exception_type": type(exc).__name__}
        task.emit("error", {"message": message, **details})
        task.finish(error=message, status=task_failure_status(task), error_details=details)


def create_app() -> FastAPI:
    # Keep local API telemetry disabled.  The runtime currently bundles an
    # OpenTelemetry API version whose logger signature is incompatible with
    # FastAPI's optional native telemetry middleware; the application does not
    # need that middleware to provide its own explicit, redacted event stream.
    app = FastAPI(title="AI Council", version="7.0.0", telemetry={
        "tracing": False, "metrics": False, "logs": False, "operation_spans": False,
    })
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Last-Event-ID"],
    )
    manager = SessionManager()
    app.state.sessions = manager

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "mode": "local"}

    @app.get("/api/profiles")
    def profiles() -> list[dict[str, Any]]:
        return [
            {"id": name, "rounds": value.rounds, "output_tokens": value.output_tokens,
             "budget_usd": str(value.budget_usd), "max_debate_calls": min(value.rounds * 3, 60)}
            for name, value in DEBATE_PROFILES.items()
        ]

    @app.get("/api/models")
    def models() -> list[dict[str, str]]:
        return [{"id": agent.id, "name": agent.name, "model_id": agent.model_id} for agent in DEFAULT_AGENTS]

    @app.post("/api/sessions", status_code=202)
    def start_session(request: SessionRequest) -> dict[str, Any]:
        config = effective_config(request)
        if not request.demo:
            if manager.has_active_paid():
                raise HTTPException(status_code=409, detail="En betald session kör redan; stoppa den innan en ny startas.")
            if request.allow_paid is not True:
                raise HTTPException(status_code=402, detail="Betald körning kräver uttryckligt godkännande.")
            if os.getenv("AICOUNCIL_ALLOW_PAID_SESSIONS", "0") != "1":
                raise HTTPException(status_code=403, detail="Betalda webbsessioner är avstängda i lokal säkerhetskonfiguration.")
        if request.research_enabled and request.max_searches == 0:
            raise HTTPException(status_code=422, detail="Forskning kräver minst ett tillåtet sökanrop.")
        task = manager.create(request, config)
        worker = demo_session if request.demo else run_live
        thread = threading.Thread(target=execute_session, args=(task, worker), daemon=True)
        thread.start()
        return {"session_id": str(task.id), "config": config.model_dump(mode="json"),
                "demo": request.demo, "status": task.status.value}

    @app.get("/api/sessions/{session_id}")
    def session_state(session_id: UUID) -> dict[str, Any]:
        task = manager.get(session_id)
        return redact({"session_id": str(task.id), "config": task.config.model_dump(mode="json"),
                       "status": task.status.value, "done": task.done.is_set(),
                       "cancelled": task.cancel.is_set(), "error": task.error,
                       "error_details": task.error_details, "diagnostics": task.diagnostics(),
                       "events": task.events, "result": task.result})

    @app.get("/api/sessions/{session_id}/events")
    def session_events(session_id: UUID, last_event_id: int = Query(default=0, ge=0)) -> StreamingResponse:
        task = manager.get(session_id)

        def stream() -> Iterator[str]:
            cursor = last_event_id
            while True:
                pending = task.wait_for_events(cursor)
                for event in pending:
                    cursor = event["id"]
                    yield f"id: {event['id']}\nevent: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                if task.done.is_set() and cursor >= len(task.events):
                    break

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/sessions/{session_id}/stop")
    def stop_session(session_id: UUID) -> dict[str, Any]:
        task = manager.get(session_id)
        if not task.done.is_set():
            task.cancel.set()
            task.emit("stop_requested", {"message": "Stopp begärd; redan skickade anrop kan slutföras."})
        return {"session_id": str(task.id), "stop_requested": True}

    @app.get("/api/sessions/{session_id}/export")
    def export_session(session_id: UUID) -> JSONResponse:
        task = manager.get(session_id)
        return JSONResponse(redact({"session_id": str(task.id), "config": task.config.model_dump(mode="json"),
                                    "status": task.status.value, "events": task.events, "result": task.result,
                                    "error": task.error, "error_details": task.error_details,
                                    "diagnostics": task.diagnostics()}))

    frontend_index = Path(__file__).resolve().parents[1] / "frontend" / "dist" / "index.html"
    if frontend_index.exists():
        from fastapi.staticfiles import StaticFiles
        app.mount("/assets", StaticFiles(directory=str(frontend_index.parent / "assets")), name="assets")

        @app.get("/", include_in_schema=False)
        def frontend() -> FileResponse:
            return FileResponse(frontend_index)

    return app


app = create_app()
