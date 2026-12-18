import type { CouncilEvent, SessionConfig, SessionState } from "./types";

const API = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

export type StartRequest = {
  question: string;
  profile: string;
  demo: boolean;
  allow_paid: boolean;
  rounds?: number;
  output_tokens?: number;
  budget_usd?: string;
  research_enabled: boolean;
  max_searches: number;
  research_budget_usd: string;
};

export async function startSession(request: StartRequest): Promise<{ session_id: string; config: SessionConfig }> {
  const response = await fetch(`${API}/api/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail ?? "Kunde inte starta sessionen.");
  return body;
}

export async function stopSession(id: string): Promise<void> {
  await fetch(`${API}/api/sessions/${id}/stop`, { method: "POST" });
}

export async function fetchState(id: string): Promise<SessionState> {
  const response = await fetch(`${API}/api/sessions/${id}`);
  if (!response.ok) throw new Error("Sessionen kunde inte hämtas.");
  return response.json();
}

export async function fetchProfiles(): Promise<any[]> {
  const response = await fetch(`${API}/api/profiles`);
  return response.json();
}

export function subscribe(id: string, onEvent: (event: CouncilEvent) => void, onError: (error: Event) => void): EventSource {
  const source = new EventSource(`${API}/api/sessions/${id}/events`);
  source.onmessage = (message) => onEvent(JSON.parse(message.data));
  source.onerror = onError;
  // Named SSE events are handled explicitly; onmessage is retained for compatibility.
  const eventNames = ["session_started", "effective_config", "round_started", "model_started", "model_response", "round_decision", "budget", "research", "argument_evaluation", "consensus", "synthesis_started", "synthesis", "synthesis_fallback", "session_completed", "stop_requested", "session_cancelled", "error"];
  eventNames.forEach((name) => source.addEventListener(name, (event) => onEvent(JSON.parse((event as MessageEvent).data))));
  return source;
}

export function exportUrl(id: string): string {
  return `${API}/api/sessions/${id}/export`;
}
