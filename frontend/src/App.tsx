import { useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeSanitize from "rehype-sanitize";
import { exportUrl, fetchState, startSession, stopSession, subscribe } from "./api";
import type { AgentId, CouncilEvent, ModelState, SessionConfig } from "./types";

const agents: Record<AgentId, { name: string; glyph: string; accent: string; model: string }> = {
  chatgpt: { name: "ChatGPT", glyph: "C", accent: "#76a8ff", model: "openai/gpt-5.6-terra" },
  claude: { name: "Claude", glyph: "A", accent: "#edaa76", model: "anthropic/claude-sonnet-4.6" },
  gemini: { name: "Gemini", glyph: "G", accent: "#8bd7ad", model: "google/gemini-3.8-flash" },
};

type HistoryItem = { id: string; question: string; answer?: string; demo: boolean };

function display(value: unknown): string {
  if (value === undefined || value === null) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}

function answerFrom(event?: CouncilEvent): any {
  const payload = event?.payload;
  if (event?.type === "synthesis_fallback") {
    const fallback = payload?.fallback ?? payload;
    const conclusions = (fallback?.conclusions ?? []).map((item: any) => `${item[0]}: ${item[1]}`).join("\n");
    const disagreements = (fallback?.disagreements ?? []).join("\n- ");
    const unanswered = (fallback?.unanswered ?? []).map((item: any) => item[2] ?? item).join("\n- ");
    return {
      direct_answer: [
        "Syntesen kunde inte slutföras, men följande delresultat bevarades:",
        conclusions && `\n${conclusions}`,
        disagreements && `\nKvarstående invändningar:\n- ${disagreements}`,
        unanswered && `\nObesvarade frågor:\n- ${unanswered}`,
      ].filter(Boolean).join("\n"),
      fallback: true,
    };
  }
  return payload?.synthesis ?? payload;
}

function MarkdownView({ value }: { value: string }) {
  return <div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex, rehypeSanitize]}>{value}</ReactMarkdown></div>;
}

function App() {
  const [question, setQuestion] = useState("");
  const [profile, setProfile] = useState("standard");
  const [rounds, setRounds] = useState("");
  const [outputTokens, setOutputTokens] = useState("");
  const [budget, setBudget] = useState("");
  const [demo, setDemo] = useState(true);
  const [paidApproval, setPaidApproval] = useState(false);
  const [research, setResearch] = useState(false);
  const [events, setEvents] = useState<CouncilEvent[]>([]);
  const [config, setConfig] = useState<SessionConfig | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [sessionStatus, setSessionStatus] = useState<"READY" | "RUNNING" | "COMPLETED" | "PARTIAL" | "FAILED" | "CANCELLED" | "CONNECTION_LOST">("READY");
  const [diagnostics, setDiagnostics] = useState<any>(null);
  const [errorDetails, setErrorDetails] = useState<any>(null);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [error, setError] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const source = useRef<EventSource | null>(null);
  const poller = useRef<number | null>(null);

  function stopPolling() {
    if (poller.current !== null) window.clearInterval(poller.current);
    poller.current = null;
  }

  function mergeState(next: { events: CouncilEvent[]; config: SessionConfig; status?: typeof sessionStatus; done: boolean; error?: string | null; error_details?: any; diagnostics?: any }) {
    setConfig(next.config);
    setSessionStatus(next.status ?? "READY");
    setDiagnostics(next.diagnostics ?? null);
    setErrorDetails(next.error_details ?? null);
    setEvents((current) => {
      const byId = new Map(current.map((event) => [event.id, event]));
      for (const event of next.events) byId.set(event.id, event);
      return [...byId.values()].sort((left, right) => left.id - right.id);
    });
    if (next.done) {
      stopPolling();
      setRunning(false);
      setError(next.error ?? null);
      source.current?.close();
    }
  }

  const latestSynthesisEvent = [...events].reverse().find((event) => ["synthesis", "synthesis_fallback"].includes(event.type));
  const latestSynthesis = answerFrom(latestSynthesisEvent);
  const consensus = [...events].reverse().find((event) => event.type === "consensus")?.payload;
  const currentRound = [...events].reverse().find((event) => event.type === "round_started")?.payload?.round ?? 0;
  const statusText = useMemo(() => {
    if (!running) {
      if (sessionStatus === "FAILED") return "Sessionen misslyckades";
      if (sessionStatus === "PARTIAL") return "Delvis genomförd session";
      if (sessionStatus === "CANCELLED") return "Sessionen avbröts";
      if (sessionStatus === "CONNECTION_LOST") return "Anslutningen förlorades – hämtar status";
      return latestSynthesis ? "Klart" : "Redo när du är det";
    }
    const last = [...events].reverse().find((event) => ["round_started", "model_started", "research", "argument_evaluation", "consensus", "synthesis_started"].includes(event.type));
    if (last?.type === "research") return "Undersöker källor…";
    if (last?.type === "synthesis_started") return "Sammanställer slutsvaret…";
    if (last?.type === "round_started" && last.payload?.round > 1) return "Modellerna diskuterar…";
    return "Analyserar frågan…";
  }, [events, latestSynthesis, running, sessionStatus]);

  const models = useMemo(() => {
    const state: Record<AgentId, ModelState> = {
      chatgpt: { id: "chatgpt", name: "ChatGPT", model_id: agents.chatgpt.model, status: "idle" },
      claude: { id: "claude", name: "Claude", model_id: agents.claude.model, status: "idle" },
      gemini: { id: "gemini", name: "Gemini", model_id: agents.gemini.model, status: "idle" },
    };
    for (const event of events) {
      const payload = event.payload ?? {};
      if (event.type === "model_started" && state[payload.agent_id as AgentId]) state[payload.agent_id as AgentId] = { ...state[payload.agent_id as AgentId], status: "working", round: payload.round };
      if (event.type === "model_response" && state[payload.agent_id as AgentId]) {
        const record = payload.record ?? payload;
        const body = payload.payload ?? record.payload;
        state[payload.agent_id as AgentId] = { ...state[payload.agent_id as AgentId], status: record.status ?? payload.status ?? "complete", round: payload.round ?? record.round_id, payload: body, conclusion: body?.conclusion, error: record.issue, tokens: record.usage?.total_tokens ?? payload.usage?.total_tokens };
      }
    }
    return state;
  }, [events]);

  async function begin() {
    if (running || !question.trim()) return;
    setError(null); setErrorDetails(null); setDiagnostics(null); setEvents([]); setConfig(null); setDetailsOpen(false); setSessionStatus("RUNNING"); setRunning(true);
    try {
      const started = await startSession({
        question: question.trim(), profile, demo, allow_paid: paidApproval,
        ...(rounds ? { rounds: Number(rounds) } : {}), ...(outputTokens ? { output_tokens: Number(outputTokens) } : {}), ...(budget ? { budget_usd: budget } : {}),
        research_enabled: research, max_searches: research ? 2 : 0, research_budget_usd: "0.04",
      });
      setSessionId(started.session_id); setConfig(started.config); source.current?.close();
      source.current = subscribe(started.session_id, (event) => {
        setEvents((current) => current.some((item) => item.id === event.id) ? current : [...current, event]);
        if (event.type === "error") setError(event.payload?.message ?? "Sessionen misslyckades.");
        if (event.type === "session_completed" || event.type === "session_cancelled") setRunning(false);
      }, () => {
        setSessionStatus("CONNECTION_LOST");
        setError("Realtidsanslutningen bröts. Sessionens auktoritativa status hämtas via polling.");
      });
      poller.current = window.setInterval(() => {
        void fetchState(started.session_id).then(mergeState).catch(() => undefined);
      }, 250);
    } catch (caught) { setRunning(false); setSessionStatus("FAILED"); setError(caught instanceof Error ? caught.message : "Kunde inte starta sessionen."); }
  }

  async function stop() { if (sessionId) { await stopSession(sessionId); setRunning(false); } }
  async function copyAnswer() { const answer = latestSynthesis?.direct_answer; if (!answer) return; await navigator.clipboard.writeText(answer); }
  function newCouncil() {
    if (question.trim() && (latestSynthesis?.direct_answer || sessionId)) setHistory((items) => [{ id: sessionId ?? crypto.randomUUID(), question: question.trim(), answer: latestSynthesis?.direct_answer, demo }, ...items].slice(0, 20));
    stopPolling(); source.current?.close(); setSessionId(null); setConfig(null); setEvents([]); setQuestion(""); setError(null); setErrorDetails(null); setDiagnostics(null); setSessionStatus("READY"); setRunning(false); setDetailsOpen(false);
  }

  return <div className={`chat-app ${theme}`}>
    <aside className={`chat-sidebar ${historyOpen ? "open" : ""}`}>
      <div className="sidebar-brand"><span className="logo-mark">✦</span><strong>AI Council</strong></div>
      <button className="new-chat" onClick={newCouncil}>＋ <span>Ny chatt</span></button>
      <button className="history-toggle" onClick={() => setHistoryOpen(!historyOpen)}><span>◷</span> Historik <small>{history.length}</small></button>
      {historyOpen && <div className="history-list">{history.length === 0 ? <span className="muted">Inga tidigare chattar i denna session.</span> : history.map((item) => <button key={item.id} onClick={() => { setQuestion(item.question); setHistoryOpen(false); }}><span>{item.question}</span><small>{item.demo ? "Demo" : "Live"}</small></button>)}</div>}
      <div className="sidebar-bottom"><button className="sidebar-action" onClick={() => setSettingsOpen(true)}>⚙ <span>Inställningar</span></button><button className="sidebar-action" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? "☼" : "☾"}<span>{theme === "dark" ? "Ljust tema" : "Mörkt tema"}</span></button><div className="safe-note">Lokalt arbetsområde<br /><span>API-nycklar lämnar aldrig backend.</span></div></div>
    </aside>
    <main className="chat-main">
      <header className="chat-header"><div className="mobile-brand"><span className="logo-mark">✦</span><strong>AI Council</strong></div><div className="header-actions"><span className={`connection ${running ? "live" : ""}`}><i />{running ? "Arbetar" : "Redo"}</span><button className="settings-button" onClick={() => setSettingsOpen(true)} aria-label="Öppna inställningar">⚙</button></div></header>
      <div className="conversation-wrap">
        {sessionId && !running && events.length > 0 && <button className="details-link" onClick={() => setDetailsOpen(true)}>☷ Visa hela diskussionen</button>}
        {error && <div className="error-banner" role="alert"><strong>{statusText}</strong><p>{error}</p>{(errorDetails || diagnostics) && <details><summary>Tekniska detaljer</summary><pre>{JSON.stringify({ status: sessionStatus, error_details: errorDetails, diagnostics }, null, 2)}</pre></details>}</div>}
        {!question && !latestSynthesis && !running && <div className="welcome"><div className="welcome-icon">✦</div><h1>Vad vill du utforska?</h1><p>Ställ en fråga. AI Council analyserar, granskar och sammanställer ett gemensamt svar.</p><div className="suggestions"><button onClick={() => setQuestion("Förklara ett komplext ämne steg för steg")}>Förklara ett komplext ämne</button><button onClick={() => setQuestion("Jämför två möjliga lösningar och deras risker")}>Jämför lösningar</button><button onClick={() => setQuestion("Granska argumenten och lyft kvarvarande osäkerheter")}>Granska osäkerheter</button></div></div>}
        {question && <div className="conversation"><div className="user-message"><div className="user-avatar">Du</div><div><span className="message-label">Din fråga</span><p>{question}</p></div></div>{running && <div className="working-message"><span className="status-spinner" /><div><strong>{statusText}</strong><small>Rådets arbete visas när det är tillgängligt.</small></div></div>}{latestSynthesis && <article className="assistant-message"><div className="assistant-avatar">✦</div><div className="assistant-body"><div className="message-label">AI Council <span className="answer-status">{latestSynthesis.demo ? "DEMO" : "Gemensamt svar"}</span></div><MarkdownView value={latestSynthesis.direct_answer ?? ""} /><div className="answer-actions"><button onClick={copyAnswer}>⧉ Kopiera</button><button onClick={() => setDetailsOpen(true)}>☷ Visa hela diskussionen</button></div>{researchSources(events).length > 0 && <div className="inline-sources"><span>Källor</span>{researchSources(events).slice(0, 3).map((source) => <a key={source.id} href={source.url} target="_blank" rel="noreferrer">{source.title || source.url}</a>)}</div>}</div></article>}</div>}
      </div>
      <div className="composer-area"><div className="composer"><textarea value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void begin(); } }} placeholder="Skriv din fråga…" disabled={running} aria-label="Skriv din fråga" /><div className="composer-bottom"><span>Enter för att skicka · Shift+Enter för ny rad</span>{running ? <button className="send-button stop" onClick={stop}>■ Stoppa</button> : <button className="send-button" onClick={() => void begin()} disabled={!question.trim()}>↑</button>}</div></div><div className="composer-note">{demo ? "Demo Mode · inga betalda anrop" : "Betald körning kräver uttryckligt godkännande"} · AI Council kan göra fel, kontrollera viktiga uppgifter.</div></div>
    </main>
    {detailsOpen && <DetailsDrawer events={events} models={models} config={config} consensus={consensus} status={sessionStatus} error={error} diagnostics={diagnostics} errorDetails={errorDetails} onClose={() => setDetailsOpen(false)} onExport={() => sessionId && window.open(exportUrl(sessionId), "_blank")} />}
    {settingsOpen && <SettingsDialog profile={profile} setProfile={setProfile} rounds={rounds} setRounds={setRounds} outputTokens={outputTokens} setOutputTokens={setOutputTokens} budget={budget} setBudget={setBudget} demo={demo} setDemo={setDemo} paidApproval={paidApproval} setPaidApproval={setPaidApproval} research={research} setResearch={setResearch} theme={theme} setTheme={setTheme} onClose={() => setSettingsOpen(false)} disabled={running} />}
  </div>;
}

function researchSources(events: CouncilEvent[]) { return events.filter((event) => event.type === "research" && event.payload?.item?.url).map((event) => ({ id: event.id, url: event.payload.item.url, title: event.payload.item.title })); }

function DetailsDrawer({ events, models, config, consensus, status, error, diagnostics, errorDetails, onClose, onExport }: { events: CouncilEvent[]; models: Record<AgentId, ModelState>; config: SessionConfig | null; consensus: any; status: string; error: string | null; diagnostics: any; errorDetails: any; onClose: () => void; onExport: () => void }) {
  return <div className="drawer-backdrop" onClick={onClose}><section className="details-drawer" onClick={(event) => event.stopPropagation()}><header><div><span className="eyebrow">SESSION DETAILS</span><h2>Hela diskussionen</h2></div><button onClick={onClose} aria-label="Stäng detaljer">×</button></header><div className="details-scroll"><div className="detail-summary"><strong>{config?.rounds ?? "—"} rundor</strong><span>{events.length} backendhändelser</span><span>{config?.demo ? "Demo · syntetiskt" : "Live"}</span></div><section className="detail-section"><h3>Modellsvar kronologiskt</h3>{events.filter((event) => event.type === "model_response").map((event) => { const payload = event.payload; const body = payload.payload ?? payload.record?.payload; return <article className="detail-turn" key={event.id}><div className="turn-meta"><b>{agents[payload.agent_id as AgentId]?.name ?? payload.agent_id}</b><span>Runda {payload.round ?? payload.record?.round_id}</span><span>{payload.record?.status ?? payload.status}</span></div><h4>{body?.conclusion ?? "Svar saknas"}</h4><List title="Argument" items={body?.claims} /><List title="Motargument" items={body?.counterarguments} /><List title="Olösta frågor" items={body?.unresolved} /></article>; })}</section><section className="detail-section"><h3>Konsensus och osäkerheter</h3>{consensus ? <><List title="Gemensamma slutsatser" items={consensus.result?.common_conclusions ?? consensus.common_conclusions} /><List title="Konflikter" items={consensus.result?.conflicts ?? consensus.conflicts} /><List title="Minoritetsargument" items={consensus.result?.minority_arguments ?? consensus.minority_arguments} /><span className="detail-note">Brief skickad till syntes: {String(consensus.transmitted ?? false)}</span></> : <p className="muted">Ingen konsensuspost tillgänglig.</p>}</section><section className="detail-section"><h3>Teknisk statistik</h3><div className="stats-grid">{Object.values(models).map((model) => <div key={model.id}><strong>{model.name}</strong><span>{model.status}</span><small>{model.tokens ?? "—"} token · {model.cost ?? "—"} kostnad</small></div>)}</div></section><section className="detail-section"><h3>Backendhändelser</h3><div className="event-log">{events.map((event) => <div key={event.id}><span>{event.id}</span><b>{event.type}</b><small>{event.demo ? "syntetiskt" : "backend"}</small></div>)}</div></section></div><footer><button className="secondary-button" onClick={onExport}>⇩ Exportera session</button><button className="primary-button" onClick={onClose}>Tillbaka till svaret</button></footer></section></div>;
}

function SettingsDialog(props: { profile: string; setProfile: (value: string) => void; rounds: string; setRounds: (value: string) => void; outputTokens: string; setOutputTokens: (value: string) => void; budget: string; setBudget: (value: string) => void; demo: boolean; setDemo: (value: boolean) => void; paidApproval: boolean; setPaidApproval: (value: boolean) => void; research: boolean; setResearch: (value: boolean) => void; theme: "dark" | "light"; setTheme: (value: "dark" | "light") => void; onClose: () => void; disabled: boolean }) {
  const { profile, setProfile, rounds, setRounds, outputTokens, setOutputTokens, budget, setBudget, demo, setDemo, paidApproval, setPaidApproval, research, setResearch, theme, setTheme, onClose, disabled } = props;
  return <div className="modal-backdrop" onClick={onClose}><section className="settings-dialog" onClick={(event) => event.stopPropagation()}><header><div><span className="eyebrow">PREFERENCES</span><h2>Inställningar</h2></div><button onClick={onClose} aria-label="Stäng inställningar">×</button></header><div className="settings-content"><label>Diskussionsprofil<select value={profile} onChange={(event) => setProfile(event.target.value)} disabled={disabled}><option value="quick">Quick · 2 rundor · 0,10 USD</option><option value="standard">Standard · 3 rundor · 0,25 USD</option><option value="advanced">Advanced · 5 rundor · 0,50 USD</option><option value="expert">Expert · 10 rundor · 1,00 USD</option><option value="deep">Deep · 20 rundor · 2,00 USD</option><option value="custom">Custom</option></select></label>{profile === "custom" && <div className="settings-grid"><label>Rundor<input type="number" min="1" max="20" value={rounds} onChange={(event) => setRounds(event.target.value)} /></label><label>Utdatatoken<input type="number" min="1" max="20000" value={outputTokens} onChange={(event) => setOutputTokens(event.target.value)} /></label><label>Sessionsbudget<input value={budget} onChange={(event) => setBudget(event.target.value)} /></label></div>}<div className="settings-divider" /><label className="setting-row"><span>Demo Mode <small>Ingen kostnad, syntetiska svar</small></span><input type="checkbox" checked={demo} onChange={(event) => { setDemo(event.target.checked); if (event.target.checked) setPaidApproval(false); }} disabled={disabled} /></label>{!demo && <label className="setting-row warning"><span>Jag godkänner möjliga API-kostnader <small>Backendens hårda budgetgräns gäller fortfarande</small></span><input type="checkbox" checked={paidApproval} onChange={(event) => setPaidApproval(event.target.checked)} disabled={disabled} /></label>}<label className="setting-row"><span>Exa Research <small>Forskning kräver ett tillåtet sökanrop</small></span><input type="checkbox" checked={research} onChange={(event) => setResearch(event.target.checked)} disabled={disabled} /></label><label className="setting-row"><span>Tema <small>{theme === "dark" ? "Dark mode" : "Light mode"}</small></span><button className="theme-switch" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? "☼" : "☾"}</button></label><div className="settings-divider" /><div className="safe-box">Säkerhet: API-nycklar hanteras endast av backend. Live-sessioner kan inte höja sin budget automatiskt.</div></div><footer><button className="secondary-button" onClick={onClose}>Avbryt</button><button className="primary-button" onClick={onClose}>Spara inställningar</button></footer></section></div>;
}

function List({ title, items, compact = false }: { title: string; items?: any[]; compact?: boolean }) { if (!items?.length) return null; return <div className={`detail-list ${compact ? "compact" : ""}`}><small>{title}</small>{items.slice(0, compact ? 3 : 8).map((item, index) => <p key={index}><i />{typeof item === "string" ? item : display(item)}</p>)}</div>; }

export default App;
