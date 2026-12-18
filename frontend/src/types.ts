export type AgentId = "chatgpt" | "claude" | "gemini";

export type CouncilEvent = {
  id: number;
  type: string;
  timestamp: string;
  demo: boolean;
  payload: any;
};

export type SessionConfig = {
  profile: string;
  rounds: number;
  output_tokens: number;
  budget_usd: string;
  max_debate_calls: number;
  max_searches: number;
  research_budget_usd: string;
  synthesis_calls: number;
  demo: boolean;
};

export type ModelState = {
  id: AgentId;
  name: string;
  model_id: string;
  status: string;
  round?: number;
  conclusion?: string;
  payload?: any;
  tokens?: number;
  cost?: string;
  elapsed?: number;
  error?: string;
};

export type SessionState = {
  session_id: string;
  config: SessionConfig;
  status: "READY" | "RUNNING" | "COMPLETED" | "PARTIAL" | "FAILED" | "CANCELLED" | "CONNECTION_LOST";
  done: boolean;
  cancelled: boolean;
  error?: string | null;
  error_details?: { stage?: string; exception_type?: string; [key: string]: unknown } | null;
  diagnostics?: {
    calls_started?: number;
    calls_reported?: number;
    models_contacted?: string[];
    confirmed_cost_usd?: string;
    reported_total_cost_usd?: string | null;
    reserved_cost_usd?: string;
    unknown_cost_calls?: number;
    research_events?: number;
    remaining_budget_usd?: string;
    [key: string]: unknown;
  };
  events: CouncilEvent[];
  result?: any;
};
