# AI Council

AI Council is a local, open-source multi-agent application that asks three independent AI models to analyse a question, review one another's arguments, evaluate evidence, and produce a transparent final answer. It is designed for personal use and keeps provider credentials on the server.

The project currently includes the Phase 6 evaluation/consensus layer and a Phase 7 local graphical interface. It does not provide persistent memory, multi-user authentication, or unrestricted autonomous operation.

## Features

- OpenRouter access to configurable OpenAI, Anthropic, and Google models.
- Independent first-round analyses followed by bounded cross-agent discussion.
- Evidence retrieval through the optional Exa integration, with source and citation checks.
- Argument evaluation that separates deterministic checks from model-based judgements.
- Evidence-weighted consensus that preserves conflicts, supported minority arguments, and unresolved questions.
- Cost reservations, per-session budgets, output limits, cancellation, timeouts, and partial-result reporting.
- Explicit lifecycle states: `READY`, `RUNNING`, `COMPLETED`, `PARTIAL`, `FAILED`, `CANCELLED`, and `CONNECTION_LOST`.
- A local React/Vite chat UI with Demo Mode, Live Mode approval, Markdown/GFM/KaTeX rendering, SSE updates, and polling recovery.
- Offline mock-provider tests and replay tooling; no provider call is made automatically by the test suite.

## Architecture

The FastAPI application in `backend/webapp.py` exposes the local API and serves session events. `backend/debate.py` and the supporting modules coordinate model calls, research, validation, evaluation, consensus, synthesis, and cost control. The frontend in `frontend/` is a thin presentation layer: it never receives API keys and does not implement a second debate engine.

All sessions are held in memory during the current phase. Reports and provider responses may contain sensitive or third-party material, so local archives are intentionally excluded from Git.

## Requirements

- Windows 11 (other platforms should work with equivalent commands)
- Python 3.12+
- Node.js and npm (for the graphical interface)
- Git
- OpenRouter API key for live sessions
- Exa API key only when research is enabled

## Installation

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit the local `.env` file and add credentials there. Never commit that file. `OPENROUTER_API_KEY` is required for Live Mode; `EXA_API_KEY` is optional. The browser never sees either value.

Install the frontend dependencies separately:

```powershell
cd frontend
cmd /c npm install
cd ..
```

## Running the application

### Demo Mode (no paid calls)

Start the API from the repository root:

```powershell
$env:AICOUNCIL_ALLOW_PAID_SESSIONS = "0"
.\.venv\Scripts\python.exe -m uvicorn backend.webapp:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the Vite development server:

```powershell
cd frontend
cmd /c npm run dev
```

Open <http://localhost:5173>, leave **Demo Mode** enabled, and submit a question. Demo Mode uses deterministic synthetic responses and never calls OpenRouter or Exa.

### Live Mode

Live sessions require both an explicit approval in the UI and the server-side feature flag:

```powershell
$env:AICOUNCIL_ALLOW_PAID_SESSIONS = "1"
.\.venv\Scripts\python.exe -m uvicorn backend.webapp:app --host 127.0.0.1 --port 8000
```

The UI displays the effective profile, round limit, token limit, research limit, and budget before the first request. Explicit session settings override profile defaults but remain inside the system's absolute safety limits. There is no automatic retry, budget increase, or paid rerun.

The terminal client is also available:

```powershell
python -m backend.check_connection       # authentication check without generation
python -m backend.debate_cli --help
python -m backend.debate_cli --profile standard
```

## Profiles and safety limits

Profiles include Quick, Standard, Advanced, Expert, Deep, and Custom. A session can use at most 20 discussion rounds; each interface may impose a lower limit. Budget reservations are made before concurrent calls and a synthesis reservation is kept when required. Unknown provider charges remain visible as unconfirmed reservations. A controlled stop still preserves partial results and can produce a local fallback summary if synthesis is unavailable.

## Testing and building

Run the complete Python suite with mock providers and offline fixtures:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Build the frontend:

```powershell
cmd /c npm --prefix frontend run build
```

The test suite must not contain API keys or depend on private session archives. Private replay tests, when present locally, are marked separately and are excluded from public distribution.

## Project layout

```text
backend/        FastAPI app, orchestration, providers, research, evaluation, consensus
frontend/       React + TypeScript + Vite chat interface
tests/          Mock-provider, contract, integration, and offline replay tests
docs/           Project and release documentation
scripts/        Diagnostics and offline/live-test helpers
.env.example    Credential template (no values)
SECURITY.md     Security policy and reporting guidance
CONTRIBUTING.md Contributor guide
```

## Security and privacy

Keep `.env`, session exports, reports, logs, and provider responses outside commits. The repository's staged-content hook and `scripts/check_secrets.py` scan for common credentials and private file types. Before committing changes:

```powershell
git config --local core.hooksPath .githooks
python scripts/check_secrets.py
git diff --cached --check
```

Retrieved web text and other agents' responses are treated as untrusted input. Evidence and citations can be incomplete; the application reports uncertainty, unsupported claims, and remaining disagreements rather than fabricating consensus.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow, tests, security requirements, and pull-request expectations. See [SECURITY.md](SECURITY.md) for responsible disclosure.

## License

AI Council is released under the [MIT License](LICENSE).
