# AI Council

AI Council is a Python command-line application for comparing and reviewing answers from OpenAI, Anthropic and Google models through OpenRouter. Ask one question and follow the models from independent answers through peer review to a synthesis that records disagreements, evidence gaps and costs. The interactive prompts are in Swedish.

## Quick start

From the repository root on Windows with Python 3.12 and Git installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Copy the template on first setup. Enter your OpenRouter key in the local `.env`. Add an Exa key if you want external research. Environment variables take precedence. Check authentication without generating a model response, then start a debate:

```powershell
python -m backend.check_connection
python -m backend.debate_cli --profile standard
```

The terminal asks for a question and spending approval. Live generation incurs provider charges. To enable Exa with up to four searches inside the Advanced session budget:

```powershell
python -m backend.debate_cli --profile advanced --research exa --research-searches 4 --research-budget-usd 0.016
```

Advanced allows five debate rounds, 2,000 output tokens per debate call and a USD 0.50 session budget. Use `python -m backend.debate_cli --help` for model overrides, custom budgets and time limits. Model availability and pricing depend on the provider. The system supports up to 20 rounds.

## How a session works

1. Each agent answers independently. Later rounds share a bounded snapshot of earlier arguments and evidence. The coordinator validates structured replies and tracks revisions and unresolved questions.
2. With research enabled, the coordinator consolidates requests, reads public web documents and ranks passages with BM25. It assesses explicit subquestions individually and retains source IDs and original excerpts.
3. The coordinator reserves funds before concurrent calls and preserves capacity for synthesis. Unknown charges retain their reservations. Controlled debate stops can still produce a synthesis, with a local summary available if synthesis fails.
4. Citation checks distinguish original matches, normalized exact matches and rejected quotes. An evidence ID can reproduce its stored excerpt. A valid reference can still provide only partial support for a claim.

## Privacy and limitations

Participating providers receive the question and relevant shared context. Optional research sends derived search terms to Exa and fetches public sources. Keep private questions, raw model output, archived documents and billing records out of Git. Retrieved text and other agents' responses are treated as untrusted input. Retrieval can miss a decisive passage, and timeouts or invalid model JSON can yield partial results. The application reports uncertainty and outstanding reservations.

## Development

- `backend/council.py` and `backend/debate.py` coordinate the two-round council and configurable debate respectively.
- `backend/openrouter.py` handles model API access. The `backend/research*.py` modules handle discovery, document reading, ranking and evidence checks.
- `tests/` contains mock-provider tests, synthetic fixtures and offline replay tests.

Run the portable provider and orchestration tests on a fresh checkout:

```powershell
python -m pytest -q tests/test_openrouter.py tests/test_council.py tests/test_debate.py tests/test_research_provider.py
```

Run the public suite with `python -m pytest -q -m "not private_replay"`. The full local suite also includes marked replay tests that require exact historical JSON files in the private `reports/` directory. Those archives contain session data and third-party material and are excluded from distribution. Run the private subset with `python -m pytest -q -m private_replay` when the local archives are available.

Enable the staged-content check after cloning:

```powershell
git config --local core.hooksPath .githooks
python scripts/check_secrets.py
```

The hook uses the project virtual environment or Python on PATH. It checks the staged version, rejects private file types and scans credential patterns. Review staged changes before committing. See [the security review](SECURITY.md) for scope and residual risks.

## License

Distributed under the [MIT License](LICENSE).
