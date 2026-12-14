# Contributing to AI Council

Thank you for helping improve AI Council. Contributions should preserve the application's cost controls, untrusted-input handling and structured validation.

## Local setup

Use Python 3.12 or newer within the supported range, create a virtual environment and install the pinned dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Keep provider keys in `.env`. Never place credentials, live sessions, reports or fetched source archives in a commit. The repository hook scans staged content when `core.hooksPath` is set to `.githooks`.

## Tests

Run the public suite with:

```powershell
python -m pytest -q -m "not private_replay"
```

Private replay tests use locally retained session archives and are run separately by maintainers:

```powershell
python -m pytest -q -m private_replay
```

Do not run live provider tests in continuous integration. Mock transports and synthetic fixtures are the default test mechanism.

## Changes and pull requests

Keep changes focused, add a regression test for behavior changes, and update the documentation when a command, configuration value or security boundary changes. Run the public suite and the staged secret check before opening a pull request. Describe any provider, model or cost assumptions in the pull request body.

## Security reports

Do not open a public issue with a credential or private session. Follow the reporting guidance in `SECURITY.md` and revoke an exposed credential immediately.
