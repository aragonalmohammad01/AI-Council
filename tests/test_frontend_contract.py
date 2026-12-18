from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_simplified_chat_surface_keeps_advanced_details_available() -> None:
    app = (ROOT / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "Visa hela diskussionen" in app
    assert "details-drawer" in app
    assert "ReactMarkdown" in app
    assert "Demo Mode" in app
    assert "consensus" in app


def test_frontend_has_no_provider_secrets_or_budget_engine() -> None:
    source = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "frontend" / "src").rglob("*.ts*"))
    assert "OPENROUTER_API_KEY" not in source
    assert "EXA_API_KEY" not in source
    assert "AICOUNCIL_ALLOW_PAID_SESSIONS" not in source
    assert "budget_usd" in source  # settings are sent to, and validated by, backend


def test_markdown_and_math_dependencies_are_declared() -> None:
    package = (ROOT / "frontend" / "package.json").read_text(encoding="utf-8")
    for dependency in ("react-markdown", "remark-gfm", "remark-math", "rehype-katex", "rehype-sanitize"):
        assert dependency in package


def test_failed_sessions_keep_authoritative_status_and_diagnostics_visible() -> None:
    app = (ROOT / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "CONNECTION_LOST" in app
    assert "sessionStatus" in app
    assert "error_details" in app
    assert "diagnostics" in app
    assert "synthesis_fallback" in app
    assert "Syntesen kunde inte slutföras" in app
