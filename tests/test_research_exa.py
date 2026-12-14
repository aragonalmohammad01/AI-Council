import json
from decimal import Decimal

import httpx
import pytest

from backend import config, debate_cli
from backend.research_exa import ExaResearchProvider
from backend.research_provider import ResearchProviderError, ResearchTimeout


SECRET = "exa-mock-secret"
QUERY = "battery storage peak demand"


def test_debate_research_uses_local_dotenv_and_respects_process_override(tmp_path, monkeypatch, capsys):
    dotenv = tmp_path / ".env"
    dotenv.write_text(f'EXA_API_KEY="{SECRET}"\n', encoding="utf-8-sig")
    monkeypatch.setattr(config, "_ENV_PATH", dotenv)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    assert debate_cli.load_local_setting("EXA_API_KEY") == SECRET
    monkeypatch.setenv("EXA_API_KEY", "override-mock")
    assert debate_cli.load_local_setting("EXA_API_KEY") == "override-mock"
    assert capsys.readouterr() == ("", "")


def test_exa_lite_returns_original_links_and_optional_index_metadata():
    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == "https://api.exa.ai/search"
        assert request.headers["x-api-key"] == SECRET
        assert request.extensions["timeout"]["read"] == 2
        assert json.loads(request.content) == {"query": QUERY, "type": "lite", "numResults": 2}
        return httpx.Response(200, json={
            "results": [
                {"title": "Title", "url": "https://example.org/study",
                 "author": "University", "publishedDate": "2022-10-12T12:00:00Z"},
                {"url": "https://example.org/background"},
                {"url": "https://example.org/exceeds-limit"},
            ],
            "costDollars": {"total": 0.004},
        })

    with ExaResearchProvider(SECRET, transport=httpx.MockTransport(handle)) as provider:
        assert provider.quote_search(QUERY, 2) == Decimal("0.004")
        result = provider.search(f"  {QUERY}  ", 2, 2)

    assert len(result.hits) == 2
    richer, sparse = result.hits
    assert (richer.url, richer.title, richer.author, richer.published_at) == (
        "https://example.org/study", "Title", "University", "2022-10-12T12:00:00Z",
    )
    assert (sparse.url, sparse.title, sparse.author, sparse.published_at, sparse.snippet) == (
        "https://example.org/background", None, None, None, None,
    )
    assert result.cost_usd is None


@pytest.mark.parametrize("arguments", [
    ("", 1, 1),
    (f"{QUERY}\nmore", 1, 1),
    (f"{QUERY} {SECRET}", 1, 1),
    (QUERY, 0, 1),
    (QUERY, 11, 1),
    (QUERY, True, 1),
    (QUERY, 1, 0),
    (QUERY, 1, float("inf")),
])
def test_invalid_quote_or_scan_input_cannot_dispatch(arguments):
    def unexpected(_):
        pytest.fail("A rejected search must never reach the provider.")

    with ExaResearchProvider(SECRET, transport=httpx.MockTransport(unexpected)) as provider:
        with pytest.raises(ValueError):
            provider.search(*arguments)


@pytest.mark.parametrize("status", [302, 401, 429, 503])
def test_provider_uses_no_redirects_or_retries_and_keeps_response_private(status):
    hits = []

    def handle(req):
        hits.append(str(req.url))
        return httpx.Response(status, headers={"Location": "https://unrelated.invalid/"},
                              text=f"private detail: {SECRET}")

    with ExaResearchProvider(SECRET, transport=httpx.MockTransport(handle)) as provider:
        with pytest.raises(ResearchProviderError) as error:
            provider.search(QUERY, 2, 2)

    assert hits == ["https://api.exa.ai/search"]
    assert SECRET not in str(error.value)
    assert "private detail" not in str(error.value)


def test_timeouts_are_reported_without_echoing_request_secrets():
    def handle(req):
        raise httpx.ReadTimeout(f"private detail: {SECRET}", request=req)

    with ExaResearchProvider(SECRET, transport=httpx.MockTransport(handle)) as provider:
        with pytest.raises(ResearchTimeout) as error:
            provider.search(QUERY, 2, 2)

    assert SECRET not in str(error.value)


@pytest.mark.parametrize("response", [
    httpx.Response(200, text="x" * (512 * 1024 + 1)),
    httpx.Response(200, json={"results": "not a list"}),
    httpx.Response(200, text="{not valid JSON"),
])
def test_oversize_or_invalid_result_envelopes_fail_safely(response):
    with ExaResearchProvider(SECRET, transport=httpx.MockTransport(lambda _: response)) as provider:
        with pytest.raises(ResearchProviderError):
            provider.search(QUERY, 2, 2)


def test_reflected_credential_is_never_returned_as_metadata():
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"results": [
        {"url": f"https://example.org/{SECRET}", "title": "Unknown"},
        {"url": "https://example.org/paper", "title": f"reflect {SECRET}", "author": []},
    ]}))
    with ExaResearchProvider(SECRET, transport=transport) as provider:
        hits = provider.search(QUERY, 2, 2).hits

    assert len(hits) == 1
    assert hits[0].url == "https://example.org/paper" and hits[0].title is None and hits[0].author is None
