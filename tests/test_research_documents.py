import httpx
import pytest

from backend.research_documents import process_text, process_html
from backend.research_provider import DocumentUnavailable, PublicDocumentReader


ORIGINAL = "https://example.org/latest/start"
FINAL = "https://example.org/2.7/api"


def test_html_keeps_passage_hierarchy_offsets_definitions_and_intact_code():
    html = (
        '<title>Widget API — 2.7</title><nav><a href="/2.6/api">Old version</a></nav>'
        '<main><section id="storage"><h1>Storage API</h1><h2 id="cache">Cache mode</h2>'
        '<dl><dt id="MODE_ON"><code>MODE_ON</code></dt>'
        '<dd>Turns on the cache by default.</dd></dl>'
        '<pre>if mode:\n    open_cache()\n    close_cache()</pre>'
        '<p>Read the <a href="/2.7/config#mode">configuration guide</a>.</p></section></main>'
    )
    document = process_html(html, original_url=ORIGINAL, final_url=FINAL)
    assert (document.original_url, document.final_url, document.title, document.version) == (
        ORIGINAL, FINAL, "Widget API — 2.7", "2.7",
    )
    assert all(document.text[part.start:part.end] == part.text for part in document.passages)
    code = next(part for part in document.passages if part.kind == "code")
    assert code.text == "if mode:\n    open_cache()\n    close_cache()"
    assert code.headings == ("Storage API", "Cache mode")
    assert code.anchor == "cache"
    definition = next(part for part in document.passages if part.kind == "definition")
    assert definition.text == "MODE_ON\nTurns on the cache by default."
    assert definition.anchor == "MODE_ON"
    assert "Old version" not in document.text
    assert {link.url for link in document.links} == {
        "https://example.org/2.6/api", "https://example.org/2.7/config#mode",
    }


def test_plain_long_passage_is_split_with_bounded_overlap_and_no_broken_words():
    sentences = " ".join(f"Sentence {i} has a technical result." for i in range(150))
    document = process_text(sentences, original_url=ORIGINAL, max_text_chars=4200)
    assert len(document.text) <= 4200
    assert len(document.passages) > 2
    assert all(len(part.text) <= 1200 and part.text == document.text[part.start:part.end] for part in document.passages)
    assert any(first.end > second.start for first, second in zip(document.passages, document.passages[1:]))
    assert all(part.start == 0 or document.text[part.start - 1].isspace() for part in document.passages)


def test_plain_markdown_headings_and_code_remain_available_as_separate_passages():
    document = process_text(
        "# Configuration\n\n## Locking\n\nUse the safe mode.\n\n```python\nif ready:\n    lock()\n```",
        original_url=ORIGINAL,
    )
    code = next(part for part in document.passages if part.kind == "code")
    assert code.text == "if ready:\n    lock()"
    assert code.headings == ("Configuration", "Locking")
    assert code.original_line == 8
    assert document.text[code.start:code.end] == code.text


def test_html_keeps_public_candidates_and_filters_unsafe_or_hidden_links():
    html = (
        '<head><base href="https://attacker.invalid/"><link rel="next" href="./chapter2"></head>'
        '<main><a href="javascript:alert(1)">JS</a><a href="http://user:pass@example.org/">Auth</a>'
        '<a href="http://127.0.0.1/admin">Loopback</a><a href="https://example.org:8080/a">Port</a>'
        '<div hidden><a href="/hidden">Hidden</a></div><script src="/active"></script>'
        '<a href="../reference">Reference</a><a href="#detail">Same page section</a></main>'
    )
    document = process_html(html, original_url=ORIGINAL, final_url=FINAL)
    assert {link.url for link in document.links} == {
        "https://example.org/2.7/chapter2", "https://example.org/reference", f"{FINAL}#detail",
    }


def test_reader_bounded_fetch_tracks_wire_bytes_and_redirect_metadata():
    html = b"<title>Widget 2.7</title><h1>Overview</h1><p>Cache mode is enabled.</p>"

    def handle(request):
        if request.url.path == "/latest/start":
            return httpx.Response(302, headers={"Location": FINAL})
        return httpx.Response(200, headers={"Content-Type": "text/html"}, content=html)

    reader = PublicDocumentReader(
        resolver=lambda host, port: ("93.184.215.14",), transport=httpx.MockTransport(handle),
    )
    doc = reader.fetch_bounded(ORIGINAL, 1, len(html))
    assert doc.downloaded_bytes == len(html)
    assert doc.document.original_url == ORIGINAL and doc.document.final_url == FINAL
    with pytest.raises(DocumentUnavailable) as err:
        reader.fetch_bounded(ORIGINAL, 1, len(html) - 1)
    assert err.value.reason == "SIZE_LIMIT"


def test_default_wire_limit_handles_large_public_pages_but_respects_bound():
    content = b"<p>Relevant material appears after long unrendered markup.</p>"
    body = b"<!-- " + b" " * 300_000 + b" -->" + content
    provider = PublicDocumentReader(
        resolver=lambda host, port: ("93.184.215.14",),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, headers={"Content-Type": "text/html"}, content=body)),
    )
    assert provider.fetch(FINAL, 1).document.passages[0].text.startswith("Relevant material")
    with pytest.raises(DocumentUnavailable):
        provider.fetch_bounded(FINAL, 1, 299_000)


def test_deeply_nested_blocked_html_is_rejected_with_download_accounting():
    body = ("<nav>" + "<div>" * 150 + "Do not retain this.").encode()
    provider = PublicDocumentReader(
        resolver=lambda host, port: ("93.184.215.14",),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, headers={"Content-Type": "text/html"}, content=body)),
    )
    with pytest.raises(DocumentUnavailable) as error:
        provider.fetch(FINAL, 1)
    assert error.value.reason == "PARSE"
    assert error.value.downloaded_bytes == len(body)
