import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.private_replay

from backend.citation_text import CitationMatch, match_citation, normalize_visible


ROOT = Path(__file__).resolve().parents[1]


def test_archived_citations_match_visible_wording_without_rewriting_original():
    archived = json.loads((ROOT / "reports" / "fas-5.2-live-2026-12-09.json").read_bytes())["result"]
    evidence = {item["id"]: item["excerpt"] for item in archived["research"]["evidence"]}
    citations = archived["synthesis"]["source_citations"]
    assert len(citations) == 2
    for citation in citations:
        original = evidence[citation["evidence_id"]]
        assert citation["quote"] not in original
        assert match_citation(original, citation["quote"]) is CitationMatch.NORMALIZED_EXACT
        assert ":c:" in original


def test_original_matches_remain_distinguishable():
    assert match_citation("Core fact. Dose is 5 mg.", "Dose is 5 mg.") is CitationMatch.EXACT_ORIGINAL
    assert match_citation("Dose\nis   5 mg.", "Dose is 5 mg.") is CitationMatch.NORMALIZED_EXACT


def test_inline_markup_and_html_entities_render_to_preserved_text():
    report = '<p>**Library** version <code>4.12</code> uses _CACHE_MAX_ &amp; ≤ 3.</p><p>Use `cache_size`.</p>'
    assert normalize_visible(report) == "Library version 4.12 uses CACHE_MAX & ≤ 3. Use cache_size."
    assert match_citation(report, "Library version 4.12 uses CACHE_MAX & ≤ 3.") is CitationMatch.NORMALIZED_EXACT


@pytest.mark.parametrize(("excerpt", "quote"), [
    (":c:func:`reset_cache` returns 9.", "reset_class returns 9."),
    ("Library 4.12 uses **cache**.", "Library 4.1 uses cache."),
    ("The API is **not** enabled.", "The API is enabled."),
    ("The API is **not** enabled.", "enabled."),
    ("Run `--cache_limit=500`.", "Run --cache_limit=50."),
    ("Settings use `CACHE_MAX_COUNT`.", "CACHE_MAX"),
    ("Version 4.12.3 was withdrawn.", "Version 4.12"),
    ("Density reached &#8722;5 g/L.", "5 g/L."),
    ("Sample result was 5<sup>2</sup>.", "Sample result was 52."),
    ("This is `<em>literal</em>` code.", "This is literal code."),
    ("An unknown role is :unknown:`system value`.", "An unknown role is system value."),
    ("A `C++` module.", "C+"),
    ("A `C#` module.", "C"),
    ("Density reached 12,5 g/L.", "5 g/L."),
])
def test_changed_fact_or_difference_in_visible_markup_is_rejected(excerpt, quote):
    assert match_citation(excerpt, quote) is CitationMatch.REJECTED


def test_supported_inline_markup_never_changes_entity_encoded_visible_tags():
    assert normalize_visible("&lt;em&gt;diagnostic&lt;/em&gt;") == "<em>diagnostic</em>"
    assert normalize_visible("`&amp;`") == "&amp;"
    assert normalize_visible("1 < 4 and 7 > 2") == "1 < 4 and 7 > 2"


def test_fenced_code_and_html_pre_whitespace_stay_literal():
    original = "if ready:\n    transfer()\nfinish()"
    altered_indent = "if ready:\n    transfer()\n    finish()"
    for block in (f"```python\n{original}\n```", f"<pre>{original}</pre>"):
        assert original in normalize_visible(block)
        assert match_citation(block, original) is CitationMatch.EXACT_ORIGINAL
        assert match_citation(block, altered_indent) is CitationMatch.REJECTED
