from backend.research_discovery import discover_links
from backend.research_documents import DocumentLink, ProcessedDocument
from backend.research_intent import analyze_intent


def test_navigation_keeps_discovered_same_origin_versioned_links_and_anchor():
    url = "https://docs.example.org/manual/current"
    links = (
        DocumentLink("https://docs.example.org/manual/5.2#isolation", "DatabaseKit 5.2 isolation"),
        DocumentLink("https://docs.example.org/manual/6.0", "DatabaseKit 6.0 isolation"),
        DocumentLink("https://elsewhere.example.org/manual/5.2", "DatabaseKit 5.2"),
        DocumentLink("https://127.0.0.1/manual/5.2", "DatabaseKit 5.2"),
        DocumentLink("https://docs.example.org/manual/5.2?secret=x", "DatabaseKit 5.2"),
    )
    document = ProcessedDocument(url, url, "DatabaseKit", None, "", (), links)
    found = discover_links(document, analyze_intent("Does DatabaseKit 5.2 support isolation?"), "isolation mode")
    assert tuple(item.url for item in found) == ("https://docs.example.org/manual/5.2#isolation",)
    assert found[0].fetch_url == "https://docs.example.org/manual/5.2"
