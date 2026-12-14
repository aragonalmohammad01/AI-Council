"""Rank explicitly observed, same-origin navigation links before the reader checks them."""

import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit, urlunsplit

from .research_documents import ProcessedDocument
from .research_intent import ResearchIntent


_TOKEN = re.compile(r"[\w]{3,}|\d+(?:\.\d+)+")
_VERSION = re.compile(r"(?<![\w.])v?(\d+(?:\.\d+){1,2})(?![\w.])", re.I)
_GENERIC = frozenset({"http", "https", "html", "manual", "documentation", "docs", "document", "reference",
                      "previous", "next", "current", "navigation", "search", "version", "latest"})


@dataclass(frozen=True)
class DiscoveredLink:
    url: str
    fetch_url: str
    label: str
    score: int


def discover_links(document: ProcessedDocument, intent: ResearchIntent, query: str) -> tuple[DiscoveredLink, ...]:
    """Keep actual local links. DNS, redirect policy and public routing belong to the reader."""
    origin = urlsplit(document.final_url)
    if origin.scheme != "https" or not origin.hostname:
        return ()
    want = {word.casefold() for word in _TOKEN.findall(query)} - _GENERIC
    candidates: dict[str, DiscoveredLink] = {}
    for link in document.links:
        try:
            target = urlsplit(link.url)
            if (
                target.scheme != "https" or target.hostname != origin.hostname or target.port != origin.port
                or target.username is not None or target.password is not None or target.query
            ):
                continue
        except ValueError:
            continue
        fetch_url = urlunsplit((target.scheme, target.netloc, target.path, "", ""))
        if target.path == origin.path or not target.path or len(fetch_url) > 2048:
            continue
        label = f"{link.label} {unquote(target.path)} {unquote(target.fragment)}"
        observed = set(_VERSION.findall(label))
        matches_version = any(actual == wanted or actual.startswith(f"{wanted}.")
                              for wanted in intent.versions for actual in observed)
        if intent.versions and observed and not matches_version:
            continue
        overlap = len(want.intersection(word.casefold() for word in _TOKEN.findall(label)))
        score = 4 * int(matches_version) + 2 * overlap
        if score < 2:
            continue
        candidate = DiscoveredLink(link.url, fetch_url, link.label, score)
        if fetch_url not in candidates or candidates[fetch_url].score < score:
            candidates[fetch_url] = candidate
    return tuple(sorted(candidates.values(), key=lambda item: (-item.score, item.fetch_url)))
