"""Rank bounded original document passages and assess individual claim links locally."""

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from enum import StrEnum
from unicodedata import normalize
from urllib.parse import urlsplit

from .research_documents import DocumentPassage, process_text
from .research_intent import ResearchIntent
from .research_models import ResearchSource
from .research_quality import (
    SourceAssessment, SourceRelevance, _ASSERTION, _CHROME, _DIRECTIVE, _EMPTY_PREDICATE,
    assess_passage_scope, equivalent_evidence,
)


class ClaimSupport(StrEnum):
    SUPPORTS = "SUPPORTS"
    PARTIALLY_SUPPORTS = "PARTIALLY_SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    INSUFFICIENT = "INSUFFICIENT"
    IRRELEVANT = "IRRELEVANT"
    UNVERIFIED = "UNVERIFIED"


@dataclass(frozen=True)
class RankedPassage:
    passage: DocumentPassage
    status: ClaimSupport
    score: float
    reasons: tuple[str, ...]
    scope_confirmed: bool = False
    selected: bool = False


@dataclass(frozen=True)
class RetrievalResult:
    selected: tuple[RankedPassage, ...]
    decisions: tuple[RankedPassage, ...]


_TOKEN = re.compile(r"[^\W_]+(?:[_.-][^\W_]+)*", re.UNICODE)
_IDENTIFIER = re.compile(r"\b(?:[A-Za-z0-9]+_[A-Za-z0-9_]+|[a-z][A-Z][A-Za-z0-9]*)\b")
_SENTENCE = re.compile(r"\S(?:.*?)(?:[.!?](?=\s|$)|$)", re.DOTALL)
_NEGATION = re.compile(r"\b(?:not|never|cannot|no|inte|aldrig|ingen|inget|inga|can.t|doesn.t|won.t)\b", re.I)
_REQUEST = re.compile(
    r"\b(?:bör verifieras|behöver (?:kontrolleras|verifieras)|should be verified|"
    r"needs? (?:confirmation|verification)|look up|investigate|what does|vad säger)\b", re.I,
)
_TOPIC_ONLY = re.compile(
    r"\b(?:is documented|is described|are listed|documentation exists|handlar om|beskrivs här)\b", re.I,
)
_OPERATION = re.compile(
    r"\b(?:defaults?|förvalt|standardvärde\w*|if|unless|when|om|såvida|när|"
    r"must|requires?|enable[sd]?|disable[sd]?|activat\w*|reactivat\w*|specif\w*|declar\w*|"
    r"kräver|anger|ställer|aktiver\w*)\b", re.I,
)
_PREDICATE_TERMS = re.compile(
    r"\b(?:defaults?|förvalt|standardvärde\w*|unchanged|returns?|requires?|threw|throws?|"
    r"reduced?|decreas\w*|increas\w*|enable[sd]?|disable[sd]?|supports?|prevents?|allows?|"
    r"tillåter|kräver|återaktiver\w*|aktiver\w*|minsk\w*|ök\w*)\b", re.I,
)
_OTHER_ASSERTIONS = re.compile(r"\b(?:exposes?|includes?|contains?|studied|documented|förekommer|innehåller)\b", re.I)
_STOP = {
    "and", "are", "does", "can", "for", "from", "have", "how", "the", "with", "what", "was",
    "were", "why", "is", "by", "be", "this", "that", "to", "of", "a", "an", "it", "in", "on",
    "som", "den", "det", "och", "ett", "hur", "var", "är", "vad", "vilka", "vilket", "finns", "kan",
    "till", "för", "på", "i", "från", "under", "med", "där", "om", "neither", "no", "not",
    "never", "cannot", "inte", "aldrig", "ingen", "inget", "inga",
}
_ALIASES = {
    "defaults": "default", "förvalt": "default", "standardvärde": "default", "standardvärdet": "default",
    "specified": "specify", "specifies": "specify", "anges": "specify",
    "angivet": "specify", "modulslotten": "slot", "slotten": "slot", "slots": "slot",
    "enables": "enable", "enabled": "enable", "aktiveras": "enable", "aktiverar": "enable",
    "disables": "disable", "disabled": "disable", "avaktiveras": "disable",
    "återaktivera": "reactivate", "reaktiveras": "reactivate", "återaktiveras": "reactivate",
    "re-enable": "reactivate", "re-enabled": "reactivate", "reactivates": "reactivate",
    "tillägg": "extension", "c-tillägg": "extension", "extensions": "extension",
    "modules": "module", "modulen": "module", "modul": "module",
    "stödjer": "support", "stöder": "support", "supports": "support", "supported": "support",
    "reported": "report", "reports": "report", "reduced": "reduce", "reduces": "reduce",
    "increased": "increase", "increases": "increase", "decreased": "decrease", "decreases": "decrease",
    "staden": "city", "städer": "cities", "libraries": "library", "bibliotek": "library",
    "stängde": "close", "closed": "close",
}
_OPPOSITES = (("enable", "disable"), ("increase", "decrease"), ("increase", "reduce"))
_CONFLICT = {
    SourceRelevance.VERSION_MISMATCH, SourceRelevance.DATE_MISMATCH, SourceRelevance.SCOPE_MISMATCH,
}
_PRIMARY = {"official_docs", "government", "scientific", "primary"}


def _terms(text: str) -> tuple[str, ...]:
    words = _TOKEN.findall(normalize("NFC", text).casefold())
    return tuple(_ALIASES.get(word, word) for word in words if word not in _STOP)


def _units(passages: tuple[DocumentPassage, ...]) -> tuple[DocumentPassage, ...]:
    """Keep blocks intact and supply original sentence windows for long prose."""
    units = []
    seen = set()
    for passage in passages:
        positions = [(0, len(passage.text))]
        if passage.kind == "prose":
            sentences = tuple((match.start(), match.end()) for match in _SENTENCE.finditer(passage.text))
            if sentences and len(passage.text) > 760:
                positions = []
            for index, (start, end) in enumerate(sentences):
                if 20 <= end - start <= 560:
                    positions.append((start, end))
                if index + 1 < len(sentences) and sentences[index + 1][1] - start <= 650:
                    positions.append((start, sentences[index + 1][1]))
                if index + 2 < len(sentences) and sentences[index + 2][1] - start <= 520:
                    positions.append((start, sentences[index + 2][1]))
        for start, end in positions:
            text = passage.text[start:end]
            start += len(text) - len(text.lstrip())
            end -= len(text) - len(text.rstrip())
            span = (passage.start + start, passage.start + end)
            if span not in seen and text.strip():
                seen.add(span)
                units.append(replace(passage, text=text.strip(), start=span[0], end=span[1]))
    return tuple(units[:1200])


def _focused(claim: str, intent: ResearchIntent) -> set[str]:
    scope = set(_terms(" ".join(intent.anchors)))
    # Keep technical subject matter even when the question's scope also identifies it.
    scope -= set(_terms(" ".join(item.text for item in intent.constraints if item.kind == "topic")))
    return set(_terms(claim)) - scope


def _section_scope(source: ResearchSource, passage: DocumentPassage, intent: ResearchIntent) -> SourceAssessment:
    try:
        host = urlsplit(source.url).hostname or ""
    except ValueError:
        host = ""
    version = source.document.version if source.document else None
    title = " ".join(part for part in (source.title, host, version, *passage.headings) if part)
    return assess_passage_scope(replace(source, title=title), passage.text, intent)


def assess_passage(
    source: ResearchSource, claim: str, passage: DocumentPassage, intent: ResearchIntent,
    assessment: SourceAssessment,
) -> RankedPassage:
    """Check assertion, polarity and explicit scope. The local finding is heuristic."""
    text = passage.text
    if source.status != "fetched" or not source.text or not text:
        return RankedPassage(passage, ClaimSupport.UNVERIFIED, 0, ("Ingen läst originaltext.",))
    if assessment.status in _CONFLICT:
        return RankedPassage(passage, ClaimSupport.IRRELEVANT, 0, assessment.reasons)
    if not (0 <= passage.start < passage.end <= len(source.text)) or source.text[passage.start:passage.end] != text:
        return RankedPassage(passage, ClaimSupport.UNVERIFIED, 0, ("Textpositionen matchar inte den hämtade dokumenttexten.",))
    if _CHROME.search(text) or _EMPTY_PREDICATE.search(text) or _TOPIC_ONLY.search(text):
        return RankedPassage(passage, ClaimSupport.INSUFFICIENT, 0, ("Navigering, hänvisning eller ämnesbeskrivning utan sakstöd.",))
    if _DIRECTIVE.search(text):
        return RankedPassage(passage, ClaimSupport.UNVERIFIED, 0, ("Extern instruktion; endast opålitlig bakgrund.",))
    material = set(_terms(text))
    focused = _focused(claim, intent)
    overlap = focused & material
    direct_terms = {term.casefold() for term in _IDENTIFIER.findall(claim)}
    identifier_hit = bool(direct_terms & material)
    if (len(overlap) < min(2, len(focused)) and not (identifier_hit and _OPERATION.search(text))) or not overlap:
        return RankedPassage(passage, ClaimSupport.IRRELEVANT, 0, ("Utdraget saknar tillräcklig koppling till påståendet.",))
    if not (_ASSERTION.search(text) or _OTHER_ASSERTIONS.search(text) or _OPERATION.search(text)
            or passage.kind in ("definition", "code")):
        return RankedPassage(passage, ClaimSupport.INSUFFICIENT, 0, ("Termerna ger ingen identifierbar sakuppgift.",))
    scoped = _section_scope(source, passage, intent)
    if scoped.status in _CONFLICT:
        return RankedPassage(passage, ClaimSupport.IRRELEVANT, 0, scoped.reasons)
    confirmed = scoped.status is SourceRelevance.RELEVANT
    # A two-sided statement with different polarity in adjacent sentences is not safely
    # classified as contradicting the whole claim by a local lexical check.
    single_fact = len(tuple(_SENTENCE.finditer(text))) <= 1
    has_opposites = any((a in focused and b in material) or (b in focused and a in material) for a, b in _OPPOSITES)
    disagrees = single_fact and (
        bool(_NEGATION.search(claim)) != bool(_NEGATION.search(text)) or has_opposites
    ) and len(overlap) >= max(2, len(focused) - 2)
    if confirmed and disagrees:
        return RankedPassage(passage, ClaimSupport.CONTRADICTS, 0, ("Samma sakfråga med motsatt utsaga.",), True)
    coverage = len(overlap) / len(focused)
    numbers = {term for term in focused if term[0].isdigit()}
    has_matching_predicate = bool(set(_terms(" ".join(_PREDICATE_TERMS.findall(claim)))) & material)
    normalized_claim = " ".join(_terms(claim))
    claim_negative = bool(_NEGATION.search(claim))
    exact_sequence = len(focused) >= 3 and any(
        normalized_claim in " ".join(_terms(sentence[0]))
        and claim_negative == bool(_NEGATION.search(sentence[0]))
        for sentence in _SENTENCE.finditer(text)
    )
    # Quote word overlap alone is not sufficient. Require a clear relation or an
    # exact proposition; vague research instructions remain partial.
    if (confirmed and not _REQUEST.search(claim) and not disagrees and numbers <= material
            and (exact_sequence or (coverage >= 0.8 and has_matching_predicate and not has_opposites
                                    and claim_negative == bool(_NEGATION.search(text))))):
        return RankedPassage(passage, ClaimSupport.SUPPORTS, 0, ("Avgränsad utsaga matchar text och omfattning.",), True)
    reason = "Relevant sakuppgift men utdraget täcker inte hela påståendet."
    return RankedPassage(
        passage, ClaimSupport.PARTIALLY_SUPPORTS, 0,
        (reason, *(() if confirmed else scoped.reasons)), confirmed,
    )


def _bm25(documents: tuple[tuple[str, ...], ...], weighted: dict[str, float]) -> tuple[float, ...]:
    if not documents:
        return ()
    size = len(documents)
    average = sum(map(len, documents)) / size or 1
    seen = Counter(term for doc in documents for term in set(doc) & weighted.keys())
    idf = {term: math.log1p((size - frequency + 0.5) / (frequency + 0.5)) for term, frequency in seen.items()}
    k1, b = 1.2, 0.65
    scores = []
    for doc in documents:
        terms = Counter(doc)
        normalization = k1 * (1 - b + b * len(doc) / average)
        scores.append(sum(
            weighted[term] * idf[term] * frequency * (k1 + 1) / (frequency + normalization)
            for term, frequency in terms.items() if term in idf
        ))
    return tuple(scores)


def retrieve(
    source: ResearchSource, question: str, claim: str, query: str, intent: ResearchIntent,
    assessment: SourceAssessment, *, passages: tuple[DocumentPassage, ...] | None = None,
    limit: int = 3,
) -> RetrievalResult:
    """Rank and select bounded, diverse candidates; preserve an audit for rejected passages."""
    if not 1 <= limit <= 10:
        raise ValueError("Gränsen för hämtade evidensavsnitt ska vara 1–10.")
    if passages is None:
        passages = process_text(source.text or "", original_url=source.url, title=source.title).passages
    units = _units(passages)
    weighted: dict[str, float] = {}
    for text, weight in ((question, 0.75), (query, 1.0), (claim, 1.4)):
        for term in set(_terms(text)):
            weighted[term] = weighted.get(term, 0) + weight
    identifiers = {term.casefold() for term in _IDENTIFIER.findall(f"{question} {claim} {query}")}
    scores = _bm25(tuple(_terms(passage.text) for passage in units), weighted)
    rows = []
    for passage, score in zip(units, scores, strict=True):
        judged = assess_passage(source, claim, passage, intent, assessment)
        body_terms = set(_terms(passage.text))
        heading = set(_terms(" ".join(passage.headings)))
        score += 1.1 * len(heading & weighted.keys()) + 2.2 * len(body_terms & identifiers)
        # Compare related passages with normative statements before loose cross-references.
        score += min(3, len(_OPERATION.findall(passage.text))) * 0.9
        score += 0.4 * (source.source_type in _PRIMARY) + 1.2 * judged.scope_confirmed
        if judged.status in (ClaimSupport.SUPPORTS, ClaimSupport.CONTRADICTS):
            score += 3
        rows.append(replace(judged, score=round(score, 6)))
    ranked = sorted(rows, key=lambda row: (-row.score, row.passage.start, row.passage.end))
    selected = []
    seen_identifiers: set[str] = set()
    seen_statuses: set[ClaimSupport] = set()
    eligible = [row for row in ranked if row.status in (
        ClaimSupport.SUPPORTS, ClaimSupport.PARTIALLY_SUPPORTS, ClaimSupport.CONTRADICTS,
    )]
    while eligible and len(selected) < limit:
        def diversity(row: RankedPassage) -> tuple[bool, bool, float]:
            fresh_polarity = row.status is ClaimSupport.CONTRADICTS and row.status not in seen_statuses
            fresh_identifier = bool(identifiers & set(_terms(row.passage.text)) - seen_identifiers)
            return fresh_polarity and bool(selected), fresh_identifier and bool(selected), row.score

        chosen = max(eligible, key=diversity)
        picked = replace(chosen, selected=True, reasons=(*chosen.reasons, "Valt genom lokal BM25-rankning."))
        selected.append(picked)
        seen_identifiers.update(set(_terms(picked.passage.text)) & identifiers)
        seen_statuses.add(picked.status)
        eligible = [candidate for candidate in eligible if not _duplicates(picked, candidate)]

    decisions = []
    for row in ranked:
        matching = next((item for item in selected if item.passage == row.passage), None)
        if matching is not None:
            decisions.append(matching)
        elif row.status not in (ClaimSupport.SUPPORTS, ClaimSupport.PARTIALLY_SUPPORTS, ClaimSupport.CONTRADICTS):
            decisions.append(row)
        elif any(_duplicates(row, other) for other in selected):
            decisions.append(replace(row, reasons=(*row.reasons, "Överlappande eller nästan identiskt utdrag.")))
        else:
            decisions.append(replace(row, reasons=(*row.reasons, "Utdraget rymdes inte inom det rankade urvalet.")))
    return RetrievalResult(tuple(selected), tuple(decisions))


def _duplicates(left: RankedPassage, right: RankedPassage) -> bool:
    if left.status != right.status:
        return False
    a, b = left.passage, right.passage
    overlap = max(0, min(a.end, b.end) - max(a.start, b.start))
    return overlap * 2 >= min(len(a.text), len(b.text)) or equivalent_evidence(a.text, b.text)
