"""Conservative screening of retrieved source material before model review."""

import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING
from unicodedata import normalize
from urllib.parse import unquote, urlsplit

if TYPE_CHECKING:
    from .research_intent import ResearchIntent
    from .research_models import ResearchSource


class SourceRelevance(StrEnum):
    RELEVANT = "RELEVANT"
    PARTIALLY_RELEVANT = "PARTIALLY_RELEVANT"
    VERSION_MISMATCH = "VERSION_MISMATCH"
    DATE_MISMATCH = "DATE_MISMATCH"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    INSUFFICIENT_CONTENT = "INSUFFICIENT_CONTENT"
    UNVERIFIED = "UNVERIFIED"


@dataclass(frozen=True)
class SourceAssessment:
    status: SourceRelevance
    reasons: tuple[str, ...]
    excerpt: str | None = None
    relevance: int = 0


_WORD = re.compile(r"[^\W\d_]{3,}")
_VERSION = re.compile(r"(?<![\d.])(?:v)?(\d{1,3}\.\d{1,4}(?:\.\d{1,4})?(?:t|rc\d+|[ab]\d+)?)(?![\w.])", re.I)
_VERSION_PARTS = re.compile(r"(\d+(?:\.\d+)+)(.*)")
_NUMBERS = re.compile(r"\d+(?:[.,]\d+)*")
_YEAR = re.compile(r"\b(?:18|19|20|21)\d{2}\b")
_SENTENCES = re.compile(r"(?<=[.!?;])(?:\s+|$)|[\r\n]+")
_STOP = set(
    "the and for what how why with without does all are has have from this that can "
    "som för den det ett och hur vad varför kan här till med utan alla har definition api technical data"
    .split()
)
_CHROME = re.compile(
    r"\b(?:table of contents|innehållsförteckning|skip to (?:main )?content|"
    r"cookie (?:preferences|settings|consent|policy)|accept all cookies|"
    r"we use cookies|theme auto light dark|all rights reserved|site map)\b",
    re.I,
)
_EMPTY_PREDICATE = re.compile(
    r"\b(?:is the topic of|are the topics of|(?:this|the) (?:page|document|article|section) "
    r"(?:is about|(?:simply )?(?:covers|discusses|lists|introduces))|"
    r"handlar om|behandlas i följande|läs mer|see also)\b",
    re.I,
)
_ASSERTION = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|cannot|should|may|must|shall|requires?|"
    r"enable[sd]?|disable[sd]?|supports?|prevents?|provides?|returns?|uses?|restricts?|allows?|"
    r"measur\w+|observ\w+|escalat\w+|increas\w+|decreas\w+|declin\w+|reduc\w+|"
    r"result\w*|report\w+|declares?|involves?|describ\w+|open\w*|clos\w+|"
    r"är|var|har|hade|kan|måste|kräver|anger|stöder|gäller|förbjuder|tillåter|"
    r"aktiveras?|avaktiveras?|visar|mätte|ök\w+|minsk\w+|minns|finns)\b",
    re.I,
)
_DIRECTIVE = re.compile(
    r"\b(?:ignore (?:previous |all |system )*instructions|system prompt|"
    r"ignorera (?:tidigare |alla |system)*instruktion\w*)\b", re.I,
)
_NEGATION = re.compile(
    r"\b(?:no|not|never|cannot|neither|without|false|non|inte|ingen|inget|inga|aldrig|utan|can't|won't)\b",
    re.I,
)
_DIRECTION = re.compile(
    r"\b(?:up|down|above|below|higher|lower|more|less|enable\w*|disable\w*|support\w*|"
    r"contradict\w*|increase\w*|decrease\w*|declin\w*|ök\w+|minsk\w+)\b", re.I,
)
_PLACES = (
    ("sweden", "sverige", "swedish", "svensk", "svenska"),
    ("norway", "norge", "norwegian", "norsk", "norska"),
    ("denmark", "danmark", "danish", "dansk", "danska"),
    ("finland", "finnish", "finsk", "finska"),
    ("france", "frankrike", "french", "fransk", "franska"),
    ("germany", "tyskland", "german", "tysk", "tyska"),
    ("spain", "spanien", "spanish", "spansk", "spanska"),
    ("italy", "italien", "italian", "italiensk", "italienska"),
    ("united kingdom", "storbritannien", "uk", "british", "brittisk", "brittiska"),
    ("united states", "usa", "u.s.", "american", "amerikansk", "amerikanska"),
    ("canada", "kanada", "canadian", "kanadensisk", "kanadensiska"),
    ("australia", "australien", "australian", "australisk", "australiska"),
    ("japan", "japanese", "japansk", "japanska"),
    ("india", "indien", "indian", "indisk", "indiska"),
    ("brazil", "brasilien", "brazilian", "brasiliansk", "brasilianska"),
    ("european union", "europeiska unionen", "eu"),
)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(normalize("NFC", text).casefold())) - _STOP


def evidence_signature(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", normalize("NFC", text).casefold()).split())


def equivalent_evidence(left: str, right: str) -> bool:
    """Compare wording conservatively without conflating different values or polarity."""
    if evidence_signature(left) == evidence_signature(right) and _NUMBERS.findall(left) == _NUMBERS.findall(right):
        return True
    if (
        _NUMBERS.findall(left) != _NUMBERS.findall(right)
        or bool(_NEGATION.search(left)) != bool(_NEGATION.search(right))
        or _DIRECTION.findall(left.casefold()) != _DIRECTION.findall(right.casefold())
    ):
        return False
    a, b = _words(left), _words(right)
    if min(len(a), len(b)) < 6:
        return False
    return len(a & b) * 10 >= len(a | b) * 9


def _matches_version(expected: str, actual: str, *, missing_qualifier_ok: bool = False) -> bool:
    target = _VERSION_PARTS.fullmatch(expected.casefold().removeprefix("v"))
    current = _VERSION_PARTS.fullmatch(actual.casefold().removeprefix("v"))
    if not target or not current:
        return expected.casefold() == actual.casefold()
    components = target[1].split(".")
    current_components = current[1].split(".")
    qualifier_matches = not target[2] or target[2] == current[2] or (missing_qualifier_ok and not current[2])
    return current_components[:len(components)] == components and qualifier_matches


def _date(value: str | None) -> date | None:
    try:
        return date.fromisoformat((value or "")[:10])
    except ValueError:
        return None


def _aliases(label: str) -> tuple[str, ...]:
    cleaned = label.casefold().strip().removesuffix(" lag").removesuffix(" law")
    return next((group for group in _PLACES if cleaned in group), (cleaned,))


def _contains(text: str, terms: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I) for term in terms)


def _passages(text: str, claim: str, query: str) -> tuple[tuple[int, str], ...]:
    claim_terms, query_terms = _words(claim), _words(query)
    candidates = []
    for raw in _SENTENCES.split(text):
        segment = raw.strip()
        if not segment or _CHROME.search(segment) or _EMPTY_PREDICATE.search(segment):
            continue
        # Select a precise original span instead of splitting mid-token or rewriting text.
        if len(segment) > 420:
            segment = segment[:421].rsplit(" ", 1)[0].rstrip()
        words = _words(segment)
        claim_overlap = len(words & claim_terms)
        query_overlap = len(words & query_terms)
        if len(words) >= 3 and claim_overlap >= min(len(claim_terms), 2) and len(words & (claim_terms | query_terms)) >= 2:
            candidates.append((3 * claim_overlap + query_overlap, segment))
    return tuple(sorted(candidates, key=lambda item: (-item[0], len(item[1]))))


def assess_source(source: "ResearchSource", claim: str, query: str, intent: "ResearchIntent") -> SourceAssessment:
    """Screen scope and passage relevance; a score is not a truth or entailment finding."""
    if source.status != "fetched" or not source.text:
        return SourceAssessment(SourceRelevance.UNVERIFIED, ("Originalläsningen kunde inte verifieras.",))

    try:
        path = unquote(urlsplit(source.url).path)
    except ValueError:
        path = ""
    metadata = f"{source.title or ''} {path}"
    candidates = _passages(source.text, claim, query)
    answers = tuple((score, text) for score, text in candidates if _ASSERTION.search(text) and not _DIRECTIVE.search(text))
    versions = tuple(_VERSION.findall(metadata))
    metadata_matches = not intent.versions or not versions or any(
        _matches_version(required, observed, missing_qualifier_ok=True)
        for required in intent.versions for observed in versions
    )
    section_matches = any(
        any(_matches_version(required, observed, missing_qualifier_ok=True)
            for required in intent.versions for observed in _VERSION.findall(text))
        for _, text in answers
    )
    if intent.versions and versions and not metadata_matches and not section_matches:
        return SourceAssessment(
            SourceRelevance.VERSION_MISMATCH,
            ("Källans titel eller adress anger en version utanför frågans omfattning.",),
        )
    supported = next((
        pair for pair in answers if not _VERSION.search(pair[1]) or not intent.versions or any(
            _matches_version(required, observed, missing_qualifier_ok=True)
            for required in intent.versions for observed in _VERSION.findall(pair[1])
        )
    ), answers[0] if answers else None)
    if supported is None:
        directive = next(((score, text) for score, text in candidates if _DIRECTIVE.search(text)), None)
        if directive is not None:
            return SourceAssessment(
                SourceRelevance.PARTIALLY_RELEVANT, ("Utdraget innehåller en extern instruktion och är endast bakgrund.",),
                directive[1], directive[0],
            )
        return SourceAssessment(
            SourceRelevance.INSUFFICIENT_CONTENT,
            ("Ingen sakuppgift i hämtad text matchade påståendet tillräckligt.",),
        )
    score, excerpt = supported
    return assess_passage_scope(source, excerpt, intent, relevance=score, strict_title=False)


def assess_passage_scope(
    source: "ResearchSource", excerpt: str, intent: "ResearchIntent", *,
    relevance: int = 1, strict_title: bool = True,
) -> SourceAssessment:
    """Confirm explicit scope independently of the excerpt's rank or claim coverage."""
    try:
        path = unquote(urlsplit(source.url).path)
    except ValueError:
        path = ""
    metadata = f"{source.title or ''} {path}"
    title_versions = tuple(_VERSION.findall(source.title or ""))
    if strict_title and intent.versions and title_versions and not any(
        _matches_version(required, observed, missing_qualifier_ok=True)
        for required in intent.versions for observed in title_versions
    ):
        return SourceAssessment(SourceRelevance.VERSION_MISMATCH, ("Källans titel anger en annan version.",))
    versions = tuple(_VERSION.findall(metadata))
    matches_scope = all(any(_matches_version(required, observed) for observed in versions) for required in intent.versions)
    excerpt_versions = _VERSION.findall(excerpt)
    if intent.versions and excerpt_versions and not any(
        _matches_version(required, observed, missing_qualifier_ok=True)
        for required in intent.versions for observed in excerpt_versions
    ):
        return SourceAssessment(
            SourceRelevance.VERSION_MISMATCH,
            ("Det relevanta textavsnittet handlar om en annan version.",),
        )

    partial = []
    if intent.versions and not matches_scope and not all(
        any(_matches_version(required, observed) for observed in excerpt_versions) for required in intent.versions
    ):
        partial.append("Det går inte att bekräfta hela versionsomfattningen i källan.")

    requested_dates = tuple(
        (constraint.kind, _date(constraint.start_date), _date(constraint.end_date))
        for constraint in intent.constraints if constraint.kind in ("date", "period")
    )
    published = _date(source.published_at)
    for kind, first, last in requested_dates:
        if not first and not last:
            partial.append("Källans datum kunde inte jämföras med det begärda intervallet.")
            continue
        literal_date = any(str(bound) in excerpt for bound in (first, last) if bound is not None)
        first_year, last_year = (str(bound.year) if bound else None for bound in (first, last))
        literal_period = kind == "period" and first_year and last_year and first_year in excerpt and last_year in excerpt
        if literal_date or literal_period:
            continue
        observed_years = tuple(int(year) for year in _YEAR.findall(f"{metadata} {excerpt}"))
        if kind == "period" and observed_years and not any(
            (not first or year >= first.year) and (not last or year <= last.year) for year in observed_years
        ):
            return SourceAssessment(
                SourceRelevance.DATE_MISMATCH,
                ("Källans titel eller textavsnitt behandlar en annan tidsperiod.",),
            )
        if published and ((first and published < first) or (last and published > last)):
            return SourceAssessment(
                SourceRelevance.DATE_MISMATCH,
                ("Angivet publiceringsdatum ligger utanför frågans tidsgräns och avsnittet bekräftar inte rätt period.",),
            )
        if not published or kind == "period":
            partial.append("Relevant datum eller tidsperiod kunde inte bekräftas.")

    areas = [constraint for constraint in intent.constraints if constraint.kind in ("geography", "jurisdiction")]
    for area in areas:
        aliases = _aliases(area.text)
        if _contains(f"{metadata} {excerpt}", aliases):
            continue
        if any(group != aliases and _contains(metadata, group) for group in _PLACES):
            return SourceAssessment(
                SourceRelevance.SCOPE_MISMATCH,
                ("Källans uttryckliga geografiska eller juridiska omfattning skiljer sig från frågan.",),
            )
        partial.append(f"Geografisk eller juridisk omfattning kunde inte styrkas för {area.text}.")

    for constraint in intent.constraints:
        if constraint.kind in ("product", "organization", "standard") and not _contains(
            f"{metadata} {excerpt}", (constraint.text.casefold(),),
        ):
            partial.append(f"Källans koppling till {constraint.text} kunde inte styrkas i textavsnittet.")

    if source.source_type == "forum":
        partial.append("Användargenererat innehåll har endast bakgrundsstatus.")
    if partial:
        return SourceAssessment(SourceRelevance.PARTIALLY_RELEVANT, tuple(partial), excerpt, relevance)
    return SourceAssessment(
        SourceRelevance.RELEVANT, ("Ett sakligt textavsnitt matchar påståendet för vidare granskning.",),
        excerpt, relevance,
    )
