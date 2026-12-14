"""Prioritize and fund research locally. Search results stay untrusted until fetched."""

import re
from collections.abc import Callable
from concurrent.futures import wait
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from itertools import islice
from threading import Event
from time import perf_counter
from typing import TypeVar, get_args
from unicodedata import normalize
from urllib.parse import urlsplit

from .citation_text import CitationMatch, match_citation, normalize_visible
from .council import background_request
from .debate_context import _json
from .debate_memory import DebateMemory
from .debate_models import DebateTurn, Synthesis
from .research_discovery import discover_links
from .research_intent import QueryPlan, ResearchIntent, analyze_intent, plan_query
from .research_models import (
    AttributedReview, CitationAudit, CitationResolution, Evidence, EvidenceGap, PassageAudit, QueryDecision, Relation, ResearchCharge,
    ResearchLimits, ResearchNeed, ResearchRequest, ResearchResult, ResearchSource, SourceAssessmentRecord, SourceType,
)
from .research_provider import DocumentReader, ResearchProvider, ResearchProviderError, ResearchTimeout
from .research_quality import SourceRelevance, assess_source, equivalent_evidence
from .research_retrieval import ClaimSupport, retrieve
from .research_subquestions import detect_subquestions, subquestion_query


_PRIVATE = re.compile(
    r"(?i)(?:\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\d(?:[\s()+-]*\d){6,}"
    r"|\b(?:https?://|localhost\b|(?:10|127|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d)"
    r"|\b(?:sk-[\w-]{10,}|(?:password|lösenord|passport|personnummer|api[- ]?key|private key)\b))"
)
_WORD = re.compile(r"[^\W\d_]{3,}")
_CALENDAR_DATE = re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b")
_TEMPORAL_ID = re.compile(r"\b\d+(?:[.\-/]\d+)*\b")
_CONTRAST = re.compile(r"(?i)\b(?:contradict\w*|disprov\w*|counterevidence|motbevis\w*|motsäger|motstrid\w*)\b")
_SOURCE_LINK = re.compile(r"\b(S[0-9]+)(?::([AG][0-9]+))?\b")
_NEGATION = re.compile(r"\b(?:not|never|cannot|no|inte|aldrig|ingen|inget|inga)\b", re.I)
_CITATION_SENTENCE = re.compile(r"(?<=[.!?])\s+(?!\[)|\n+")
_MAX_PASSAGE_AUDIT = 20_000
_GENERIC = set("the and that this with for from how what which does can about source official data hur vad vilken vilka från till eller som det ett och den för med kan att har sök källa fakta".split())
_Answer = TypeVar("_Answer")


@dataclass(frozen=True)
class ResearchSnapshot:
    data: dict
    visible: dict[str, str]
    omitted: tuple[str, ...]


def _words(text: str) -> set[str]:
    return set(_WORD.findall(normalize("NFC", text).casefold())) - _GENERIC


def _search_key(text: str) -> frozenset[str]:
    return frozenset(_words(text))


def _private(text: str, intent: ResearchIntent) -> bool:
    allowed_dates = {part for anchor in intent.anchors for part in _CALENDAR_DATE.findall(anchor)}
    scrubbed = _CALENDAR_DATE.sub(lambda match: " " if match[0] in allowed_dates else match[0], text)
    return bool(_PRIVATE.search(scrubbed))


def _similar(left: frozenset[str], right: frozenset[str]) -> bool:
    return bool(left and right and len(left & right) * 5 >= len(left | right) * 4)


def _source_type(url: str, supplied: str | None) -> SourceType:
    if supplied in get_args(SourceType) and supplied != "unknown":
        return supplied
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return "unknown"
    if host in {"doi.org", "arxiv.org", "pubmed.ncbi.nlm.nih.gov"}:
        return "scientific"
    if host in {"regeringen.se", "www.regeringen.se", "riksdagen.se", "www.riksdagen.se",
                "scb.se", "www.scb.se"} or host.endswith((".gov", ".gov.uk")):
        return "government"
    if host in {"docs.python.org", "developer.mozilla.org", "learn.microsoft.com", "docs.github.com"}:
        return "official_docs"
    if host.startswith(("forum.", "forums.", "discuss.", "community.")):
        return "forum"
    return "unknown"


class ResearchCoordinator:
    def __init__(
        self, provider: ResearchProvider, reader: DocumentReader, limits: ResearchLimits,
        on_event: Callable[[str, object], None] | None = None,
    ) -> None:
        self.provider = provider
        self.reader = reader
        self.limits = limits
        self.on_event = on_event
        self.requests: list[ResearchRequest] = []
        self.sources: dict[str, ResearchSource] = {}
        self.evidence: dict[str, Evidence] = {}
        self.reviews: list[AttributedReview] = []
        self.charges: list[ResearchCharge] = []
        self.limitations: dict[str, None] = {}
        self.rounds = self.searches = self.documents = 0
        self.intent: ResearchIntent | None = None
        self.queries: list[QueryDecision] = []
        self.source_assessments: dict[tuple[str, str], SourceAssessmentRecord] = {}
        self.passage_audit: list[PassageAudit] = []
        self.document_bytes_accounted = self.linked_documents = 0
        self.research_seconds = 0.0
        self._query_cache: list[tuple[QueryPlan, tuple[str, ...]]] = []
        self._correct_next: dict[str, ResearchRequest] = {}
        self._search_blocked = False
        self._complement_quote: Decimal | None = None
        self._gaps: dict[str, str] = {}
        self._subquestions: tuple[ResearchRequest, ...] = ()
        self.overrun = False

    def result(self) -> ResearchResult:
        return ResearchResult(
            tuple(self.requests), tuple(self.sources.values()), tuple(self.evidence.values()), tuple(self.reviews),
            tuple(self.charges), tuple(self.limitations), self.rounds, self.searches, self.documents,
            self.intent.constraints if self.intent else (), tuple(self.queries), tuple(self.source_assessments.values()),
            tuple(self.passage_audit), self.evidence_gaps(), self.document_bytes_accounted, self.linked_documents,
        )

    def evidence_gaps(self) -> tuple[EvidenceGap, ...]:
        central = {request.claim_id for request in self._subquestions}
        needs = {request.claim_id: request.need.claim for request in (*self._subquestions, *self.requests)}
        evidence: dict[str, list[Evidence]] = {}
        for item in self.evidence.values():
            evidence.setdefault(item.claim_id, []).append(item)
        gaps = []
        for claim_id, claim in needs.items():
            items = evidence.get(claim_id, [])
            strong = {item.claim_support for item in items if item.scope_confirmed}
            scoped_ids = {item.id for item in items if item.scope_confirmed}
            disputed = any(review.review.evidence_id in scoped_ids and review.review.relation == Relation.CONTRADICTS
                           for review in self.reviews)
            if disputed and ClaimSupport.SUPPORTS in strong:
                strong.add(ClaimSupport.CONTRADICTS)
            status = ("CONFLICTING" if {ClaimSupport.SUPPORTS, ClaimSupport.CONTRADICTS} <= strong
                      else "SUPPORTED" if ClaimSupport.SUPPORTS in strong
                      else "CONTRADICTED" if ClaimSupport.CONTRADICTS in strong
                      else "PARTIAL" if items else "MISSING")
            gaps.append(EvidenceGap(claim_id, claim, status, tuple(item.id for item in items), claim_id in central))
        return tuple(gaps)

    def _supported(self, claim_id: str) -> bool:
        return any(gap.claim_id == claim_id and gap.status == "SUPPORTED" for gap in self.evidence_gaps())

    @property
    def correction_pending(self) -> bool:
        return (
            bool(self._correct_next) and not self._search_blocked and not self.overrun
            and self.rounds < self.limits.max_rounds and self.searches < self.limits.max_searches
        )

    def _emit(self, kind: str, payload: object) -> None:
        if self.on_event:
            self.on_event(kind, payload)

    def limit(self, message: str) -> None:
        if message not in self.limitations:
            self.limitations[message] = None
            self._emit("limitation", message)

    def _requests(
        self, question: str, memory: DebateMemory, turns: tuple[DebateTurn, ...],
    ) -> tuple[ResearchRequest, ...]:
        registered = {a.id: a for a in memory.arguments}
        topic = _words(question)
        requests = []
        for turn in turns:
            if turn.payload is None:
                continue
            needs = turn.payload.research_requests
            if not needs:
                needs = tuple(ResearchNeed(
                    claim=text[:500], query=text[:180].strip(),
                    purpose="Undersök underlag som debatten efterfrågar.", priority=2, preferred_source="primary",
                    supports="Primärdata som stöder påståendet.", contradicts="Primärdata som motsäger påståendet.",
                ) for text in turn.payload.evidence_needs[:1] if topic and len(text.strip()) >= 3)
            for need in needs:
                if (_private(question, self.intent) or _private(need.query, self.intent) or _private(need.claim, self.intent)
                        or not need.query.isprintable()):
                    self.limit("En forskningsbegäran stoppades av sekretessfiltret.")
                    continue
                if not (topic.intersection(_words(need.query)) and topic.intersection(_words(need.claim))):
                    self.limit("En forskningsbegäran saknade tydlig koppling till användarfrågan.")
                    continue
                ref = need.claim_id
                if ref:
                    old_gap = next((text for text, gap in self._gaps.items() if gap == ref), None)
                    arg = registered.get(ref)
                    known = arg.description if arg and ref in turn.payload.argument_refs else old_gap
                    if known is None or _search_key(known) != _search_key(need.claim):
                        self.limit("En forskningsbegäran hade ett okänt eller felkopplat påstående-ID.")
                        continue
                else:
                    ref = next((arg.id for arg in registered.values() if
                                arg.agent_id == turn.record.agent_id and arg.description == need.claim), None)
                    if not ref:
                        ref = self._gaps.setdefault(need.claim, f"G{len(self._gaps) + 1}")
                request = ResearchRequest(f"R{len(self.requests) + 1}", turn.record.agent_id, turn.record.round_id, ref, need)
                self.requests.append(request)
                requests.append(request)
                self._emit("request", request)
        return tuple(sorted(requests, key=lambda request: -request.need.priority))

    def _plan_subquestions(self, question: str) -> None:
        clauses = detect_subquestions(question)
        if len(clauses) < 2:
            return
        requests = []
        for clause in clauses:
            query = subquestion_query(question, clause)
            if not 3 <= len(query) <= 180 or not 1 <= len(clause) <= 500 or _private(query, self.intent):
                continue
            ref = self._gaps.setdefault(clause, f"G{len(self._gaps) + 1}")
            need = ResearchNeed(claim=clause, query=query, purpose="Bedöm en uttrycklig delfråga lokalt.",
                                priority=3, preferred_source="primary", supports="Text som besvarar delfrågan.",
                                contradicts="Text som motsäger ett möjligt svar.")
            requests.append(ResearchRequest(f"subquestion-{len(requests) + 1}", "research", 0, ref, need))
        self._subquestions = tuple(requests)

    def _assess_subquestions(self, cancel: Event, deadline: float) -> None:
        for request in self._subquestions:
            if self._supported(request.claim_id):
                continue
            plan = plan_query(self.intent, request.need.query, request.need.claim, request.need.preferred_source)
            for url, source in tuple(self.sources.items()):
                if cancel.is_set() or perf_counter() >= deadline:
                    return
                if source.status == "fetched":
                    self._assess(url, request, plan, central=True)

    def run_round(
        self, question: str, memory: DebateMemory, turns: tuple[DebateTurn, ...], available: Decimal,
        cancel: Event, deadline: float, *, final_opportunity: bool = False,
    ) -> bool:
        """Return whether new material can be shared in the next round."""
        if self.intent is None:
            self.intent = analyze_intent(question)
            self._plan_subquestions(question)
        requests = self._requests(question, memory, turns)
        if not requests and not self._correct_next and not self._subquestions:
            return False
        started = perf_counter()
        deadline = min(deadline, started + self.limits.max_research_seconds - self.research_seconds)
        if deadline <= started:
            self.limit("Den gemensamma tidsgränsen för forskning nåddes.")
            return False
        before = self.result().committed_usd
        self._emit("available", available + before)
        count = len(self.evidence)
        self._assess_subquestions(cancel, deadline)
        if self.rounds >= self.limits.max_rounds or (not requests and not self._correct_next):
            if requests or self._correct_next:
                self.limit("Gränsen för forskningsomgångar nåddes.")
            self.research_seconds += perf_counter() - started
            return len(self.evidence) > count
        attempts_before = self.searches + self.documents
        final_opportunity = final_opportunity or self.rounds + 1 >= self.limits.max_rounds
        round_id = max((turn.record.round_id for turn in turns), default=0)
        corrections = tuple(self._correct_next.values())
        self._correct_next.clear()
        work = (*((item, True) for item in corrections), *((item, False) for item in requests))
        for request, corrective in work:
            if cancel.is_set() or perf_counter() >= deadline or self.overrun:
                break
            focus = "contradicting" if _CONTRAST.search(f"{request.need.query} {request.need.purpose}") else "balanced"
            plan = plan_query(self.intent, request.need.query, request.need.claim,
                              request.need.preferred_source, corrective=corrective, focus=focus)
            if not plan.query or _private(plan.query, self.intent):
                self._decide_query(request, plan, round_id, "blocked", "Sökfrågan saknade säkert utrymme för avgränsningen.")
                continue
            # Reuse fetched material even when an agent expresses the next need with a different query.
            for url, source in tuple(self.sources.items()):
                if perf_counter() >= deadline or cancel.is_set():
                    break
                if source.status == "fetched":
                    self._assess(url, request, plan)
            if self._supported(request.claim_id) and focus != "contradicting":
                self._decide_query(request, plan, round_id, "local_evidence", "Det redan hämtade materialet täcker påståendet.")
                continue
            urls = self._cached(plan)
            initiated = False
            if urls is None:
                outcome = self._search(request, plan, round_id, available, before, cancel, deadline, final_opportunity)
                if outcome is None:
                    continue
                urls = outcome
                initiated = True
            else:
                self._decide_query(request, plan, round_id, "reused", "Samordnad med en tidigare fråga inom samma avgränsning.")
            if corrective:
                self._complement_quote = None
            hold = self._complement_quote if not final_opportunity else None
            for url in sorted(urls, key=lambda url: self.sources[url].source_type != request.need.preferred_source):
                if cancel.is_set() or perf_counter() >= deadline or self.overrun:
                    break
                self._read(url, request, plan, before, available, cancel, deadline, hold)
                if not self._supported(request.claim_id):
                    self._follow_links(url, request, plan, before, available, cancel, deadline, hold)
            self._assess_subquestions(cancel, deadline)
            usable = self._supported(request.claim_id)
            if initiated and not usable and not corrective and not final_opportunity and self.searches < self.limits.max_searches:
                self._correct_next[request.claim_id] = request
                self._decide_query(request, plan, round_id, "correction_pending", "Inget direkt användbart underlag; pröva en avgränsad komplettering.")
        if self.searches + self.documents > attempts_before:
            self.rounds += 1
        if not self.evidence:
            self.limit("Ingen hämtad text gav ett relevant evidensutdrag.")
        self.research_seconds += perf_counter() - started
        return len(self.evidence) > count

    def _cached(self, plan: QueryPlan) -> tuple[str, ...] | None:
        for previous, urls in self._query_cache:
            if previous.scope_signature == plan.scope_signature and previous.query.casefold() == plan.query.casefold():
                return urls
            if (
                previous.scope_signature == plan.scope_signature and previous.focus == plan.focus
                and previous.corrective == plan.corrective
                and set(_TEMPORAL_ID.findall(previous.query)) == set(_TEMPORAL_ID.findall(plan.query))
                and _similar(_search_key(previous.query), _search_key(plan.query))
            ):
                return urls
        return None

    def _decide_query(self, request, plan, round_id, action, reason="") -> None:
        decision = QueryDecision(
            request.id, request.claim_id, plan.original_query, plan.query, plan.focus, plan.corrective,
            action, (*plan.reasons, reason) if reason else plan.reasons, round_id,
        )
        self.queries.append(decision)
        self._emit("query", decision)

    def _search(self, request, plan, round_id, available, before, cancel, deadline, final_opportunity):
        if any(previous.query.casefold() == plan.query.casefold() for previous, _ in self._query_cache):
            self._decide_query(request, plan, round_id, "blocked", "Avgränsningen kräver en egen sökfras.")
            return None
        if self._search_blocked:
            self._decide_query(request, plan, round_id, "blocked", "Sökleverantören är stoppad efter autentiserings- eller frekvensfel.")
            return None
        if self.searches >= self.limits.max_searches:
            self.limit("Gränsen för sökanrop nåddes.")
            self._decide_query(request, plan, round_id, "blocked", "Söktaket är uppnått.")
            return None
        protect = not final_opportunity and not plan.corrective and self.limits.max_searches > 1
        if protect and self.searches == self.limits.max_searches - 1:
            self._decide_query(request, plan, round_id, "deferred", "Sista sökutrymmet hålls för kompletterande forskning.")
            self._correct_next.setdefault(request.claim_id, request)
            return None
        limit = self.limits.hits_per_search
        try:
            quote = self.provider.quote_search(plan.query, limit)
        except (ResearchProviderError, ValueError):
            self.limit("Sökleverantören kunde inte godkänna sökfrågan eller priset.")
            self._decide_query(request, plan, round_id, "blocked", "Sökfrågan eller priset avvisades.")
            return None
        if not self._fits(quote, available, before):
            self.limit("Forskningsbudgeten räckte inte för sökanropet.")
            self._decide_query(request, plan, round_id, "blocked", "Otillräcklig budget.")
            return None
        if protect and self._complement_quote is not None and not self._fits(quote + self._complement_quote, available, before):
            self._decide_query(request, plan, round_id, "deferred", "Sökbudgeten hålls för en komplettering.")
            self._correct_next.setdefault(request.claim_id, request)
            return None
        if protect and self._complement_quote is None and self._fits(quote * 2, available, before):
            self._complement_quote = quote
        self.searches += 1
        self._decide_query(request, plan, round_id, "searched")
        response = self._call("search", quote, cancel, deadline, lambda timeout: self.provider.search(plan.query, limit, timeout))
        if response is None:
            # A failed external call isn't an invitation to pay for a retry.
            self._query_cache.append((plan, ()))
            return None
        urls = tuple(dict.fromkeys(hit.url for hit in response.hits[:limit]))
        for hit in response.hits[:limit]:
            if hit.url not in self.sources:
                source = ResearchSource(
                    f"S{len(self.sources) + 1}", hit.title, hit.url, hit.author, hit.published_at, None,
                    _source_type(hit.url, hit.source_type), plan.query, "discovered",
                    limitations=("Sökmetadata är uppgifter från leverantören.",), original_url=hit.url,
                )
                self.sources[hit.url] = source
                self._emit("source", source)
        self._query_cache.append((plan, urls))
        if not urls:
            self.limit("En sökning gav inga användbara källträffar.")
        return urls

    def _read(self, url, request, plan, before, available, cancel, deadline, hold):
        source = self.sources[url]
        if source.status == "discovered":
            if self.documents >= self.limits.max_documents:
                self.limit("Gränsen för dokumenthämtningar nåddes.")
                return
            allowance = min(self.limits.max_document_bytes, self.limits.max_total_document_bytes - self.document_bytes_accounted)
            if allowance <= 0:
                self.limit("Den gemensamma datagränsen för dokument nåddes.")
                return
            try:
                quote = self.reader.quote_fetch(url)
            except (ResearchProviderError, ValueError):
                self.limit("Dokumentläsaren kunde inte godkänna adressen eller priset.")
                return
            if not self._fits(quote, available, before):
                self.limit("Forskningsbudgeten räckte inte för dokumenthämtningen.")
                return
            if hold is not None and not self._fits(quote + hold, available, before):
                self.limit("En avgiftsbelagd dokumenthämtning fick vänta för att bevara en kompletterande sökning.")
                return
            self.documents += 1
            if source.link_depth:
                self.linked_documents += 1
            bounded = getattr(self.reader, "fetch_bounded", None)
            failed_bytes: int | None = None

            def record_failed_bytes(error: Exception) -> None:
                nonlocal failed_bytes
                failed_bytes = getattr(error, "downloaded_bytes", None)

            doc = self._call(
                "fetch", quote, cancel, deadline,
                lambda timeout: bounded(url, timeout, allowance) if bounded else self.reader.fetch(url, timeout),
                on_failure=record_failed_bytes,
            )
            size = getattr(doc, "downloaded_bytes", None) if doc else failed_bytes
            if size is None:
                size = allowance if bounded else (len(doc.text.encode("utf-8", errors="replace")) if doc else 0)
            if type(size) is not int or size < 0:
                size = allowance
            self.document_bytes_accounted += min(allowance, size)
            if size > allowance:
                self.limit("Dokumentet överskred det återstående datautrymmet.")
                doc = None
            if doc is None or not doc.text.strip():
                source = replace(source, status="unavailable", limitations=(*source.limitations, "Originaltext kunde inte hämtas."))
                self.limit("Minst ett dokument gick inte att läsa. Sökutdrag användes inte som evidens.")
            else:
                processed = getattr(doc, "document", None)
                source = replace(
                    source, url=doc.url, fetched_at=datetime.now(UTC), title=doc.title or source.title,
                    text=processed.text if processed is not None else doc.text, document=processed,
                    source_type=_source_type(doc.url, source.source_type), status="fetched",
                    limitations=(*source.limitations, *doc.limitations),
                )
            self.sources[url] = source
            self._emit("source", source)
        self._assess(url, request, plan)

    def _follow_links(self, url, request, plan, before, available, cancel, deadline, hold):
        source = self.sources[url]
        if source.document is None or source.link_depth >= self.limits.max_link_depth:
            return
        host = urlsplit(source.url).hostname or ""
        if (source.source_type not in {"official_docs", "primary", "government", "scientific"}
                and not host.startswith(("docs.", "documentation."))):
            return
        for link in discover_links(source.document, self.intent, plan.query):
            if (self.linked_documents >= self.limits.max_link_documents or self._supported(request.claim_id)
                    or self.overrun or perf_counter() >= deadline or cancel.is_set()):
                return
            if any(link.fetch_url in {item.url, item.original_url} for item in self.sources.values()):
                continue
            self.sources[link.fetch_url] = ResearchSource(
                f"S{len(self.sources) + 1}", None, link.fetch_url, None, None, None, "unknown", plan.query, "discovered",
                original_url=link.fetch_url, discovered_from=source.id, discovery_anchor=link.url,
                link_depth=source.link_depth + 1,
            )
            self._emit("source", self.sources[link.fetch_url])
            self._read(link.fetch_url, request, plan, before, available, cancel, deadline, hold)
            if self.sources[link.fetch_url].status == "discovered":
                return
            self._follow_links(link.fetch_url, request, plan, before, available, cancel, deadline, hold)

    def _assess(self, url, request, plan, *, central=False):
        source = self.sources[url]
        key = (source.id, request.claim_id)
        if key in self.source_assessments or source.status != "fetched":
            return
        source = replace(source, claim_ids=tuple(dict.fromkeys((*source.claim_ids, request.claim_id))))
        self.sources[url] = source
        assessment = assess_source(source, request.need.claim, plan.query, self.intent)
        record = SourceAssessmentRecord(source.id, request.claim_id, assessment.status, assessment.reasons)
        self.source_assessments[key] = record
        self._emit("source_assessment", record)
        ranked = retrieve(
            source, request.need.claim if central else self.intent.question, request.need.claim,
            plan.query, self.intent, assessment,
            passages=source.document.passages if source.document else None, limit=1 if central else 3,
        )
        selected = {(candidate.passage.start, candidate.passage.end) for candidate in ranked.selected}
        audits = (PassageAudit(
            source.id, request.claim_id, candidate.passage.start, candidate.passage.end, candidate.status,
            candidate.score, (candidate.passage.start, candidate.passage.end) in selected, candidate.reasons,
        ) for candidate in ranked.decisions)
        remaining_audit = _MAX_PASSAGE_AUDIT - len(self.passage_audit)
        if len(ranked.decisions) > remaining_audit:
            self.limit("Detaljloggen för passageurval nådde säkerhetsgränsen.")
        if remaining_audit > 0:
            self.passage_audit.extend(islice(audits, remaining_audit))
        # A previously identified prompt-injection excerpt may be shown as
        # unverified data for review, never as a candidate for citation.
        background = tuple(candidate for candidate in ranked.decisions
                           if candidate.status == ClaimSupport.UNVERIFIED
                           and candidate.passage.text == assessment.excerpt)[:1]
        if not ranked.selected and not background:
            if not central:
                self.limit("En hämtad källa gav inget användbart utdrag inom frågans avgränsning.")
            return
        for candidate in ranked.selected or background:
            passage = candidate.passage
            original = source.text or ""
            position = passage.start if original[passage.start:passage.end] == passage.text else original.find(passage.text)
            if position < 0:
                continue  # Keep archive and custom-reader excerpts traceable to their stored text.
            scope_confirmed = candidate.scope_confirmed
            if any(item.claim_id == request.claim_id and equivalent_evidence(item.excerpt, passage.text)
                   and (item.scope_confirmed or not scope_confirmed) for item in self.evidence.values()):
                self._emit("evidence_duplicate", record)
                continue
            item = Evidence(
                f"E{len(self.evidence) + 1}", source.id, request.claim_id, request.need.claim,
                passage.text, round(candidate.score * 100), limitations=(*source.limitations, *candidate.reasons),
                source_relevance=assessment.status, claim_support=candidate.status,
                passage_start=position, passage_end=position + len(passage.text), headings=passage.headings,
                anchor=passage.anchor, scope_confirmed=scope_confirmed,
            )
            self.evidence[item.id] = item
            self._emit("evidence", item)

    def _fits(self, quote, available, baseline) -> bool:
        if not isinstance(quote, Decimal) or not quote.is_finite() or quote < 0:
            return False
        committed = self.result().committed_usd
        return committed + quote <= self.limits.usd and committed - baseline + quote <= available

    def _call(
        self, operation: str, quote: Decimal, cancel: Event, deadline: float,
        work: Callable[[float], _Answer],
        *, on_failure: Callable[[Exception], None] | None = None,
    ) -> _Answer | None:
        remaining = min(self.limits.timeout, max(0, deadline - perf_counter()))
        if remaining <= 0 or cancel.is_set():
            return None
        end = perf_counter() + remaining
        future = background_request(lambda: work(remaining))
        value = None
        status = "unknown"
        actual = None
        category = "complete"
        http_status = None
        try:
            while not future.done() and not cancel.is_set() and perf_counter() < end:
                wait([future], timeout=max(0, min(0.05, end - perf_counter())))
            if future.done():
                value = future.result()
                actual = value.cost_usd
                status = "complete"
            else:
                status = "cancelled" if cancel.is_set() else "timeout"
                category = status.upper()
        except (ResearchProviderError, ValueError, OSError) as exc:
            if on_failure is not None:
                on_failure(exc)
            actual = getattr(exc, "cost_usd", None)
            status = type(exc).__name__
            http_status = getattr(exc, "http_status", None)
            category = getattr(exc, "reason", None) or (
                "TIMEOUT" if isinstance(exc, ResearchTimeout) else
                "DOCUMENT_UNAVAILABLE" if operation == "fetch" else "PROVIDER_ERROR"
            )
            if operation == "search" and category in {"AUTHENTICATION", "RATE_LIMIT"}:
                self._search_blocked = True
        finally:
            future.cancel()
        if actual is not None and (not isinstance(actual, Decimal) or not actual.is_finite() or actual < 0):
            actual = None
        if actual is not None and actual > quote:
            self.overrun = True
            self.limit("En forskningskostnad överskred sin reservation.")
        if value is None:
            label = f"{category}, HTTP {http_status}" if http_status is not None else category
            self.limit(f"Forskningsmomentet {operation} avslutades med {label} ({status}).")
        charge = ResearchCharge(operation, quote, actual, status, category, http_status)
        self.charges.append(charge)
        self._emit("cost", self.result())
        return value

    def record_reviews(self, turn: DebateTurn, visible: dict[str, str]) -> None:
        if turn.payload:
            for review in turn.payload.evidence_reviews:
                if visible.get(review.evidence_id) == review.claim_id:
                    item = AttributedReview(turn.record.agent_id, turn.record.round_id, review)
                    self.reviews.append(item)
                    self._emit("review", item)

    def snapshot(self, limit: int | None = None) -> ResearchSnapshot:
        limit = self.limits.snapshot_bytes if limit is None else min(limit, self.limits.snapshot_bytes)
        sources = {source.id: source for source in self.sources.values()}
        items = []
        visible = {}
        shared_excerpts: dict[str, str] = {}
        data = {"untrusted": True, "evidence": items, "limitations": list(self.limitations)[-6:]}
        if self.intent and self.intent.anchors:
            data["explicit_constraints"] = self.intent.anchors
        needs = self.evidence_gaps()
        central = {item.claim_id for item in needs if item.central_subquestion}
        if needs:
            data["claim_gaps"] = {item.claim_id: item.status for item in needs[:16]}
        if central:
            data["central_subquestions"] = {item.claim_id: item.claim for item in needs if item.central_subquestion}
        # Prefer diversity by serving one item per claim before a second pass.
        used = {}
        ranking = []
        def rank_quality(item):
            return (not item.scope_confirmed,
                    item.claim_support not in {ClaimSupport.SUPPORTS, ClaimSupport.CONTRADICTS})

        def order(item):
            return (*rank_quality(item), -item.relevance, int(item.id[1:]))

        for item in sorted(self.evidence.values(), key=order):
            ranking.append(((not item.scope_confirmed, used.get(item.claim_id, 0),
                             item.claim_id not in central, *rank_quality(item)), item))
            used[item.claim_id] = used.get(item.claim_id, 0) + 1
        for _, item in sorted(ranking, key=lambda pair: pair[0]):
            source = sources[item.source_id]
            row = {
                "evidence_id": item.id, "claim_id": item.claim_id, "claim": item.claim,
                "source_id": source.id, "title": source.title, "source_type": source.source_type,
                "excerpt": item.excerpt, "retrieval_score": item.relevance, "source_relevance": item.source_relevance,
                "claim_support": item.claim_support, "scope_confirmed": item.scope_confirmed,
                "headings": item.headings, "anchor": item.anchor,
                "assessments": [
                    {"agent": review.agent_id, "relation": review.review.relation.value,
                     "reasoning": review.review.reasoning[:180], "limitations": review.review.limitations[:120],
                     "credibility": (review.review.credibility or "")[:120]}
                    for review in self.reviews if review.review.evidence_id == item.id
                ][-3:],
            }
            if previous := shared_excerpts.get(item.excerpt):
                row.pop("excerpt")
                row["shared_excerpt_from"] = previous
            items.append(row)
            if len(_json(data).encode("utf-8")) <= limit:
                visible[item.id] = item.claim_id
                shared_excerpts.setdefault(item.excerpt, item.id)
            else:
                items.pop()
        return ResearchSnapshot(data, visible, tuple(item.id for item in self.evidence.values() if item.id not in visible))

    def _checked_citations(self, synthesis: Synthesis, visible: dict[str, str]):
        evidence = {item.id: item for item in self.evidence.values() if visible.get(item.id) == item.claim_id}
        sources = {item.id: item for item in self.sources.values() if item.status == "fetched"}
        errors = []
        resolutions = []
        accepted: dict[tuple[str, str], list[tuple[Evidence, str, str | None]]] = {}
        for index, cite in enumerate(synthesis.source_citations):
            item = evidence.get(cite.evidence_id)
            source = sources.get(cite.source_id)
            status = CitationMatch.REJECTED
            quote = ""
            if (item and source and item.claim_id == cite.claim_id and item.source_id == cite.source_id
                    and item.excerpt in (source.text or "") and item.scope_confirmed
                    and item.claim_support in {ClaimSupport.SUPPORTS, ClaimSupport.CONTRADICTS, ClaimSupport.PARTIALLY_SUPPORTS}):
                quote = item.excerpt if cite.quote is None else cite.quote
                status = match_citation(item.excerpt, quote)
                if cite.assertion is not None and not _literal_assertion(cite.assertion, normalize_visible(quote)):
                    status = CitationMatch.REJECTED
            if status == CitationMatch.REJECTED:
                errors.append(f"source_citations.{index}: ogiltig källa, koppling eller ordagrant utdrag")
                resolutions.append(CitationResolution(cite.source_id, cite.evidence_id, cite.claim_id, status,
                                                      cite.quote is None))
            else:
                accepted.setdefault((source.id, item.claim_id), []).append((item, normalize_visible(quote), cite.assertion))
                resolutions.append(CitationResolution(
                    cite.source_id, cite.evidence_id, cite.claim_id, status, cite.quote is None,
                    item.excerpt, normalize_visible(item.excerpt), item.claim_support,
                ))
        return accepted, errors, tuple(resolutions)

    def validate_synthesis(self, synthesis: Synthesis, visible: dict[str, str]) -> tuple[str, ...]:
        accepted, errors, _ = self._checked_citations(synthesis, visible)
        text = " ".join((synthesis.direct_answer, *synthesis.strongest_arguments, *synthesis.shared_conclusions,
                         *synthesis.disagreements, *synthesis.alternatives, *synthesis.uncertainties,
                         *synthesis.verification_needed, *synthesis.conflicting_evidence))
        # A source is only valid for the specific claim it was collected for.
        for ref, claim in dict.fromkeys(_inline_source_links(text)):
            if (ref, claim) not in accepted:
                errors.append(f"{ref}:{claim}: källhänvisning saknar validerad evidenspost för detta påstående")
        return tuple(errors)

    def assess_synthesis_support(self, synthesis: Synthesis, visible: dict[str, str]) -> CitationAudit:
        """Conservative claim-level coverage; local checks cannot establish entailment."""
        accepted, _, resolutions = self._checked_citations(synthesis, visible)
        accepted_main: set[str] = set()
        accepted_conflict: set[str] = set()
        main_text = (synthesis.direct_answer, *synthesis.strongest_arguments, *synthesis.shared_conclusions)
        for paragraph in main_text:
            for sentence in _CITATION_SENTENCE.split(paragraph):
                prose = re.sub(r"\[[^\[\]]+\]", "", sentence)
                for key in _inline_source_links(sentence):
                    for item, quote, _ in accepted.get(key, ()):
                        if self._supports_sentence(item, quote, prose):
                            accepted_main.add(item.claim_id)
        for line in (*synthesis.disagreements, *synthesis.conflicting_evidence):
            for key in _inline_source_links(line):
                if any(item.claim_support == ClaimSupport.CONTRADICTS or any(
                    review.review.evidence_id == item.id and review.review.relation == Relation.CONTRADICTS
                    for review in self.reviews
                ) for item, _, _ in accepted.get(key, ())):
                    accepted_conflict.add(key[1])

        central = tuple(dict.fromkeys(request.claim_id for request in (*self._subquestions, *self.requests)))
        missing = tuple(claim for claim in central if claim not in accepted_main)
        unaddressed = tuple(dict.fromkeys(
            item.claim_id for item in self.evidence.values()
            if item.scope_confirmed and item.claim_id not in accepted_conflict and (
                item.claim_support == ClaimSupport.CONTRADICTS or any(
                    review.review.evidence_id == item.id and review.review.relation == Relation.CONTRADICTS
                    for review in self.reviews
                )
            )
        ))
        limitations = []
        if not any(item.scope_confirmed and item.claim_support == ClaimSupport.SUPPORTS for item in self.evidence.values()):
            limitations.append("Inget tillräckligt relevant externt källmaterial för de uttryckliga kraven.")
        if missing:
            limitations.append("Centrala evidensbehov saknar tydligt kopplade, relevanta källhänvisningar.")
        if unaddressed:
            limitations.append("Registrerad motsägande evidens saknar en hänvisning i konfliktavsnittet.")
        if not central and not accepted_main and not limitations:
            limitations.append("Centrala faktapåståenden har inget spårbart externt stöd.")
        return CitationAudit(central, tuple(sorted(accepted_main | accepted_conflict)), missing, unaddressed,
                             tuple(limitations), resolutions)

    def _supports_sentence(self, item: Evidence, quote: str, prose: str) -> bool:
        if item.claim_support != ClaimSupport.SUPPORTS:
            return False
        words = _words(item.claim)
        minimum = min(2, len(words))
        if len(_words(prose) & words) < minimum or len(_words(quote) & words) < minimum:
            return False
        if not bool(_NEGATION.search(item.claim)) == bool(_NEGATION.search(quote)) == bool(_NEGATION.search(prose)):
            return False
        numbers = set(_TEMPORAL_ID.findall(prose))
        if not numbers <= set(_TEMPORAL_ID.findall(quote)):
            return False
        relations = {entry.review.relation for entry in self.reviews if entry.review.evidence_id == item.id}
        return Relation.CONTRADICTS not in relations or bool(relations & {Relation.SUPPORTS, Relation.PARTIALLY_SUPPORTS})


def _inline_source_links(text: str):
    return (pair for bracket in re.findall(r"\[([^\[\]]+)\]", text) for pair in _SOURCE_LINK.findall(bracket))


def _literal_assertion(assertion: str, quote: str) -> bool:
    """A narrow assertion must be anchored in the quoted words, not inferred from a topic match."""
    statement = [word for word in _WORD.findall(normalize("NFC", assertion).casefold()) if word not in _GENERIC]
    if len(statement) < 2:
        return False
    available = iter(_WORD.findall(normalize("NFC", quote).casefold()))
    return (all(any(token == expected for token in available) for expected in statement)
            and set(_TEMPORAL_ID.findall(assertion)) <= set(_TEMPORAL_ID.findall(quote))
            and bool(_NEGATION.search(assertion)) == bool(_NEGATION.search(quote)))
