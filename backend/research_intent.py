"""Extract explicit research scope and construct auditable, bounded queries."""

import re
from dataclasses import dataclass
from datetime import date, timedelta
from unicodedata import normalize


_MAX_QUERY_BYTES = 180
_OPTION_TEXT = r"(?:-[A-Za-z]\s+)?[A-Za-z_][\w.-]*=[\w]+(?:[./:-][\w]+)*|--[A-Za-z][\w-]*"
_OPTION = re.compile(rf"(?<![\w-])(?:{_OPTION_TEXT})(?![\w-])")
_TOKEN = re.compile(rf"(?:{_OPTION_TEXT})|[\w]+(?:[./:-][\w]+)*", re.UNICODE)
_VERSION = re.compile(
    r"(?<![\w.])(?:v\s*)?(?P<number>[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}(?:[-+]?(?:alpha|beta|rc)[.0-9]*|t)?)"
    r"(?![\w]|\.\d)",
    re.IGNORECASE,
)
_INTEGER_VERSION = re.compile(r"\b(?:(?:version|release|utgåva|versionen)\s+|v\s*)(?P<number>\d{1,3})(?![.\w])", re.I)
_NAMED_MAJOR = re.compile(r"\b(?P<product>[A-ZÅÄÖ][\w+-]{2,})\s+(?P<number>[1-9]\d{0,2})(?![\w]|\.\d)")
_PRODUCT_WORD = re.compile(r"[^\W\d_][\w]*(?:[-&][\w]+)*")
_YEAR = r"(?:19|20)\d{2}"
_YEAR_ONLY = re.compile(rf"(?<![\d.]){_YEAR}(?![\d.])")
_PERIOD = re.compile(rf"(?<![\d.]){_YEAR}\s*(?:[–—-]|till|och|to|through|and)\s*{_YEAR}(?![\d.])", re.I)
_PERIOD_DATE = re.compile(rf"(?<!\d){_YEAR}-\d{{2}}-\d{{2}}\s*(?:[–—]| till | to | through )\s*{_YEAR}-\d{{2}}-\d{{2}}(?!\d)", re.I)
_QUOTED = re.compile(r'["“”«](?P<text>[^"“”»\n]{2,100})["“”»]')
_STANDARD = re.compile(
    r"(?<![\w])(?:ISO(?:/IEC)?|IEC|IEEE|IETF(?: RFC)?|RFC|EN|SS(?:-EN)?|NIST(?:\s+SP)?|"
    r"ASTM|DIN|WCAG|W3C|ETSI(?:\s+(?:EN|TS))?)\s+"
    r"(?:[A-Z]{1,3}\s*)?[0-9]+(?:[\s./:-][0-9]+)*(?:\s+(?:rev\.?|edition|utgåva)\s*\d+)?(?!\w)",
    re.I,
)
_MONTHS = (
    "januari january jan", "februari february feb", "mars march mar", "april apr", "maj may", "juni june jun",
    "juli july jul", "augusti august aug", "september sep sept", "oktober october oct okt",
    "november nov", "december dec",
)
_MONTH_NUM = {term: index for index, words in enumerate(_MONTHS, 1) for term in words.split()}
_MONTH_PATTERN = "|".join(sorted(_MONTH_NUM, key=len, reverse=True))
_DATE = re.compile(
    rf"(?<!\d)(?:{_YEAR}-\d{{2}}-\d{{2}}|\d{{1,2}}\s+(?:{_MONTH_PATTERN})\s+{_YEAR}|"
    rf"(?:{_MONTH_PATTERN})\s+\d{{1,2}},?\s+{_YEAR})(?!\d)",
    re.I,
)
_JURISDICTION = re.compile(
    r"\b(?:EU(?:-rätten|-lagstiftningen|\s+law|\s+regulations?)|GDPR|"
    r"(?:svensk|svenska|norsk|dansk|finsk|tysk|fransk|brittisk|kalifornisk)\s+(?:rätt(?:en)?|lag(?:stiftning(?:en)?)?)|"
    r"(?:Swedish|Norwegian|Danish|Finnish|German|French|British|English|California|Canadian|Australian|"
    r"U\.?S\.?|United States|United Kingdom)\s+(?:federal\s+)?(?:law|jurisdiction|regulations?))\b",
    re.I,
)
_PLACES = re.compile(
    r"\b(?:Sverige|Sweden|Norge|Norway|Danmark|Denmark|Finland|France|Frankrike|Germany|Tyskland|"
    r"Canada|Kanada|Japan|Brazil|Brasilien|India|Indien|China|Kina|Australia|Australien|"
    r"United States|United Kingdom|Storbritannien|USA|California|Kalifornien|European Union|Europeiska unionen|"
    r"EU|Stockholm|Göteborg|Gothenburg|Malmö|Québec|Quebec|Berlin|Paris|London|São Paulo|New York)\b",
    re.I,
)
_PLACE_AFTER = re.compile(
    r"(?:\b(?:i|in|within|across|inom|över)\s+)(?P<name>[A-ZÅÄÖÀ-Þ][\w’-]+"
    r"(?:\s+[A-ZÅÄÖÀ-Þ][\w’-]+){0,3})"
)
_ORGANIZATION = re.compile(
    r"\b(?:WHO|OECD|UNESCO|UNICEF|SCB|CDC|Världshälsoorganisationen|Socialstyrelsen|Statistiska centralbyrån|"
    r"Europeiska kommissionen|European Commission|World Health Organization|United Nations|Förenta nationerna|"
    r"(?:[A-ZÅÄÖ][\w’-]+\s+){1,4}(?:Agency|Institute|University|Commission|Authority|Ministry|"
    r"Organisation|Organization|Foundation|institutet|universitet|myndigheten))\b"
)
_HYPHENATED_TOPIC = re.compile(r"(?<![\w-])[^\W\d_]+(?:-[^\W\d_]+){1,3}(?![\w-])")
_POLARITY = re.compile(r"\b(without|with|not|utan|med|inte)\b", re.I)
_BASIC = set(
    "vilken vilka vilket hur vad varför när var vem är kan gäller gällde beror "
    "förvalt aktiv under efter före sedan särskilt från till innebär kontrollera kontrolleras exakt dokumentation "
    "exakta dokumentationen formulering versionens specifik normativt bör kontext villkor och att för en ett "
    "det den på i om till av eller källor belägg visa sök hitta ämne "
    "what which how why when where who is are can does did do has have this that the at for of in a an "
    "to as by and or prior after before since between during only specifically supports should confirm find about evidence"
    .split()
)
_SOURCE_HINTS = {
    "primary": "primary source", "official_docs": "official documentation", "scientific": "original study",
    "government": "official government publication",
}
_FOCUS_HINTS = {"supporting": "supporting evidence", "contradicting": "limitations counterexample"}


@dataclass(frozen=True)
class ResearchConstraint:
    kind: str
    text: str
    start_date: str | None = None
    end_date: str | None = None
    qualifier: str | None = None

    @property
    def query_text(self) -> str:
        return f"{self.qualifier} {self.text}" if self.qualifier else self.text


@dataclass(frozen=True)
class ResearchIntent:
    question: str
    constraints: tuple[ResearchConstraint, ...]

    @property
    def anchors(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.query_text for item in self.constraints))

    @property
    def versions(self) -> tuple[str, ...]:
        return tuple(item.text for item in self.constraints if item.kind == "version")

    @property
    def products(self) -> tuple[str, ...]:
        return tuple(item.text for item in self.constraints if item.kind == "product")

    @property
    def scope_signature(self) -> tuple[str, ...]:
        return tuple(sorted({f"{item.kind}:{item.query_text.casefold()}" for item in self.constraints}))


@dataclass(frozen=True)
class QueryPlan:
    original_query: str
    query: str
    reasons: tuple[str, ...]
    scope_signature: tuple[str, ...]
    corrective: bool
    focus: str


def _calendar_date(text: str) -> date | None:
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text)
        digits = re.findall(r"\d+", text)
        month = re.search(_MONTH_PATTERN, text, re.I)
        if month and len(digits) == 2:
            return date(int(digits[1]), _MONTH_NUM[month[0].lower()], int(digits[0]))
    except ValueError:
        return None
    return None


def _time_constraint(question: str, position: int, text: str, first: date, last: date, kind: str) -> ResearchConstraint:
    prefix = question[max(0, position - 35):position]
    match = re.search(r"\b(före|efter|sedan|från|till och med|senast|before|after|since|from|through|until|by)\s*$",
                      prefix, re.I)
    if not match:
        return ResearchConstraint(kind, text, first.isoformat(), last.isoformat())
    qualifier = match[1]
    lowered = qualifier.casefold()
    if lowered in {"före", "before"}:
        return ResearchConstraint(kind, text, None, (first - timedelta(days=1)).isoformat(), qualifier)
    if lowered in {"efter", "after"}:
        return ResearchConstraint(kind, text, (last + timedelta(days=1)).isoformat(), None, qualifier)
    if lowered in {"sedan", "since", "from", "från"}:
        return ResearchConstraint(kind, text, first.isoformat(), None, qualifier)
    return ResearchConstraint(kind, text, None, last.isoformat(), qualifier)


def analyze_intent(question: str) -> ResearchIntent:
    """Extract recognizable user-stated constraints without using model output."""
    question = normalize("NFC", question)
    matches: list[tuple[int, int, ResearchConstraint]] = []

    def put(start: int, end: int, item: ResearchConstraint) -> None:
        if not any(start < high and end > low for low, high, _ in matches):
            matches.append((start, end, item))

    for kind, pattern in (("standard", _STANDARD), ("jurisdiction", _JURISDICTION),
                          ("organization", _ORGANIZATION)):
        for match in pattern.finditer(question):
            put(*match.span(), ResearchConstraint(kind, match[0]))

    for match in _PERIOD_DATE.finditer(question):
        bounds = [date.fromisoformat(value) for value in re.findall(r"\d{4}-\d{2}-\d{2}", match[0])
                  if _calendar_date(value) is not None]
        if len(bounds) == 2 and bounds[0] <= bounds[1]:
            put(*match.span(), ResearchConstraint("period", match[0], bounds[0].isoformat(), bounds[1].isoformat()))
    for match in _DATE.finditer(question):
        day = _calendar_date(match[0])
        if day:
            put(*match.span(), _time_constraint(question, match.start(), match[0], day, day, "date"))
    for match in _PERIOD.finditer(question):
        prefix = question[max(0, match.start() - 12):match.start()]
        if re.search(r"\b(?:och|and)\b", match[0], re.I) and not re.search(r"\b(?:mellan|between)\s*$", prefix, re.I):
            continue
        first, last = map(int, re.findall(_YEAR, match[0]))
        if first <= last:
            put(*match.span(), ResearchConstraint("period", match[0], f"{first}-01-01", f"{last}-12-31"))
    for match in _YEAR_ONLY.finditer(question):
        year = int(match[0])
        put(*match.span(), _time_constraint(question, match.start(), match[0], date(year, 1, 1), date(year, 12, 31),
                                            "period"))

    for match in (*_VERSION.finditer(question), *_INTEGER_VERSION.finditer(question)):
        prefix = question[:match.start()].rstrip()
        names = list(_PRODUCT_WORD.finditer(prefix))
        product = names[-1] if names and names[-1].end() == len(prefix) and names[-1][0].casefold() not in _BASIC else None
        # A plain decimal such as a scientific measurement needs a release marker or a named subject.
        digits = match["number"]
        labeled = match[0] != digits or re.search(r"\b(?:release|version|versionen|utgåva)\s*$", prefix, re.I)
        if not labeled and not (product and any(character.isupper() for character in product[0])):
            continue
        if any(match.start() < high and match.end() > low for low, high, _ in matches):
            continue
        if product and product[0].casefold() not in {"version", "versionen", "release", "utgåva"}:
            start = product.start()
            for name in reversed(names[:-1][-2:]):
                if not prefix[name.end():start].isspace() or not name[0][0].isupper() or name[0].casefold() in _BASIC:
                    break
                start = name.start()
            put(start, product.end(), ResearchConstraint("product", question[start:product.end()]))
        put(*match.span("number"), ResearchConstraint("version", digits))

    for match in _NAMED_MAJOR.finditer(question):
        name = match["product"]
        if any(character.isupper() for character in name[1:]) and name.casefold() not in _BASIC:
            put(*match.span("product"), ResearchConstraint("product", name))
            put(*match.span("number"), ResearchConstraint("version", match["number"]))

    for match in _PLACES.finditer(question):
        put(*match.span(), ResearchConstraint("geography", match[0]))
    for match in _PLACE_AFTER.finditer(question):
        place = match["name"]
        if place.casefold() not in _BASIC:
            put(*match.span("name"), ResearchConstraint("geography", place))
    for match in _QUOTED.finditer(question):
        put(*match.span("text"), ResearchConstraint("topic", match["text"]))
    for match in _OPTION.finditer(question):
        put(*match.span(), ResearchConstraint("topic", match[0]))
    for match in _HYPHENATED_TOPIC.finditer(question):
        if match[0].casefold() not in {"eu-rätten", "eu-lagstiftningen"}:
            put(*match.span(), ResearchConstraint("topic", match[0]))

    seen = set()
    constraints = []
    for _, _, item in sorted(matches, key=lambda match: match[0]):
        key = (item.kind, item.query_text.casefold())
        if key not in seen:
            seen.add(key)
            constraints.append(item)
    return ResearchIntent(question, tuple(constraints))


def _query_terms(text: str) -> tuple[str, ...]:
    return tuple(word for word in _TOKEN.findall(text) if word.casefold() not in _BASIC)


def _within_period(candidate: ResearchConstraint, target: ResearchConstraint) -> bool:
    return (
        (target.start_date is None or (candidate.start_date is not None and candidate.start_date >= target.start_date))
        and (target.end_date is None or (candidate.end_date is not None and candidate.end_date <= target.end_date))
    )


def plan_query(
    intent: ResearchIntent, original_query: str, claim: str, preferred_source: str, *,
    corrective: bool = False, focus: str = "balanced",
) -> QueryPlan:
    """Place explicit scope first and add whole terms only while the byte cap permits."""
    hint = _SOURCE_HINTS.get(preferred_source, "")
    if corrective:
        hint = "release notes official reference" if intent.versions else (hint or "official primary source")
    # Keep query-specific scope separately from user requirements. Where a proposal substitutes
    # an explicit user version or time limit, remove the substituted value before searching.
    proposal = analyze_intent(original_query)
    exact = {item.kind for item in intent.constraints if item.kind in {"version", "jurisdiction"}}
    explicit = {item.text.casefold() for item in intent.constraints}
    time_limits = tuple(item for item in intent.constraints if item.kind in {"date", "period"})
    option_names = {
        item.text.split("=", 1)[0].split()[-1].casefold() for item in intent.constraints
        if _OPTION.fullmatch(item.text) and "=" in item.text
    }
    conflicting = tuple(
        item for item in proposal.constraints
        if (item.kind in {"date", "period"} and time_limits
            and not any(_within_period(item, period) for period in time_limits))
        or (item.text.casefold() not in explicit and (
            item.kind in exact or (
                _OPTION.fullmatch(item.text) and "=" in item.text
                and item.text.split("=", 1)[0].split()[-1].casefold() in option_names
            )
        ))
    )
    suffixes = (hint, _FOCUS_HINTS.get(focus, ""))
    seed = original_query
    target = claim
    for item in conflicting:
        pattern = rf"(?<![\w.])v?{re.escape(item.text)}(?![\w]|\.\d)"
        seed = re.sub(pattern, " ", seed, flags=re.I)
        target = re.sub(pattern, " ", target, flags=re.I)
    scope = tuple(sorted(set(intent.scope_signature) | {
        f"proposal:{item.kind}:{item.query_text.casefold()}" for item in proposal.constraints
        if (item.kind in {"version", "product", "date", "period", "geography", "jurisdiction", "standard", "organization"}
            or _OPTION.fullmatch(item.text))
        and item.text.casefold() not in explicit and item not in conflicting
    } | {f"polarity:{term.casefold()}" for term in _POLARITY.findall(seed)}
      | {f"purpose:{focus}", f"source:{preferred_source}"}))
    reasons = ["Bevarade uttryckliga begränsningar från frågan."] if intent.anchors else []
    if conflicting:
        reasons.append("Tog bort föreslagna avvikelser från uttrycklig version, tidsperiod eller jurisdiktion.")
    if corrective:
        reasons.append("Omformulerade sökningen för att hitta versions- eller omfångsspecifikt primärunderlag.")
    if focus in _FOCUS_HINTS:
        reasons.append("Använde ett separat evidensfokus för att jämföra stöd och motargument.")

    parts = list(intent.anchors)
    if len(" ".join(parts).encode("utf-8")) > _MAX_QUERY_BYTES:
        return QueryPlan(original_query, "", (*reasons, "Alla uttryckliga begränsningar ryms inte i en sökfråga."),
                         scope, corrective, focus)
    used = {token.casefold() for anchor in parts for token in _TOKEN.findall(anchor)}
    tail = " ".join(word for phrase in suffixes for word in phrase.split() if word.casefold() not in used)
    tail_space = len(tail.encode("utf-8")) + bool(tail)
    if len(" ".join(parts).encode("utf-8")) + tail_space > _MAX_QUERY_BYTES:
        tail = ""
        tail_space = 0
    if tail:
        used.update(token.casefold() for token in _TOKEN.findall(tail))
        reasons.append("Prioriterade dokumentation eller originalkällor i sökfrasen.")

    # Preserve the specificity of a model query, supplementing only short or generic requests with claim terms.
    query_terms = _query_terms(seed)
    candidates = (*query_terms, *(_query_terms(target)[:6] if len(query_terms) < 8 else ()))
    clipped = False
    for token in candidates:
        key = token.casefold()
        if key in used:
            continue
        if len(" ".join((*parts, token)).encode("utf-8")) + tail_space <= _MAX_QUERY_BYTES:
            parts.append(token)
            used.add(key)
        else:
            clipped = True
    if clipped:
        reasons.append("Utelämnade övriga ord vid leverantörens längdgräns.")
    if tail:
        parts.append(tail)
    query = " ".join(parts)
    return QueryPlan(original_query, query if query.isprintable() and len(query) >= 3 else "",
                     tuple(reasons), scope, corrective, focus)
