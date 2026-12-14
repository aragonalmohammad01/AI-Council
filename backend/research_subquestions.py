"""Identify explicit question clauses for separate local retrieval passes."""

import re

from .research_intent import analyze_intent, plan_query


_QUESTION_START = (
    r"(?:(?:under|i|på|för|vid|in|for|with)\s+(?:vilka|vilken|vilket|what|which)\b|"
    r"\b(?:hur|vad|varför|när|var|vem|vilka|vilken|vilket|är|kan|måste|finns|förklara|beskriv|"
    r"how|what|why|when|where|who|which|whether|is|are|does|do|did|can|could|should|will|explain|describe)\b)"
)
_BOUNDARY = re.compile(
    rf"\?\s*(?:(?:och|and)\s+(?={_QUESTION_START}))?|"
    rf"(?:[,;]\s*|\s+)(?:och|and)\s+(?={_QUESTION_START})|[;\n]\s*(?={_QUESTION_START})",
    re.I,
)
_PROTECTED = re.compile(
    r'```[\s\S]*?(?:```|\Z)|`[^`\n]*`|"[^"\n]*"|“[^”\n]*”|«[^»\n]*»|\bhttps?://\S+|\([^()]*\)|\[[^\[\]]*\]',
    re.I,
)
_DEFAULT = re.compile(r"\b(?:förvalt|förval[des]?|standardläge\w*|standardinställning\w*|standardvärde\w*|default\w*)\b", re.I)
_MAX_SUBQUESTIONS = 4
_EDGE = " \t\r\n,;?"


def detect_subquestions(question: str) -> tuple[str, ...]:
    """Split only explicit neighboring question clauses and keep their original wording."""
    masked = _PROTECTED.sub(lambda match: "#" * len(match[0]), question)
    clauses = []
    start = 0
    for boundary in _BOUNDARY.finditer(masked):
        if len(clauses) >= _MAX_SUBQUESTIONS - 1:
            break
        left = question[start:boundary.start()].strip(_EDGE)
        if left:
            clauses.append(left)
        start = boundary.end()
    if tail := question[start:].strip(_EDGE):
        clauses.append(tail)
    return tuple(dict.fromkeys(clauses))


def subquestion_query(question: str, subquestion: str) -> str:
    """Compose a bounded local query with scope anchors and neutral terminology."""
    intent = analyze_intent(question)
    seed = subquestion
    if _DEFAULT.search(subquestion):
        seed += " default configuration standard mode"
    return plan_query(intent, seed, subquestion, "unknown").query
