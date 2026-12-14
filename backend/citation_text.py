"""Compare citation wording without changing substantive characters."""

import re
from enum import StrEnum
from html import unescape
from html.entities import html5


class CitationMatch(StrEnum):
    EXACT_ORIGINAL = "EXACT_ORIGINAL"
    NORMALIZED_EXACT = "NORMALIZED_EXACT"
    REJECTED = "REJECTED"


_INLINE_LITERAL = re.compile(
    r"(?<![\w:\\]):(?:term|envvar|option|file|program|kbd|literal|code|"
    r"c:(?:func|data|type|member|macro|struct|union|enum|var)|"
    r"py:(?:func|class|meth|attr|data|mod|obj|exc|const|deco)):`([^~!<>`\r\n][^<>`\r\n]*)`"
    r"|(?<![\w:`\\])(`{1,2})(?!`)([^`\r\n]+?)(?<!`)\2(?!`)"
)
_RAW_BLOCK = re.compile(
    r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\r\n]*\r?\n.*?^ {0,3}(?P=fence)[ \t]*$"
    r"|<pre(?:\s[^<>]*)?>.*?</pre>",
    flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*)?\s*/?>|<!--[^<>]*-->", re.DOTALL)
_HTML_SIMPLE = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9]*)\s*(/?)>")
_HTML_LINK = re.compile(r"""<a\s+href=(?:"[^"<>]*"|'[^'<>]*')\s*>""", re.I)
_INLINE_TAGS = frozenset({"a", "b", "code", "em", "i", "kbd", "samp", "span", "strong", "var"})
_BLOCK_TAGS = frozenset({"p", "div", "li", "ul", "ol", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6"})
_ENTITY = re.compile(r"&(?:#[xX][0-9A-Fa-f]{1,6}|#[0-9]{1,7}|[A-Za-z][A-Za-z0-9]{1,31});")
_MARKDOWN_LINK = re.compile(r"(?<![!\\])\[([^][\r\n]+)\]\(https?://[^\s()<>]+\)")
_MARKDOWN_EMPHASIS = re.compile(
    r"(?<![\w*_`\\])(?P<mark>\*\*|__|\*|_)(?!\s)(?P<body>[^\r\n]+?)(?<!\s)(?P=mark)(?![\w*_])"
)
_NEGATION_PREFIX = re.compile(
    r"\b(?:not|never|no|cannot|inte|aldrig|ingen|inget|inga|[a-z]+n['’]t)"
    r"(?:\s+(?:actually|currently|necessarily|normally|even|yet|längre|alls|bara))*\s*$",
    re.I,
)
_CONNECTOR = frozenset("._-/:=−+")
_NUMERIC_PREFIX = frozenset("+-−<>=≤≥±")


def _html_wrappers(text: str) -> str:
    """Keep unfamiliar or unbalanced HTML literal to avoid changing hidden or technical text."""
    output = []
    stack = []
    end = 0
    for token in _HTML_TAG.finditer(text):
        output.append(text[end:token.start()])
        end = token.end()
        if _HTML_LINK.fullmatch(token[0]):
            stack.append("a")
            continue
        simple = _HTML_SIMPLE.fullmatch(token[0])
        if not simple:
            return text
        closing, name, self_closing = simple.groups()
        name = name.lower()
        if name == "br" and not closing:
            output.append(" ")
            continue
        if name not in _INLINE_TAGS | _BLOCK_TAGS or self_closing:
            return text
        if closing:
            if not stack or stack.pop() != name:
                return text
        else:
            stack.append(name)
        if name in _BLOCK_TAGS:
            output.append(" ")
    if stack:
        return text
    return "".join((*output, text[end:]))


def _entity(match: re.Match[str]) -> str:
    encoded = match[0]
    if not (encoded.startswith("&#") or encoded[1:] in html5):
        return encoded
    decoded = unescape(encoded)
    if not decoded or not all(char.isprintable() or char.isspace() for char in decoded):
        return encoded
    return decoded


def normalize_visible(text: str) -> str:
    """Remove only known presentation wrappers, keeping their literal payloads."""
    literals = []
    occupied = {match[1] for match in re.finditer(r"\0Q([0-9]+):", text)}
    salt = next(index for index in range(len(occupied) + 1) if str(index) not in occupied)
    prefix = f"\0Q{salt}:"

    def protect(literal: str) -> str:
        literals.append(literal)
        return f"{prefix}{len(literals) - 1}{prefix}"

    visible = _RAW_BLOCK.sub(lambda match: protect(match[0]), text)
    visible = _INLINE_LITERAL.sub(lambda match: protect(match[1] or match[3]), visible)
    visible = _html_wrappers(visible)
    visible = _MARKDOWN_LINK.sub(r"\1", visible)
    # Avoid introducing HTML-like characters before handling tags.
    visible = _MARKDOWN_EMPHASIS.sub(r"\g<body>", visible)
    visible = _ENTITY.sub(_entity, visible)
    visible = " ".join(visible.split())
    if literals:
        marker = re.compile(re.escape(prefix) + r"(\d+)" + re.escape(prefix))
        visible = marker.sub(lambda match: literals[int(match[1])], visible)
    return visible


def _word(char: str) -> bool:
    return char.isalnum() or char == "_"


def _token_cut(text: str, position: int) -> bool:
    if not 0 < position < len(text):
        return False
    left, right = text[position - 1], text[position]
    if _word(left) and _word(right):
        return True
    if left in _NUMERIC_PREFIX and right.isdigit():
        return True
    if right in "+#%" and (_word(left) or left == right):
        return True
    if right == "," and left.isdigit() and position + 1 < len(text):
        return text[position + 1].isdigit()
    if left == "," and right.isdigit() and position > 1:
        return text[position - 2].isdigit()
    if _word(left) and right in _CONNECTOR and position + 1 < len(text):
        return _word(text[position + 1]) or right == text[position + 1]
    if _word(right) and left in _CONNECTOR and position > 1:
        return _word(text[position - 2]) or left == text[position - 2]
    return False


def _contains(text: str, quote: str) -> bool:
    if not quote:
        return False
    start = text.find(quote)
    while start >= 0:
        end = start + len(quote)
        if not (_token_cut(text, start) or _token_cut(text, end)
                or _NEGATION_PREFIX.search(text[max(0, start - 100):start])):
            return True
        start = text.find(quote, start + 1)
    return False


def match_citation(excerpt: str, quote: str) -> CitationMatch:
    """Distinguish a literal quote from an exact match of visible wording."""
    if _contains(excerpt, quote) and any(_contains(match[0], quote) for match in _RAW_BLOCK.finditer(excerpt)):
        return CitationMatch.EXACT_ORIGINAL
    if not _contains(normalize_visible(excerpt), normalize_visible(quote)):
        return CitationMatch.REJECTED
    return CitationMatch.EXACT_ORIGINAL if _contains(excerpt, quote) else CitationMatch.NORMALIZED_EXACT
