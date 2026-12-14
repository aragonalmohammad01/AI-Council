"""Extract inert, bounded document passages with provenance and public link candidates."""

import ipaddress
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from unicodedata import category
from urllib.parse import urljoin, urlsplit


_BLOCKED_HTML = {"script", "style", "iframe", "object", "svg", "math", "template", "noscript", "form"}
_CHROME_HTML = {"nav", "aside", "header", "footer"}
_VOID_HTML = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_PAGE_CHROME = re.compile(
    r"(?:^|[^\w]|_)(?:toc|table[ _-]+of[ _-]+contents|navigation|breadcrumbs?|cookie[ _-]+(?:banner|consent|notice)"
    r"|sphinxsidebar|sidebar|menubar|page[ _-]+(?:header|footer))(?:$|[^\w]|_)", re.I,
)
_RESTRICTED_ACCESS = re.compile(r'"(?:https?://schema\.org/)?isAccessibleForFree"\s*:\s*(?:false|"false")\s*[,}]', re.I)
_HEADINGS = {f"h{n}" for n in range(1, 7)}
_PARAGRAPHS = {"p", "li", "tr", "blockquote", "pre", "dt", "dd"}
_CONTAINERS = {"main", "article", "div", "section", "details"}
_VERSION = re.compile(r"(?<![\w.])v?(\d{1,4}\.\d{1,4}(?:\.\d{1,4})?(?:[-+][\w.-]{1,24})?)(?![\w.]\d)", re.I)
_MAX_BLOCKS = 4096
_MAX_LINKS = 160
_MAX_BLOCKED_DEPTH = 128
_PASSAGE_CHARS = 1000
_STRUCTURED_CHARS = 4000
_OVERLAP = 130
_MARKDOWN_HEADING = re.compile(r" {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
_CODE_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


@dataclass(frozen=True)
class DocumentPassage:
    text: str
    start: int
    end: int
    headings: tuple[str, ...] = ()
    anchor: str | None = None
    kind: str = "prose"
    original_line: int | None = None
    original_column: int | None = None


@dataclass(frozen=True)
class DocumentLink:
    url: str
    label: str
    headings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProcessedDocument:
    original_url: str
    final_url: str
    title: str | None
    version: str | None
    text: str
    passages: tuple[DocumentPassage, ...]
    links: tuple[DocumentLink, ...]
    truncated: bool = False


@dataclass(frozen=True)
class _Block:
    text: str
    headings: tuple[str, ...] = ()
    anchor: str | None = None
    kind: str = "prose"
    line: int | None = None
    column: int | None = None


def _clean(text: str) -> str:
    return "".join(char for char in text if not category(char).startswith("C") or char.isspace())


def _flat(text: str) -> str:
    return " ".join(_clean(text).split())


def _version(metadata: str, title: str | None, url: str) -> str | None:
    try:
        path = urlsplit(url).path
    except ValueError:
        path = ""
    for location in (metadata, title or "", path):
        if match := _VERSION.search(location):
            return match[1]
    return None


def _words_before(text: str, target: int) -> int:
    last_whitespace = max((i for i in range(max(0, target - 90), target) if text[i].isspace()), default=target)
    return last_whitespace


def _parts(text: str, span: int, overlap: int):
    start = 0
    while start < len(text):
        end = min(start + span, len(text))
        if end < len(text):
            sentence = list(re.finditer(r"[.!?;](?=\s)", text[max(start, end - 190):end]))
            end = max(start, end - 190) + sentence[-1].end() if sentence else _words_before(text, end)
        part = text[start:end].rstrip()
        if part:
            yield start, start + len(part)
        if end >= len(text):
            break
        threshold = max(start + 1, end - overlap)
        start = threshold
        while start < end and start > 0 and not text[start - 1].isspace():
            start += 1
        while start < len(text) and text[start].isspace():
            start += 1


def _finish(
    blocks, *, original_url: str, final_url: str, title: str | None, version_hint: str = "",
    links: tuple[DocumentLink, ...] = (), max_text_chars: int, block_limit: bool = False,
) -> ProcessedDocument:
    content = []
    passages = []
    offset = 0
    truncated = block_limit
    for index, block in enumerate(blocks):
        if index == _MAX_BLOCKS:
            truncated = True
            break
        spacing = 2 if content else 0
        remaining = max_text_chars - offset - spacing
        if remaining <= 0:
            truncated = True
            break
        text = block.text
        kind = block.kind
        if len(text) > remaining:
            text = text[:_words_before(text, remaining)].rstrip()
            truncated = True
            if kind in {"code", "definition"}:
                kind += "_fragment"
        if text:
            if spacing:
                content.append("\n\n")
                offset += spacing
            content.append(text)
            maximum = _STRUCTURED_CHARS if kind in {"code", "definition"} else _PASSAGE_CHARS
            mode = kind if len(text) <= maximum or kind not in {"code", "definition"} else kind + "_fragment"
            for start, end in _parts(text, maximum, 0 if kind == "code" else _OVERLAP):
                passages.append(DocumentPassage(
                    text[start:end], offset + start, offset + end, block.headings,
                    block.anchor, mode, block.line, block.column,
                ))
            offset += len(text)
        if truncated and text != block.text:
            break
    return ProcessedDocument(original_url, final_url, title, _version(version_hint, title, final_url), "".join(content),
                             tuple(passages), links, truncated)


def _plain_blocks(text: str):
    headings: list[tuple[int, str]] = []
    current: list[str] = []
    begin = 0
    fence = ""
    for line, row in enumerate(text.split("\n"), start=1):
        if fence:
            if row.lstrip().startswith(fence) and row.strip().strip(fence[0]) == "":
                if current:
                    yield _Block("\n".join(current), tuple(label for _, label in headings), kind="code", line=begin, column=0)
                fence, current = "", []
            else:
                current.append(row)
            continue
        heading = _MARKDOWN_HEADING.fullmatch(row)
        opening = _CODE_FENCE.match(row)
        if heading or opening or not row.strip():
            if current:
                yield _Block("\n".join(current).strip(), tuple(label for _, label in headings), line=begin, column=0)
                current = []
            if heading:
                level, label = len(heading[1]), heading[2].strip()
                headings = [(rank, name) for rank, name in headings if rank < level]
                headings.append((level, label[:300]))
                yield _Block(label, tuple(name for _, name in headings), kind="heading", line=line, column=0)
            elif opening:
                fence = opening[1]
                begin = line + 1
        else:
            if not current:
                begin = line
            current.append(row)
    if current:
        body = "\n".join(current)
        yield _Block(body if fence else body.strip(), tuple(label for _, label in headings),
                     kind="code_fragment" if fence else "prose", line=begin, column=0)


def process_text(
    text: str, *, original_url: str, final_url: str | None = None, title: str | None = None,
    max_text_chars: int = 120_000,
) -> ProcessedDocument:
    cleaned = _clean(text.replace("\r\n", "\n").replace("\r", "\n"))
    return _finish(_plain_blocks(cleaned), original_url=original_url, final_url=final_url or original_url,
                   title=title, max_text_chars=max_text_chars)


def _public_link(base: str, href: str) -> str | None:
    if not href or len(href) > 2048 or "\\" in href or any(c.isspace() or category(c).startswith("C") for c in href):
        return None
    try:
        full = urljoin(base, href)
        parts = urlsplit(full)
        host = (parts.hostname or "").rstrip(".")
        if parts.scheme not in {"http", "https"} or not host or parts.username is not None or "%" in host:
            return None
        if parts.port not in {None, 443 if parts.scheme == "https" else 80}:
            return None
        if urlsplit(base).scheme == "https" and parts.scheme != "https":
            return None
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            if "." not in host or host.casefold().endswith((".localhost", ".local", ".internal", ".home.arpa", ".onion")):
                return None
        else:
            if not literal.is_global or literal.is_multicast or literal.is_reserved:
                return None
    except ValueError:
        return None
    return full   # Actual retrieval still uses pinned, public DNS and the redirect policy.


class _InertHTML(HTMLParser):
    def __init__(self, base: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base = base
        self.blocks: list[_Block] = []
        self.block_limit = False
        self.links: dict[str, DocumentLink] = {}
        self.title: list[str] = []
        self.version = ""
        self.paywall = False
        self._blocked: list[tuple[str, bool]] = []
        self._in_head = False
        self._in_title = False
        self._schema_script = False
        self._active: str | None = None
        self._body: list[str] = []
        self._headings: list[tuple[int, str, str | None]] = []
        self._block_anchor: str | None = None
        self._definition_anchor: str | None = None
        self._section_anchor: str | None = None
        self._start = (1, 0)
        self._link: tuple[str, list[str]] | None = None

    def _anchor(self, attributes: dict[str, str | None]) -> str | None:
        value = attributes.get("id") or attributes.get("name")
        if value and len(value) <= 180 and all(c.isprintable() and not c.isspace() for c in value):
            return value
        return None

    def _add_link(self, href: str, label: str) -> None:
        if len(self.links) < _MAX_LINKS and (url := _public_link(self.base, href)):
            self.links.setdefault(url, DocumentLink(url, _flat(label)[:240], tuple(text for _, text, _ in self._headings)))

    def _flush(self) -> None:
        text = "".join(self._body)
        tag = self._active
        self._body = []
        self._active = None
        value = _clean(text).strip("\r\n") if tag == "pre" else _flat(text)
        if not value:
            return
        if len(self.blocks) >= _MAX_BLOCKS:
            self.block_limit = True
            return
        if tag in _HEADINGS:
            level = int(tag[1])
            self._headings = [heading for heading in self._headings if heading[0] < level]
            self._headings.append((level, value[:300], self._block_anchor or self._section_anchor))
        headings = tuple(label for _, label, _ in self._headings)
        anchor = self._block_anchor or (self._headings[-1][2] if self._headings else self._section_anchor)
        kind = "code" if tag == "pre" else "heading" if tag in _HEADINGS else "definition" if tag in {"dt", "dd"} else "prose"
        if tag == "dd" and self.blocks and self.blocks[-1].kind == "definition" and self._definition_anchor is not None:
            old = self.blocks.pop()
            self.blocks.append(_Block(old.text + "\n" + value, old.headings, old.anchor, old.kind, old.line, old.column))
        else:
            self.blocks.append(_Block(value, headings, anchor, kind, *self._start))
        self._definition_anchor = (anchor or "") if tag == "dt" else None
        self._block_anchor = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        if tag == "script":
            self._schema_script = (attr.get("type") or "").strip().casefold() == "application/ld+json"
        style = "".join((attr.get("style") or "").casefold().split())
        hidden = "hidden" in attr or (attr.get("aria-hidden") or "").casefold() == "true" or any(
            rule in style for rule in ("display:none", "visibility:hidden")
        )
        chrome = tag in _CHROME_HTML or (attr.get("role") or "").lower() in {
            "navigation", "contentinfo", "banner", "complementary",
        } or any(_PAGE_CHROME.search(attr.get(name) or "") for name in ("id", "class", "aria-label"))
        private_chrome = any("cookie" in (attr.get(name) or "").casefold() for name in ("id", "class", "aria-label"))
        allowed = not hidden and tag not in _BLOCKED_HTML and not private_chrome and all(link for _, link in self._blocked)
        if allowed and tag == "a" and (href := attr.get("href")):
            self._link = (href, [])
        if allowed and tag == "option" and (href := attr.get("value")) and "/" in href:
            self._link = (href, [])
        if tag in _VOID_HTML:
            if allowed and tag == "br" and not self._blocked:
                self._body.append("\n" if self._active == "pre" else " ")
            rel = (attr.get("rel") or "").lower().split()
            if allowed and tag == "link" and any(name in rel for name in ("next", "prev", "alternate", "canonical")):
                self._add_link(attr.get("href") or "", attr.get("title") or " ".join(rel))
            if allowed and tag == "meta" and (attr.get("name") or "").lower() in {"version", "document-version"}:
                self.version = (attr.get("content") or "")[:120]
            return
        if self._blocked or not allowed or chrome:
            if len(self._blocked) >= _MAX_BLOCKED_DEPTH:
                raise ValueError("Dokumentets nästlade HTML överskrider parsergränsen.")
            self._blocked.append((tag, allowed))
            return
        if tag == "head":
            self._in_head = True
        elif tag == "title":
            self._in_title = True
        elif tag in _HEADINGS or tag in _PARAGRAPHS:
            if self._active == "pre":
                return
            if self._active == "dd" and tag in {"p", "li"}:
                self._body.append(" ")
                return
            self._flush()
            self._active, self._block_anchor, self._start = tag, self._anchor(attr), self.getpos()
        elif tag in _CONTAINERS and (anchor := self._anchor(attr)):
            self._section_anchor = anchor
        elif tag in {"td", "th"}:
            self._body.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"a", "option"} and self._link is not None and all(allowed for _, allowed in self._blocked):
            href, text = self._link
            self._add_link(href, "".join(text))
            self._link = None
        if self._blocked:
            if any(name == tag for name, _ in self._blocked):
                while self._blocked.pop()[0] != tag:
                    pass
            if tag == "script":
                self._schema_script = False
        elif tag == "head":
            self._in_head = False
        elif tag == "title":
            self._in_title = False
        elif tag == self._active or (self._active is None and tag in _CONTAINERS):
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._schema_script and _RESTRICTED_ACCESS.search(data):
            self.paywall = True
        if self._link is not None and all(allowed for _, allowed in self._blocked):
            self._link[1].append(data)
        if not self._blocked:
            if self._in_title:
                self.title.append(data)
            elif not self._in_head:
                if not self._body:
                    self._start = self.getpos()
                self._body.append(data)


class RestrictedDocument(ValueError):
    """The page metadata declares restricted access."""


def process_html(
    html: str, *, original_url: str, final_url: str | None = None, max_text_chars: int = 120_000,
) -> ProcessedDocument:
    url = final_url or original_url
    parser = _InertHTML(url)
    parser.feed(html)
    parser.close()
    parser._flush()
    if parser.paywall:
        raise RestrictedDocument("Källans metadata anger begränsad åtkomst.")
    return _finish(parser.blocks, original_url=original_url, final_url=url, title=_flat("".join(parser.title))[:300] or None,
                   version_hint=parser.version, links=tuple(parser.links.values()), max_text_chars=max_text_chars,
                   block_limit=parser.block_limit)
