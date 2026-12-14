"""Provider contracts and a bounded reader for public, untrusted documents."""

import asyncio
import codecs
import ipaddress
import math
import socket
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from dataclasses import dataclass
from decimal import Decimal
from threading import BoundedSemaphore, Thread
from typing import Protocol
from unicodedata import category
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from .research_documents import ProcessedDocument, RestrictedDocument, process_html, process_text


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str | None = None
    snippet: str | None = None
    author: str | None = None
    published_at: str | None = None
    source_type: str | None = None


@dataclass(frozen=True)
class SearchResponse:
    """Cost None indicates unknown billing after a dispatched request."""

    hits: tuple[SearchHit, ...]
    cost_usd: Decimal | None = Decimal(0)


class ResearchProvider(Protocol):
    def quote_search(self, query: str, limit: int) -> Decimal:
        """Return a cost ceiling without sending a request."""
        ...

    def search(self, query: str, limit: int, timeout: float) -> SearchResponse:
        """Perform one search under its quoted ceiling."""
        ...


@dataclass(frozen=True)
class FetchedDocument:
    url: str
    text: str
    title: str | None = None
    limitations: tuple[str, ...] = ()
    cost_usd: Decimal | None = Decimal(0)
    document: ProcessedDocument | None = None
    downloaded_bytes: int | None = None


class DocumentReader(Protocol):
    def quote_fetch(self, url: str) -> Decimal:
        """Return a cost ceiling without sending a request."""
        ...

    def fetch(self, url: str, timeout: float) -> FetchedDocument:
        """Return public document text fetched within the configured limits."""
        ...


class ResearchProviderError(RuntimeError):
    """A search or a public document could not be retrieved."""


class ResearchTimeout(ResearchProviderError):
    """A research operation exceeded its allotted time."""


class UnsafeSourceError(ResearchProviderError):
    """A document target violates the public network policy."""


class DocumentUnavailable(ResearchProviderError):
    """Public document could not be read, with a safe diagnostic category."""

    def __init__(
        self, reason: str, message: str, *, http_status: int | None = None, downloaded_bytes: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.http_status = http_status
        self.downloaded_bytes = downloaded_bytes


_DNS_SLOTS = BoundedSemaphore(4)
_REDIRECTS = {301, 302, 303, 307, 308}
_IP = ipaddress.IPv4Address | ipaddress.IPv6Address
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96"), ipaddress.IPv6Network("64:ff9b:1::/48")
_INTERNAL_DOMAINS = (".localhost", ".local", ".internal", ".home.arpa", ".onion")
_ENCODINGS = {"utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252", "iso8859-1", "ascii"}


@dataclass(frozen=True)
class _Target:
    url: str
    scheme: str
    host: str
    authority: str
    port: int
    path: str
    query: str

    def pinned_url(self, address: _IP) -> str:
        authority = f"[{address}]" if isinstance(address, ipaddress.IPv6Address) else str(address)
        return urlunsplit((self.scheme, authority, self.path, self.query, ""))


def _validate_url_text(value: str) -> None:
    if not value or len(value) > 4096 or "\\" in value or any(
        char.isspace() or category(char).startswith("C") for char in value
    ):
        raise UnsafeSourceError("Källadressen innehåller otillåtna tecken eller är för lång.")


def _target(url: str) -> _Target:
    _validate_url_text(url)
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
        port = parts.port
    except (ValueError, UnicodeError) as error:
        raise UnsafeSourceError("Ogiltig källadress.") from error
    if parts.scheme not in ("http", "https") or not host or parts.username is not None or "%" in host:
        raise UnsafeSourceError("Källadressen måste använda publik HTTP(S) utan inloggningsuppgifter.")
    default_port = 443 if parts.scheme == "https" else 80
    if port is not None and port != default_port:
        raise UnsafeSourceError("Källadressen använder en annan port än HTTP(S)-standardporten.")
    address = _as_ip(host)
    if address is None and (("." not in host) or host.endswith(_INTERNAL_DOMAINS)):
        raise UnsafeSourceError("Källadressen pekar på ett lokalt eller otillåtet värdnamn.")
    authority = f"[{host}]" if isinstance(address, ipaddress.IPv6Address) else host
    canonical = urlunsplit((parts.scheme, authority, parts.path or "/", parts.query, ""))
    return _Target(canonical, parts.scheme, host, authority, default_port, parts.path or "/", parts.query)


def _as_ip(host: str) -> _IP | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _public_ip(address: _IP) -> bool:
    if not address.is_global or address.is_multicast or address.is_reserved:
        return False
    if isinstance(address, ipaddress.IPv6Address):
        return not (
            address.scope_id is not None or address.ipv4_mapped or address.sixtofour or address.teredo
            or any(address in network for network in _NAT64)
        )
    return True


def _resolve(host: str, port: int) -> Iterable[str]:
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    return tuple(info[4][0] for info in addresses)


class PublicDocumentReader:
    """Read public HTML or plain text using DNS pinning and no ambient credentials."""

    def __init__(
        self, *, max_bytes: int = 1_000_000, max_text_chars: int = 120_000, max_redirects: int = 3,
        resolver: Callable[[str, int], Iterable[str]] | None = None, transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if max_bytes <= 0 or max_text_chars <= 0 or max_redirects < 0:
            raise ValueError("Ogiltiga gränser för dokumenthämtning.")
        self._max_bytes = max_bytes
        self._max_text_chars = max_text_chars
        self._max_redirects = max_redirects
        self._resolver = resolver or _resolve
        self._transport = transport

    def quote_fetch(self, url: str) -> Decimal:
        return Decimal(0)

    def fetch(self, url: str, timeout: float) -> FetchedDocument:
        return asyncio.run(self.fetch_async(url, timeout))

    def fetch_bounded(self, url: str, timeout: float, max_bytes: int) -> FetchedDocument:
        """Apply a caller's remaining shared byte allowance without changing reader state."""
        return asyncio.run(self.fetch_async(url, timeout, max_bytes=max_bytes))

    async def fetch_async(self, url: str, timeout: float, *, max_bytes: int | None = None) -> FetchedDocument:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ResearchTimeout("Ingen tid återstår för dokumenthämtning.")
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
            raise DocumentUnavailable("SIZE_LIMIT", "Ingen datamängd återstår för dokumenthämtning.", downloaded_bytes=0)
        limit = self._max_bytes if max_bytes is None else min(self._max_bytes, max_bytes)
        try:
            deadline = asyncio.get_running_loop().time() + timeout
            async with asyncio.timeout_at(deadline):
                document = await self._fetch(url, timeout, limit)
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError
                return document
        except (TimeoutError, httpx.TimeoutException):
            raise ResearchTimeout("Dokumenthämtningen nådde tidsgränsen.") from None
        except (httpx.RequestError, httpx.InvalidURL):
            raise DocumentUnavailable("NETWORK", "Dokumentet kunde inte hämtas via HTTP(S).") from None

    async def _address(self, target: _Target) -> _IP:
        literal = _as_ip(target.host)
        if literal is not None:
            addresses = (literal,)
        else:
            if not _DNS_SLOTS.acquire(blocking=False):
                raise ResearchTimeout("Ingen ledig DNS-uppslagning för dokumenthämtningen.")
            future: Future[tuple[str, ...]] = Future()
            future.set_running_or_notify_cancel()

            def lookup() -> None:
                try:
                    future.set_result(tuple(self._resolver(target.host, target.port)))
                except Exception as error:
                    future.set_exception(error)
                finally:
                    _DNS_SLOTS.release()

            worker = Thread(target=lookup, daemon=True)
            try:
                worker.start()
            except BaseException:
                _DNS_SLOTS.release()
                raise
            try:
                addresses = tuple(_as_ip(value) for value in await asyncio.wrap_future(future))
            except OSError:
                raise DocumentUnavailable("DNS", "Källans värdnamn kunde inte slås upp.") from None
        public = [address for address in addresses if address is not None and _public_ip(address)]
        if not public or len(public) != len(addresses):
            raise UnsafeSourceError("Källans värd måste peka uteslutande på publika IP-adresser.")
        return public[0]

    async def _fetch(self, url: str, timeout: float, max_bytes: int) -> FetchedDocument:
        target = _target(url)
        for redirect in range(self._max_redirects + 1):
            address = await self._address(target)
            headers = {
                "Host": target.authority, "Accept": "text/html, text/plain, application/xhtml+xml",
                "Accept-Encoding": "identity", "User-Agent": "AI-Council/5 Public Research Reader",
            }
            # A fresh pool per hop keeps TLS validation and cookies scoped to this request.
            async with httpx.AsyncClient(
                timeout=timeout, trust_env=False, follow_redirects=False, transport=self._transport,
            ) as client:
                async with client.stream(
                    "GET", target.pinned_url(address), headers=headers, extensions={"sni_hostname": target.host},
                ) as response:
                    if response.status_code not in _REDIRECTS:
                        return await self._document(response, url, target.url, max_bytes)
                    if redirect == self._max_redirects:
                        raise DocumentUnavailable("REDIRECT_LIMIT", "Källan överskred gränsen för omdirigeringar.")
                    location = response.headers.get("location", "")
                    _validate_url_text(location)
                    next_target = _target(urljoin(target.url, location))
                    if target.scheme == "https" and next_target.scheme == "http":
                        raise UnsafeSourceError("Källans omdirigering byter från HTTPS till HTTP.")
                    target = next_target
        raise AssertionError("Gränsen för omdirigeringar ska ha avslutat hämtningen.")

    async def _document(
        self, response: httpx.Response, original_url: str, url: str, max_bytes: int,
    ) -> FetchedDocument:
        if response.status_code != 200:
            raise DocumentUnavailable(
                "HTTP_STATUS", f"Källan var inte tillgänglig för publik hämtning (HTTP {response.status_code}).",
                http_status=response.status_code, downloaded_bytes=0,
            )
        kind = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if kind not in {"text/plain", "text/html", "application/xhtml+xml"}:
            raise DocumentUnavailable(
                "UNSUPPORTED_FORMAT", "Källans format stöds inte för automatisk textutläsning.", downloaded_bytes=0,
            )
        if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
            raise DocumentUnavailable("UNSUPPORTED_ENCODING", "Komprimerade källdokument accepteras inte.", downloaded_bytes=0)
        size = response.headers.get("content-length")
        if size is not None and (not size.isascii() or not size.isdecimal() or len(size) > 12 or int(size) > max_bytes):
            # Do not request the response body when its declared size exceeds the allowance.
            raise DocumentUnavailable(
                "SIZE_LIMIT", "Källdokumentet överskrider storleksgränsen eller har okänd längd.", downloaded_bytes=0,
            )
        data = bytearray()
        if response.is_stream_consumed:
            # An injected transport can supply an already-buffered response.
            data.extend(response.content)
        else:
            async for chunk in response.aiter_raw():
                if len(data) + len(chunk) > max_bytes:
                    raise DocumentUnavailable("SIZE_LIMIT", "Källdokumentet överskrider storleksgränsen.")
                data.extend(chunk)
        if len(data) > max_bytes:
            raise DocumentUnavailable("SIZE_LIMIT", "Källdokumentet överskrider storleksgränsen.")

        limitations = []
        try:
            encoding = codecs.lookup(response.charset_encoding or "utf-8-sig").name
        except LookupError:
            encoding = ""
        if encoding not in _ENCODINGS:
            encoding = "utf-8-sig"
            limitations.append("Källans teckenkodning stöddes inte; UTF-8 användes.")
        try:
            text = data.decode(encoding)
        except UnicodeError:
            text = data.decode("utf-8-sig", errors="replace")
            limitations.append("Delar av källans text gick inte att avkoda.")
        try:
            process = process_text if kind == "text/plain" else process_html
            document = process(text, original_url=original_url, final_url=url, max_text_chars=self._max_text_chars)
        except RestrictedDocument:
            raise DocumentUnavailable("RESTRICTED", "Källans metadata anger begränsad åtkomst.", downloaded_bytes=len(data)) from None
        except (AssertionError, ValueError):
            raise DocumentUnavailable("PARSE", "Källdokumentets text gick inte att tolka.", downloaded_bytes=len(data)) from None
        if not document.text:
            raise DocumentUnavailable("EMPTY", "Källdokumentet innehöll ingen tillgänglig text.", downloaded_bytes=len(data))
        if document.truncated:
            limitations.append("Källans synliga text kortades vid läsarens teckengräns.")
        return FetchedDocument(url, " ".join(document.text.split()), document.title, tuple(limitations),
                               document=document, downloaded_bytes=len(data))
