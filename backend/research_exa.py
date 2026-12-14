"""Exa Lite adapter for optional, budgeted original-source discovery."""

import json
from decimal import Decimal
from time import monotonic

import httpx

from .research_provider import ResearchProviderError, ResearchTimeout, SearchHit, SearchResponse


_SEARCH_PRICE_USD = Decimal("0.004")
_MAX_RESPONSE_BYTES = 512 * 1024


class ExaSearchError(ResearchProviderError):
    def __init__(self, http_status: int) -> None:
        super().__init__(f"Exa returnerade HTTP-status {http_status}.")
        self.http_status = http_status
        self.reason = (
            "AUTHENTICATION" if http_status in (401, 403)
            else "RATE_LIMIT" if http_status == 429
            else "PROVIDER_ERROR"
        )


class ExaResearchProvider:
    """Search the Exa index. Document fetching belongs to the separate public reader."""

    def __init__(self, api_key: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self._api_key = api_key.strip()
        if not self._api_key or any(not 33 <= ord(character) <= 126 for character in self._api_key):
            raise ValueError("Exa-nyckeln saknas eller har ogiltigt format.")
        self._http = httpx.Client(
            base_url="https://api.exa.ai",
            headers={"Accept": "application/json", "Accept-Encoding": "identity", "x-api-key": self._api_key},
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    def __enter__(self) -> "ExaResearchProvider":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def quote_search(self, query: str, limit: int) -> Decimal:
        self._prepare_query(query, limit)
        # Published Lite price includes up to ten results without content add-ons.
        return _SEARCH_PRICE_USD

    def search(self, query: str, limit: int, timeout: float) -> SearchResponse:
        query = self._prepare_query(query, limit)
        if type(timeout) not in (int, float) or not 0 < timeout <= 60:
            raise ValueError("Exas tidsgräns måste vara mellan 0 och 60 sekunder.")
        deadline = monotonic() + timeout
        payload = {"query": query, "type": "lite", "numResults": limit}
        try:
            with self._http.stream("POST", "/search", json=payload, timeout=timeout) as response:
                if not response.is_success:
                    raise ExaSearchError(response.status_code)
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ResearchProviderError("Exas svar hade oväntad innehållskodning.")
                content = bytearray()
                for chunk in response.iter_bytes(chunk_size=16 * 1024):
                    if monotonic() >= deadline:
                        raise ResearchTimeout("Exas sökning nådde tidsgränsen.")
                    if len(content) + len(chunk) > _MAX_RESPONSE_BYTES:
                        raise ResearchProviderError("Exas svar överskred storleksgränsen.")
                    content.extend(chunk)
        except httpx.TimeoutException:
            raise ResearchTimeout("Exas sökning nådde tidsgränsen.") from None
        except httpx.RequestError:
            raise ResearchProviderError("Exas sökning kunde inte hämtas.") from None
        if monotonic() >= deadline:
            raise ResearchTimeout("Exas sökning nådde tidsgränsen.")

        try:
            data = json.loads(content)
        except (ValueError, RecursionError):
            raise ResearchProviderError("Exa returnerade ogiltig JSON.") from None
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ResearchProviderError("Exas svar saknade en lista med sökträffar.")
        hits = []
        for result in data["results"][:limit]:
            if not isinstance(result, dict):
                continue
            url = self._metadata(result.get("url"), 2048)
            if url is not None:
                hits.append(SearchHit(
                    url=url, title=self._metadata(result.get("title"), 500),
                    author=self._metadata(result.get("author"), 500),
                    published_at=self._metadata(result.get("publishedDate"), 64),
                ))
        # costDollars is an estimate. Leave actual billing unknown so the coordinator retains the quote.
        return SearchResponse(tuple(hits), cost_usd=None)

    def _prepare_query(self, query: str, limit: int) -> str:
        if not isinstance(query, str):
            raise ValueError("Exas sökfråga är utanför tillåtet format.")
        query = query.strip()
        if not 3 <= len(query) <= 180 or self._api_key in query or not query.isprintable():
            raise ValueError("Exas sökfråga är utanför tillåtet format.")
        if type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("Exa Lite är begränsad till 1–10 träffar per anrop.")
        return query

    def _metadata(self, value: object, max_chars: int) -> str | None:
        if isinstance(value, str) and self._api_key not in value:
            value = value.strip()
            return value if 0 < len(value) <= max_chars else None
        return None
