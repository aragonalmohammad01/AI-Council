"""Reusable HTTP client for the OpenRouter API."""

from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from .config import load_local_setting


def amount(value: object) -> Decimal | None:
    """Parse a finite, non-negative credit amount."""
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() and number >= 0 else None


def token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def load_api_key() -> str | None:
    """Read the process setting or the project-local .env without logging values."""
    return load_local_setting("OPENROUTER_API_KEY")


class OpenRouterError(Exception):
    """Base error for OpenRouter operations."""


class OpenRouterConfigurationError(OpenRouterError):
    pass


class OpenRouterApprovalError(OpenRouterError):
    pass


class OpenRouterTimeoutError(OpenRouterError):
    pass


class OpenRouterNetworkError(OpenRouterError):
    pass


class OpenRouterResponseError(OpenRouterError):
    pass


class OpenRouterGenerationError(OpenRouterResponseError):
    """A provider error inside a response that may still include output and usage."""

    def __init__(
        self, content: object, usage: object, finish_reason: object = None, *,
        detail: str = "The OpenRouter provider did not complete the chat.",
    ) -> None:
        self.content = content if isinstance(content, str) else None
        self.usage = usage
        self.finish_reason = finish_reason if isinstance(finish_reason, str) else None
        super().__init__(detail)


class OpenRouterHTTPError(OpenRouterError):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        detail = {
            401: "API key rejected",
            402: "insufficient credits",
            403: "access forbidden",
            408: "request timed out on the server",
            429: "rate limit reached",
        }.get(status_code, "server error" if status_code >= 500 else "unexpected HTTP status")
        super().__init__(f"OpenRouter HTTP {status_code}: {detail}.")


class OpenRouterClient:
    """Synchronous client; its HTTPX connection pool can be shared across threads."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
            raise OpenRouterConfigurationError("OpenRouter timeout must be a positive finite number.")
        self._api_key = api_key.strip() if api_key else ""
        if any(not 33 <= ord(character) <= 126 for character in self._api_key):
            raise OpenRouterConfigurationError("OPENROUTER_API_KEY has an invalid format.")
        self._phase_timeout = timeout
        self._http = httpx.Client(
            base_url="https://openrouter.ai/api/v1/",
            headers={"Accept": "application/json"},
            timeout=httpx.Timeout(timeout),
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    def __enter__(self) -> "OpenRouterClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def check_key(self) -> None:
        """Verify authentication via a metadata request without exposing key details."""
        body = self._request("GET", "key", authenticated=True)
        if not isinstance(body.get("data"), dict):
            raise OpenRouterResponseError("OpenRouter returned invalid key metadata.")

    def list_models(self) -> list[dict[str, Any]]:
        """Fetch the public catalog across output modalities, including price metadata."""
        body = self._request("GET", "models", params={"output_modalities": "all"})
        models = body.get("data")
        if not isinstance(models, list) or not all(
            isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"]
            for model in models
        ):
            raise OpenRouterResponseError("OpenRouter returned an invalid model catalog.")
        return models

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_completion_tokens: int,
        allow_paid: bool = False,
        reasoning_effort: str | None = None,
        provider: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send a non-streaming text chat after the caller has approved potential costs."""
        if allow_paid is not True:
            raise OpenRouterApprovalError("Chat requires explicit approval for potential costs.")
        if not model.strip():
            raise ValueError("A model ID is required.")
        if type(max_completion_tokens) is not int or max_completion_tokens <= 0:
            raise ValueError("The completion token limit must be a positive integer.")

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
            "stream": False,
        }
        if reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort, "exclude": True}
        if provider is not None:
            payload["provider"] = provider
        options = {"timeout": min(timeout, self._phase_timeout)} if timeout is not None else {}
        body = self._request("POST", "chat/completions", authenticated=True, json=payload, **options)
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OpenRouterGenerationError(
                None, body.get("usage"), detail="OpenRouter returned invalid chat choices.",
            )
        choice = choices[0]
        if choice.get("finish_reason") == "error" or choice.get("error") is not None:
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            raise OpenRouterGenerationError(content, body.get("usage"), choice.get("finish_reason"))
        if not isinstance(choice.get("message"), dict):
            raise OpenRouterGenerationError(
                None, body.get("usage"), choice.get("finish_reason"),
                detail="OpenRouter returned an invalid chat message.",
            )
        return body

    def _request(
        self, method: str, path: str, *, authenticated: bool = False, **kwargs: Any
    ) -> dict[str, Any]:
        headers = {}
        if authenticated:
            if not self._api_key:
                raise OpenRouterConfigurationError("OPENROUTER_API_KEY is missing.")
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = self._http.request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException:
            raise OpenRouterTimeoutError("The OpenRouter request timed out.") from None
        except httpx.RequestError:
            raise OpenRouterNetworkError("The OpenRouter request failed in transit.") from None

        if not response.is_success:
            raise OpenRouterHTTPError(response.status_code)
        try:
            body = response.json()
        except ValueError:
            raise OpenRouterResponseError("OpenRouter returned invalid JSON.") from None
        if not isinstance(body, dict) or body.get("error") is not None:
            raise OpenRouterResponseError("OpenRouter returned an invalid response or an API error.")
        return body
