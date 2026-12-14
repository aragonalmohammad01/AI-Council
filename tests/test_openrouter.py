import json

import httpx
import pytest

from backend.openrouter import (
    OpenRouterApprovalError,
    OpenRouterClient,
    OpenRouterConfigurationError,
    OpenRouterHTTPError,
    OpenRouterNetworkError,
    OpenRouterResponseError,
    OpenRouterTimeoutError,
)

TEST_KEY = "mock-secret"


def test_key_check_uses_authenticated_get_without_returning_account_details():
    def handle(request):
        assert request.method == "GET"
        assert str(request.url) == "https://openrouter.ai/api/v1/key"
        assert request.headers["Authorization"] == f"Bearer {TEST_KEY}"
        return httpx.Response(200, json={"data": {"label": TEST_KEY}})

    with OpenRouterClient(TEST_KEY, transport=httpx.MockTransport(handle)) as client:
        assert client.check_key() is None


def test_public_catalog_returns_models_and_prices():
    model = {"id": "test/model", "pricing": {"prompt": "0.000001", "completion": "0.000005"}}

    def handle(request):
        assert request.method == "GET"
        assert str(request.url) == "https://openrouter.ai/api/v1/models?output_modalities=all"
        assert "Authorization" not in request.headers
        return httpx.Response(200, json={"data": [model]})

    with OpenRouterClient(transport=httpx.MockTransport(handle)) as client:
        assert client.list_models() == [model]


def test_key_check_requires_a_key_before_requesting():
    with OpenRouterClient(transport=httpx.MockTransport(unexpected_request)) as client:
        with pytest.raises(OpenRouterConfigurationError, match="OPENROUTER_API_KEY"):
            client.check_key()


def unexpected_request(request):
    pytest.fail(f"Unexpected request: {request.method} {request.url.path}")


@pytest.mark.parametrize("timeout", [0, -1, None, float("inf"), float("nan")])
def test_invalid_timeout_is_rejected(timeout):
    with pytest.raises(OpenRouterConfigurationError, match="timeout"):
        OpenRouterClient(timeout=timeout, transport=httpx.MockTransport(unexpected_request))


@pytest.mark.parametrize("consent", [{}, {"allow_paid": False}, {"allow_paid": "false"}])
def test_chat_does_not_send_without_explicit_consent(consent):
    with OpenRouterClient(TEST_KEY, transport=httpx.MockTransport(unexpected_request)) as client:
        with pytest.raises(OpenRouterApprovalError):
            client.chat_completion(
                model="test/model", messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=64, **consent,
            )


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, float("nan")])
def test_invalid_output_limit_cannot_send_a_paid_request(limit):
    with OpenRouterClient(TEST_KEY, transport=httpx.MockTransport(unexpected_request)) as client:
        with pytest.raises(ValueError, match="token limit"):
            client.chat_completion(
                model="test/model", messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=limit, allow_paid=True,
            )


def test_approved_chat_sends_the_selected_model_and_output_limit():
    messages = [{"role": "user", "content": "Hello"}]
    reply = {"choices": [{"message": {"role": "assistant", "content": "Hi"}}]}

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {TEST_KEY}"
        assert json.loads(request.content) == {
            "model": "test/model", "messages": messages,
            "max_completion_tokens": 64, "stream": False,
        }
        return httpx.Response(200, json=reply)

    with OpenRouterClient(TEST_KEY, transport=httpx.MockTransport(handle)) as client:
        assert client.chat_completion(
            model="test/model", messages=messages, max_completion_tokens=64, allow_paid=True,
        ) == reply


@pytest.mark.parametrize("status", [302, 401, 402, 403, 429, 503])
def test_http_errors_preserve_status_without_exposing_response_body(status):
    def handle(request):
        assert request.url.host == "openrouter.ai"
        return httpx.Response(
            status, headers={"Location": "https://example.test/"},
            json={"error": {"message": TEST_KEY}},
        )

    with OpenRouterClient(TEST_KEY, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(OpenRouterHTTPError) as caught:
            client.check_key()
    assert caught.value.status_code == status
    assert TEST_KEY not in str(caught.value)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [(httpx.ReadTimeout, OpenRouterTimeoutError), (httpx.ConnectError, OpenRouterNetworkError)],
)
def test_transport_errors_use_configured_timeout_and_hide_details(failure, expected):
    def handle(request):
        assert request.extensions["timeout"] == dict.fromkeys(
            ("connect", "read", "write", "pool"), 2.5
        )
        raise failure(TEST_KEY, request=request)

    with OpenRouterClient(TEST_KEY, timeout=2.5, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(expected) as caught:
            client.check_key()
    assert TEST_KEY not in str(caught.value)


@pytest.mark.parametrize("content", [b"<html>", b"[]", b'{"error": {}}', b'{"data": [{"name": "x"}]}'])
def test_invalid_catalog_response_is_reported(content):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=content))
    with OpenRouterClient(transport=transport) as client:
        with pytest.raises(OpenRouterResponseError):
            client.list_models()


def test_chat_reports_provider_failure_inside_successful_http_response():
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, json={"choices": [{"finish_reason": "error", "error": {"message": TEST_KEY}}]},
    ))
    with OpenRouterClient(TEST_KEY, transport=transport) as client:
        with pytest.raises(OpenRouterResponseError) as caught:
            client.chat_completion(
                model="test/model", messages=[{"role": "user", "content": "Hello"}],
                max_completion_tokens=64, allow_paid=True,
            )
    assert TEST_KEY not in str(caught.value)
