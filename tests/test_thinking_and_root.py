import json

import httpx
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.limiter import InMemoryTokenBucketLimiter
from app.main import app, get_limiter, get_router, get_telemetry
from app.router import ProviderConfig, ProviderRouter
from app.telemetry import GatewayTelemetry

AUTH_HEADERS = {"Authorization": "Bearer tg-dev-local"}


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _setup(
    router: ProviderRouter,
    *,
    tpm: int = 500,
    exporter: str = "memory",
) -> tuple[TestClient, GatewayTelemetry]:
    settings = Settings(
        gateway_api_keys="tg-dev-local",
        default_tpm_limit=tpm,
        enable_stub_fallback=False,
        otel_enabled=True,
        otel_exporter=exporter,
    )
    limiter = InMemoryTokenBucketLimiter(clock=FakeClock())
    telemetry = GatewayTelemetry(enabled=True, exporter=exporter)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_limiter] = lambda: limiter
    app.dependency_overrides[get_router] = lambda: router
    app.dependency_overrides[get_telemetry] = lambda: telemetry
    return TestClient(app), telemetry


def test_root_returns_service_metadata_and_version() -> None:
    router = ProviderRouter([], clock=FakeClock())
    client, telemetry = _setup(router)
    try:
        res = client.get("/")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["version"] == "0.5.0"
        assert body["endpoints"]["docs"] == "/docs"
        assert body["endpoints"]["chat_completions"] == "/v1/chat/completions"

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["version"] == "0.5.0"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_ollama_default_reasoning_effort_forwarded() -> None:
    captured: dict[str, dict] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured[req.url.host] = json.loads(req.content)
        if req.url.host == "groq.test":
            return httpx.Response(503, text="down")
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:4b",
                "choices": [{"message": {"role": "assistant", "content": "Short answer."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            },
        )

    providers = [
        ProviderConfig("groq", "https://groq.test/openai/v1", "sk-groq", "groq-m"),
        ProviderConfig(
            "ollama",
            "http://ollama.test/v1",
            "",
            "qwen3.5:4b",
            requires_auth=False,
            reasoning_effort="none",
        ),
    ]
    router = ProviderRouter(
        providers,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=FakeClock(),
    )
    client, telemetry = _setup(router)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64},
        )
        assert res.status_code == 200
        assert "reasoning_effort" not in captured["groq.test"]
        assert captured["ollama.test"]["reasoning_effort"] == "none"

        st = client.get("/v1/providers", headers=AUTH_HEADERS).json()["providers"]
        ollama = next(p for p in st if p["name"] == "ollama")
        assert ollama["reasoning_effort"] == "none"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_request_reasoning_effort_overrides_default_and_strips_history_reasoning() -> None:
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured.update(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:4b",
                "choices": [{"message": {"role": "assistant", "content": "Done."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
            },
        )

    providers = [
        ProviderConfig(
            "ollama",
            "http://ollama.test/v1",
            "",
            "qwen3.5:4b",
            requires_auth=False,
            reasoning_effort="none",
        ),
    ]
    router = ProviderRouter(
        providers,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=FakeClock(),
    )
    client, telemetry = _setup(router)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "reasoning_effort": "low",
                "messages": [
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "Reply", "reasoning": "old hidden thought"},
                    {"role": "user", "content": "Second"},
                ],
                "max_tokens": 64,
            },
        )
        assert res.status_code == 200
        assert captured["reasoning_effort"] == "low"
        assert "reasoning" not in captured["messages"][1]
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_upstream_reasoning_field_preserved_and_excluded_from_spans() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:4b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning": "PRIVATE_THOUGHT_123",
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 64, "total_tokens": 74},
            },
        )

    providers = [
        ProviderConfig("ollama", "http://ollama.test/v1", "", "qwen3.5:4b", requires_auth=False),
    ]
    router = ProviderRouter(
        providers,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=FakeClock(),
    )
    client, telemetry = _setup(router)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Think"}], "max_tokens": 64},
        )
        assert res.status_code == 200
        msg = res.json()["choices"][0]["message"]
        assert msg["content"] == ""
        assert msg["reasoning"] == "PRIVATE_THOUGHT_123"
        attrs_dump = str(dict(telemetry.get_finished_spans()[0].attributes or {}))
        assert "PRIVATE_THOUGHT_123" not in attrs_dump
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_upstream_reasoning_content_fallback_with_null_content() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:4b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "step by step",
                        },
                        "finish_reason": "length",
                    }
                ],
            },
        )

    providers = [
        ProviderConfig("ollama", "http://ollama.test/v1", "", "qwen3.5:4b", requires_auth=False),
    ]
    router = ProviderRouter(
        providers,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=FakeClock(),
    )
    client, telemetry = _setup(router)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Solve"}], "max_tokens": 64},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["choices"][0]["message"]["content"] == ""
        assert body["choices"][0]["message"]["reasoning"] == "step by step"
        assert body["usage"]["completion_tokens"] >= 1
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_invalid_reasoning_effort_rejected_without_spending_tokens() -> None:
    router = ProviderRouter([], clock=FakeClock())
    client, telemetry = _setup(router, tpm=500)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 64,
                "reasoning_effort": "ultra",
            },
        )
        assert res.status_code == 422
        bal = client.get("/v1/rate-limit", headers=AUTH_HEADERS).json()
        assert bal["remaining_tokens"] == 500
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()
