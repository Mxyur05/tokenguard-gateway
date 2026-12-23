import httpx
from fastapi.testclient import TestClient
from opentelemetry.trace import StatusCode

from app.config import Settings, get_settings
from app.limiter import InMemoryTokenBucketLimiter
from app.main import app, get_limiter, get_router, get_telemetry
from app.router import ProviderConfig, ProviderRouter
from app.telemetry import (
    ATTR_ATTEMPTS,
    ATTR_FALLBACK_ATTEMPTED,
    ATTR_INPUT_TOKENS,
    ATTR_OPERATION_DURATION,
    ATTR_OPERATION_NAME,
    ATTR_OUTCOME,
    ATTR_OUTPUT_TOKENS,
    ATTR_PROVIDER,
    ATTR_RATE_LIMIT_REJECTED,
    ATTR_RESPONSE_MODEL,
    GatewayTelemetry,
)

AUTH_HEADERS = {"Authorization": "Bearer tg-dev-local"}


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _providers() -> list[ProviderConfig]:
    return [
        ProviderConfig("groq", "https://groq.test/openai/v1", "sk-groq-secret", "groq-test-m"),
        ProviderConfig("gemini", "https://gemini.test/v1beta/openai", "sk-gem-secret", "gem-test-m"),
    ]


def _setup(
    router: ProviderRouter,
    *,
    tpm: int = 1000,
    otel_enabled: bool = True,
    exporter: str = "memory",
) -> tuple[TestClient, GatewayTelemetry]:
    settings = Settings(
        gateway_api_keys="tg-dev-local",
        default_tpm_limit=tpm,
        enable_stub_fallback=False,
        otel_enabled=otel_enabled,
        otel_exporter=exporter,
    )
    limiter = InMemoryTokenBucketLimiter(clock=FakeClock())
    telemetry = GatewayTelemetry(enabled=otel_enabled, exporter=exporter)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_limiter] = lambda: limiter
    app.dependency_overrides[get_router] = lambda: router
    app.dependency_overrides[get_telemetry] = lambda: telemetry
    return TestClient(app), telemetry


def test_telemetry_records_genai_attrs_and_trace_header() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "groq.test":
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={
                "model": "gem-test-m",
                "choices": [{"message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            },
        )

    router = ProviderRouter(_providers(), client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), clock=FakeClock())
    client, telemetry = _setup(router)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64},
        )
        assert res.status_code == 200
        trace_id = res.headers["X-Trace-Id"]
        assert len(trace_id) == 32

        spans = telemetry.get_finished_spans()
        assert len(spans) == 1
        span = spans[0]
        attrs = dict(span.attributes or {})
        assert span.status.status_code == StatusCode.OK
        assert attrs[ATTR_OPERATION_NAME] == "chat"
        assert attrs[ATTR_PROVIDER] == "gemini"
        assert attrs[ATTR_RESPONSE_MODEL] == "gem-test-m"
        assert attrs[ATTR_INPUT_TOKENS] == 11
        assert attrs[ATTR_OUTPUT_TOKENS] == 7
        assert attrs[ATTR_OPERATION_DURATION] >= 0
        assert attrs[ATTR_FALLBACK_ATTEMPTED] is True
        assert attrs[ATTR_ATTEMPTS] == "groq:429->gemini:200"
        assert attrs[ATTR_OUTCOME] == "ok"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_telemetry_excludes_raw_key_and_prompt_text() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "groq-test-m",
                "choices": [{"message": {"role": "assistant", "content": "PRIVATE_REPLY_XYZ"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            },
        )

    router = ProviderRouter(_providers(), client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), clock=FakeClock())
    client, telemetry = _setup(router)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "SECRET_PROMPT_ABC"}], "max_tokens": 32},
        )
        assert res.status_code == 200
        dump = str(dict(telemetry.get_finished_spans()[0].attributes or {}))
        assert "tg-dev-local" not in dump
        assert "SECRET_PROMPT_ABC" not in dump
        assert "PRIVATE_REPLY_XYZ" not in dump
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_telemetry_records_429_rate_limit_rejection() -> None:
    router = ProviderRouter(_providers(), clock=FakeClock())
    client, telemetry = _setup(router, tpm=50)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Too big"}], "max_tokens": 100},
        )
        assert res.status_code == 429
        assert len(res.headers["X-Trace-Id"]) == 32
        span = telemetry.get_finished_spans()[0]
        attrs = dict(span.attributes or {})
        assert span.status.status_code == StatusCode.ERROR
        assert attrs[ATTR_RATE_LIMIT_REJECTED] is True
        assert attrs[ATTR_OUTCOME] == "rate_limited"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_telemetry_records_503_upstream_unavailable() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    router = ProviderRouter(_providers(), client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), clock=FakeClock())
    client, telemetry = _setup(router)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32},
        )
        assert res.status_code == 503
        span = telemetry.get_finished_spans()[0]
        attrs = dict(span.attributes or {})
        assert span.status.status_code == StatusCode.ERROR
        assert attrs[ATTR_OUTCOME] == "upstream_unavailable"
        assert attrs[ATTR_ATTEMPTS] == "groq:503->gemini:503"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_telemetry_status_endpoint_and_disabled_mode() -> None:
    router = ProviderRouter(_providers(), clock=FakeClock())
    client, telemetry = _setup(router, otel_enabled=False, exporter="none")
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )
        assert res.status_code == 400
        assert "X-Trace-Id" not in res.headers
        assert telemetry.get_finished_spans() == []

        st = client.get("/v1/telemetry/status", headers=AUTH_HEADERS)
        assert st.status_code == 200
        assert st.json()["enabled"] is False
        assert st.json()["exporter"] == "disabled"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()
