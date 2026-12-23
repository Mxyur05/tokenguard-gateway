import hashlib

import httpx
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.limiter import InMemoryTokenBucketLimiter
from app.main import app, get_limiter, get_router, get_telemetry
from app.router import ProviderConfig, ProviderRouter
from app.telemetry import ATTR_OUTCOME, GatewayTelemetry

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


def _ok_json(model: str, content: str = "OK", prompt: int = 8, completion: int = 4) -> dict:
    return {
        "model": model,
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def _setup(
    router: ProviderRouter,
    *,
    clock: FakeClock,
    require_auth: bool = True,
    gateway_api_keys: str = "tg-dev-local",
    default_tpm: int = 500,
    key_tpm_limits: str = "",
    otel_enabled: bool = True,
    exporter: str = "memory",
) -> tuple[TestClient, GatewayTelemetry]:
    settings = Settings(
        require_auth=require_auth,
        gateway_api_keys=gateway_api_keys,
        default_tpm_limit=default_tpm,
        key_tpm_limits=key_tpm_limits,
        enable_stub_fallback=False,
        otel_enabled=otel_enabled,
        otel_exporter=exporter,
    )
    limiter = InMemoryTokenBucketLimiter(clock=clock)
    telemetry = GatewayTelemetry(enabled=otel_enabled, exporter=exporter)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_limiter] = lambda: limiter
    app.dependency_overrides[get_router] = lambda: router
    app.dependency_overrides[get_telemetry] = lambda: telemetry
    return TestClient(app), telemetry


def test_per_key_tpm_limits_and_bucket_isolation() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_json("groq-test-m"))

    clock = FakeClock()
    router = ProviderRouter(
        _providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(
        router,
        clock=clock,
        gateway_api_keys="tg-small,tg-large",
        key_tpm_limits="tg-small:120,tg-large:2000",
    )
    try:
        small = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tg-small"},
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 150},
        )
        assert small.status_code == 429
        assert small.headers["X-RateLimit-Limit-Tokens"] == "120"

        large = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tg-large"},
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 150},
        )
        assert large.status_code == 200
        assert large.headers["X-RateLimit-Limit-Tokens"] == "2000"
        expected_caller = hashlib.sha256(b"tg-large").hexdigest()[:12]
        assert large.headers["X-Gateway-Caller"] == expected_caller
        assert "tg-large" not in large.headers["X-Gateway-Caller"]
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_preferred_model_routing_and_fallback() -> None:
    state = {"gemini_fail": False}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "gemini.test":
            if state["gemini_fail"]:
                return httpx.Response(503, text="gemini down")
            return httpx.Response(200, json=_ok_json("gem-test-m"))
        return httpx.Response(200, json=_ok_json("groq-test-m"))

    clock = FakeClock()
    router = ProviderRouter(
        _providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(router, clock=clock)
    try:
        direct = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "gemini", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32},
        )
        assert direct.status_code == 200
        assert direct.headers["X-Gateway-Provider"] == "gemini"
        assert direct.headers["X-Fallback-Attempted"] == "false"
        assert direct.headers["X-Gateway-Attempts"] == "gemini:200"

        state["gemini_fail"] = True
        fb = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "gem-test-m", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32},
        )
        assert fb.status_code == 200
        assert fb.headers["X-Gateway-Provider"] == "groq"
        assert fb.headers["X-Fallback-Attempted"] == "true"
        assert fb.headers["X-Gateway-Attempts"] == "gemini:503->groq:200"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_malformed_upstream_payload_triggers_cooldown_and_failover() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "groq.test":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(200, json=_ok_json("gem-test-m"))

    clock = FakeClock()
    router = ProviderRouter(
        _providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(router, clock=clock)
    try:
        first = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32},
        )
        assert first.status_code == 200
        assert first.headers["X-Gateway-Attempts"] == "groq:bad_payload->gemini:200"

        second = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Again"}], "max_tokens": 32},
        )
        assert second.status_code == 200
        assert second.headers["X-Gateway-Attempts"] == "groq:cooldown->gemini:200"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_retry_after_header_controls_cooldown_and_recovery() -> None:
    calls = {"groq": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "groq.test":
            calls["groq"] += 1
            if calls["groq"] == 1:
                return httpx.Response(429, headers={"Retry-After": "12"}, text="slow down")
            return httpx.Response(200, json=_ok_json("groq-test-m"))
        return httpx.Response(200, json=_ok_json("gem-test-m"))

    clock = FakeClock(start=10.0)
    router = ProviderRouter(
        _providers(),
        cooldown_sec=30,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(router, clock=clock, default_tpm=2000)
    try:
        r1 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "One"}], "max_tokens": 32},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Gateway-Attempts"] == "groq:429->gemini:200"

        providers = client.get("/v1/providers", headers=AUTH_HEADERS).json()["providers"]
        groq_status = next(p for p in providers if p["name"] == "groq")
        assert groq_status["in_cooldown"] is True
        assert groq_status["cooldown_remaining_sec"] == 12

        clock.now = 21.0
        r2 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Two"}], "max_tokens": 32},
        )
        assert r2.status_code == 200
        assert r2.headers["X-Gateway-Attempts"] == "groq:cooldown->gemini:200"

        clock.now = 22.5
        r3 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Three"}], "max_tokens": 32},
        )
        assert r3.status_code == 200
        assert r3.headers["X-Gateway-Attempts"] == "groq:200"
        assert r3.headers["X-Fallback-Attempted"] == "false"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_network_error_fails_over_and_cools_down() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "groq.test":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json=_ok_json("gem-test-m"))

    clock = FakeClock()
    router = ProviderRouter(
        _providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(router, clock=clock)
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32},
        )
        assert res.status_code == 200
        assert res.headers["X-Gateway-Attempts"] == "groq:network_error->gemini:200"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_upstream_422_returns_422_refunds_tokens_and_traces() -> None:
    state = {"fail_422": True}

    def handler(_: httpx.Request) -> httpx.Response:
        if state["fail_422"]:
            return httpx.Response(422, text="invalid parameter")
        return httpx.Response(200, json=_ok_json("groq-test-m", prompt=8, completion=4))

    clock = FakeClock()
    router = ProviderRouter(
        _providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(router, clock=clock, default_tpm=500)
    try:
        err = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Bad"}], "max_tokens": 32},
        )
        assert err.status_code == 422
        assert err.headers["X-Gateway-Attempts"] == "groq:422"
        assert len(err.headers["X-Trace-Id"]) == 32
        attrs = dict(telemetry.get_finished_spans()[0].attributes or {})
        assert attrs[ATTR_OUTCOME] == "client_error"

        providers = client.get("/v1/providers", headers=AUTH_HEADERS).json()["providers"]
        groq_status = next(p for p in providers if p["name"] == "groq")
        assert groq_status["in_cooldown"] is False

        state["fail_422"] = False
        ok = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Good"}], "max_tokens": 32},
        )
        assert ok.status_code == 200
        assert ok.headers["X-RateLimit-Remaining-Tokens"] == "488"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_require_auth_false_allows_anonymous_caller() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_json("groq-test-m"))

    clock = FakeClock()
    router = ProviderRouter(
        _providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(router, clock=clock, require_auth=False)
    try:
        res = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Anon"}], "max_tokens": 32},
        )
        assert res.status_code == 200
        assert res.headers["X-Gateway-Caller"] == "anonymous"
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()


def test_telemetry_status_memory_mode_returns_recent_spans_safely() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_json("groq-test-m", content="PRIVATE_OUT_77"))

    clock = FakeClock()
    router = ProviderRouter(
        _providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=clock,
    )
    client, telemetry = _setup(router, clock=clock, exporter="memory")
    try:
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "SECRET_BODY_99"}], "max_tokens": 32},
        )
        assert res.status_code == 200

        st = client.get("/v1/telemetry/status", headers=AUTH_HEADERS)
        assert st.status_code == 200
        data = st.json()
        assert data["enabled"] is True
        assert data["exporter"] == "memory"
        assert len(data["recent_spans"]) == 1
        assert data["recent_spans"][0]["trace_id"] == res.headers["X-Trace-Id"]
        dump = str(data["recent_spans"])
        assert "tg-dev-local" not in dump
        assert "SECRET_BODY_99" not in dump
        assert "PRIVATE_OUT_77" not in dump
    finally:
        telemetry.shutdown()
        app.dependency_overrides.clear()
