import httpx
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.limiter import InMemoryTokenBucketLimiter
from app.main import app, get_limiter, get_router
from app.router import ProviderConfig, ProviderRouter

AUTH_HEADERS = {"Authorization": "Bearer tg-dev-local"}


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_providers() -> list[ProviderConfig]:
    return [
        ProviderConfig(
            name="groq",
            base_url="https://groq.test/openai/v1",
            api_key="sk-groq-secret",
            model="test-groq-model",
        ),
        ProviderConfig(
            name="gemini",
            base_url="https://gemini.test/v1beta/openai",
            api_key="sk-gemini-secret",
            model="test-gemini-model",
        ),
    ]


def _ok_json(model: str, content: str, prompt: int = 10, completion: int = 5) -> dict:
    return {
        "id": "chatcmpl-mock-1",
        "object": "chat.completion",
        "created": 1766400000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def _with_overrides(router: ProviderRouter, tpm: int = 1000) -> TestClient:
    settings = Settings(gateway_api_keys="tg-dev-local", default_tpm_limit=tpm, enable_stub_fallback=False)
    limiter = InMemoryTokenBucketLimiter(clock=FakeClock())
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_limiter] = lambda: limiter
    app.dependency_overrides[get_router] = lambda: router
    return TestClient(app)


def test_429_triggers_cooldown_and_failover() -> None:
    calls: list[str] = []
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "groq.test":
            return httpx.Response(429, headers={"Retry-After": "45"}, text="rate limited")
        return httpx.Response(200, json=_ok_json("test-gemini-model", "Hi from Gemini"))

    client_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = ProviderRouter(_make_providers(), cooldown_sec=30, client=client_http, clock=clock)
    try:
        client = _with_overrides(router)
        r1 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Gateway-Provider"] == "gemini"
        assert r1.headers["X-Fallback-Attempted"] == "true"
        assert r1.headers["X-Gateway-Attempts"] == "groq:429->gemini:200"
        assert calls == ["groq.test", "gemini.test"]

        # Second call skips Groq immediately due to 45s cooldown.
        r2 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Again"}], "max_tokens": 64},
        )
        assert r2.status_code == 200
        assert r2.headers["X-Gateway-Attempts"] == "groq:cooldown->gemini:200"
        assert calls == ["groq.test", "gemini.test", "gemini.test"]

        # After cooldown expires, Groq is tried again.
        clock.advance(45.0)
        r3 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Retry"}], "max_tokens": 64},
        )
        assert r3.status_code == 200
        assert calls == ["groq.test", "gemini.test", "gemini.test", "groq.test", "gemini.test"]
    finally:
        app.dependency_overrides.clear()


def test_timeout_fails_over_to_backup() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "groq.test":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=_ok_json("test-gemini-model", "Backup reply"))

    router = ProviderRouter(
        _make_providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=FakeClock(),
    )
    try:
        client = _with_overrides(router)
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64},
        )
        assert res.status_code == 200
        assert res.headers["X-Gateway-Attempts"] == "groq:timeout->gemini:200"
        assert res.json()["choices"][0]["message"]["content"] == "Backup reply"
    finally:
        app.dependency_overrides.clear()


def test_400_does_not_cooldown_provider_and_refunds_tokens() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad prompt")

    router = ProviderRouter(
        _make_providers(),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=FakeClock(),
    )
    try:
        client = _with_overrides(router, tpm=500)
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64},
        )
        assert res.status_code == 400
        assert router.status()[0]["in_cooldown"] is False

        st = client.get("/v1/rate-limit", headers=AUTH_HEADERS)
        assert st.json()["remaining_tokens"] == 500
    finally:
        app.dependency_overrides.clear()


def test_all_providers_failed_returns_503_with_full_refund() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    router = ProviderRouter(
        _make_providers(),
        cooldown_sec=25,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=FakeClock(),
    )
    try:
        client = _with_overrides(router, tpm=500)
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64},
        )
        assert res.status_code == 503
        assert int(res.headers["Retry-After"]) == 25
        assert res.headers["X-Gateway-Attempts"] == "groq:503->gemini:503"

        st = client.get("/v1/rate-limit", headers=AUTH_HEADERS)
        assert st.json()["remaining_tokens"] == 500
    finally:
        app.dependency_overrides.clear()


def test_providers_endpoint_hides_api_keys() -> None:
    router = ProviderRouter(_make_providers(), clock=FakeClock())
    try:
        client = _with_overrides(router)
        res = client.get("/v1/providers", headers=AUTH_HEADERS)
        assert res.status_code == 200
        assert "sk-groq-secret" not in res.text
        assert "sk-gemini-secret" not in res.text
        names = [p["name"] for p in res.json()["providers"]]
        assert names == ["groq", "gemini"]
    finally:
        app.dependency_overrides.clear()


def test_no_providers_without_stub_returns_503_and_refunds() -> None:
    empty_router = ProviderRouter([], clock=FakeClock())
    try:
        client = _with_overrides(empty_router, tpm=500)
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64},
        )
        assert res.status_code == 503
        assert res.json()["detail"]["error"]["type"] == "no_providers_configured"

        st = client.get("/v1/rate-limit", headers=AUTH_HEADERS)
        assert st.json()["remaining_tokens"] == 500
    finally:
        app.dependency_overrides.clear()
