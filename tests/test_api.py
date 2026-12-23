from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app, get_router
from app.router import ProviderRouter

AUTH_HEADERS = {"Authorization": "Bearer tg-dev-local"}


def test_health_returns_ok() -> None:
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["service"] == "tokenguard-gateway"


def test_chat_completions_requires_bearer_token() -> None:
    client = TestClient(app)
    res = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert res.status_code == 401


def test_chat_completions_rejects_invalid_key() -> None:
    client = TestClient(app)
    res = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer wrong-key"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert res.status_code == 401


def test_chat_completions_stub_succeeds() -> None:
    settings = Settings(gateway_api_keys="tg-dev-local", enable_stub_fallback=True)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_router] = lambda: ProviderRouter([])
    try:
        client = TestClient(app)
        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Ping from pytest"}],
            },
        )
        assert res.status_code == 200
        assert res.headers["X-Gateway-Provider"] == "stub"
        assert res.headers["X-Fallback-Attempted"] == "false"
        body = res.json()
        assert body["object"] == "chat.completion"
        assert len(body["choices"]) == 1
        assert "Ping from pytest" in body["choices"][0]["message"]["content"]
        assert body["usage"]["total_tokens"] == (
            body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
        )
    finally:
        app.dependency_overrides.clear()


def test_chat_completions_rejects_streaming() -> None:
    client = TestClient(app)
    res = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
    )
    assert res.status_code == 400
