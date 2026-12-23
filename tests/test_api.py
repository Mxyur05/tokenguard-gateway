from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
AUTH_HEADERS = {"Authorization": "Bearer tg-dev-local"}


def test_health_returns_ok() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["service"] == "tokenguard-gateway"


def test_chat_completions_requires_bearer_token() -> None:
    res = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert res.status_code == 401


def test_chat_completions_rejects_invalid_key() -> None:
    res = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer wrong-key"},
        json={"messages": [{"role": "user", "content": "Hello"}]},
    )
    assert res.status_code == 401


def test_chat_completions_stub_succeeds() -> None:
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


def test_chat_completions_rejects_streaming() -> None:
    res = client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
    )
    assert res.status_code == 400
