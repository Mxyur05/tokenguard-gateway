import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.limiter import (
    LUA_RESERVE,
    LUA_SETTLE,
    LUA_STATUS,
    InMemoryTokenBucketLimiter,
    RateLimitExceeded,
    RedisTokenBucketLimiter,
)
from app.main import app, get_limiter

AUTH_HEADERS = {"Authorization": "Bearer tg-dev-local"}


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeAsyncRedis:
    """Minimal stub verifying the RedisTokenBucketLimiter Python wrapper contract.

    Note: This does not execute Lua inside a real Redis server.
    """

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[Any, ...]] = []

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        self.calls.append((script, numkeys, args))
        return self.responses.pop(0)


def test_reserve_and_refund_returns_unused_tokens() -> None:
    clock = FakeClock()
    limiter = InMemoryTokenBucketLimiter(clock=clock)

    res = asyncio.run(limiter.reserve("caller-a", 600, 1000))
    assert res.remaining_tokens == 400

    remaining = asyncio.run(limiter.settle(res, actual_tokens_used=120))
    assert remaining == 880


def test_settle_is_idempotent() -> None:
    clock = FakeClock()
    limiter = InMemoryTokenBucketLimiter(clock=clock)

    res = asyncio.run(limiter.reserve("caller-b", 600, 1000))
    first = asyncio.run(limiter.settle(res, actual_tokens_used=100))
    second = asyncio.run(limiter.settle(res, actual_tokens_used=0))
    assert first == 900
    assert second == 900


def test_full_refund_on_upstream_failure() -> None:
    clock = FakeClock()
    limiter = InMemoryTokenBucketLimiter(clock=clock)

    res = asyncio.run(limiter.reserve("caller-c", 600, 1000))
    remaining = asyncio.run(limiter.settle(res, actual_tokens_used=0))
    assert remaining == 1000


def test_overage_deducts_extra_and_clamps_at_zero() -> None:
    clock = FakeClock()
    limiter = InMemoryTokenBucketLimiter(clock=clock)

    res1 = asyncio.run(limiter.reserve("caller-d", 100, 500))
    assert asyncio.run(limiter.settle(res1, actual_tokens_used=250)) == 250

    res2 = asyncio.run(limiter.reserve("caller-d", 200, 500))
    assert asyncio.run(limiter.settle(res2, actual_tokens_used=900)) == 0


def test_rate_limit_exceeded_retry_after_and_refill() -> None:
    clock = FakeClock()
    limiter = InMemoryTokenBucketLimiter(clock=clock)

    asyncio.run(limiter.reserve("caller-e", 90, 100))

    with pytest.raises(RateLimitExceeded) as exc_info:
        asyncio.run(limiter.reserve("caller-e", 50, 100))

    exc = exc_info.value
    assert exc.exceeds_capacity is False
    assert exc.retry_after_sec == 24

    clock.advance(24.0)
    res = asyncio.run(limiter.reserve("caller-e", 50, 100))
    assert int(res.remaining_tokens) == 0


def test_request_exceeding_capacity_is_rejected() -> None:
    limiter = InMemoryTokenBucketLimiter(clock=FakeClock())
    with pytest.raises(RateLimitExceeded) as exc_info:
        asyncio.run(limiter.reserve("caller-f", 150, 100))
    assert exc_info.value.exceeds_capacity is True
    assert exc_info.value.retry_after_sec == 60


def test_redis_limiter_wrapper_contract() -> None:
    fake_redis = FakeAsyncRedis(
        responses=[
            [1, 400, 0, 0],   # reserve allowed
            880,              # settle delta=+480
            [0, 10, 24, 0],   # reserve denied (429)
            [0, 10, 60, 1],   # exceeds capacity
            420,              # status
        ]
    )
    limiter = RedisTokenBucketLimiter(redis_url="redis://unused", client=fake_redis)

    res = asyncio.run(limiter.reserve("hash123", 600, 1000))
    assert res.backend == "redis"
    assert fake_redis.calls[0] == (LUA_RESERVE, 1, ("tg:bucket:hash123", "1000", "600"))

    remaining = asyncio.run(limiter.settle(res, actual_tokens_used=120))
    assert remaining == 880
    assert fake_redis.calls[1] == (LUA_SETTLE, 1, ("tg:bucket:hash123", "1000", "480"))

    with pytest.raises(RateLimitExceeded) as deny_exc:
        asyncio.run(limiter.reserve("hash123", 500, 1000))
    assert deny_exc.value.retry_after_sec == 24
    assert deny_exc.value.exceeds_capacity is False

    with pytest.raises(RateLimitExceeded) as cap_exc:
        asyncio.run(limiter.reserve("hash123", 1500, 1000))
    assert cap_exc.value.exceeds_capacity is True

    st = asyncio.run(limiter.status("hash123", 1000))
    assert st["remaining_tokens"] == 420
    assert fake_redis.calls[4] == (LUA_STATUS, 1, ("tg:bucket:hash123", "1000"))


def test_api_refunds_and_enforces_429_retry_after() -> None:
    tight_settings = Settings(default_tpm_limit=600, gateway_api_keys="tg-dev-local", enable_stub_fallback=True)
    tight_limiter = InMemoryTokenBucketLimiter(clock=FakeClock())
    app.dependency_overrides[get_settings] = lambda: tight_settings
    app.dependency_overrides[get_limiter] = lambda: tight_limiter
    try:
        client = TestClient(app)

        r1 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 512},
        )
        assert r1.status_code == 200
        remaining_after_first = int(r1.headers["X-RateLimit-Remaining-Tokens"])
        assert r1.headers["X-RateLimit-Limit-Tokens"] == "600"
        assert r1.headers["X-RateLimit-Backend"] == "memory"
        # Unused tokens from max_tokens=512 were refunded back into the bucket.
        assert 500 < remaining_after_first < 600

        st = client.get("/v1/rate-limit", headers=AUTH_HEADERS)
        assert st.status_code == 200
        assert st.json()["remaining_tokens"] == remaining_after_first

        r2 = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 580},
        )
        assert r2.status_code == 429
        assert int(r2.headers["Retry-After"]) >= 1
        assert r2.json()["detail"]["error"]["type"] == "rate_limit_exceeded"
    finally:
        app.dependency_overrides.clear()


def test_api_stream_rejection_does_not_spend_tokens() -> None:
    tight_settings = Settings(default_tpm_limit=600, gateway_api_keys="tg-dev-local", enable_stub_fallback=True)
    tight_limiter = InMemoryTokenBucketLimiter(clock=FakeClock())
    app.dependency_overrides[get_settings] = lambda: tight_settings
    app.dependency_overrides[get_limiter] = lambda: tight_limiter
    try:
        client = TestClient(app)

        res = client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello"}], "stream": True},
        )
        assert res.status_code == 400

        st = client.get("/v1/rate-limit", headers=AUTH_HEADERS)
        assert st.status_code == 200
        assert st.json()["remaining_tokens"] == 600
    finally:
        app.dependency_overrides.clear()
