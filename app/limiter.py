import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from app.config import Settings
from app.schemas import ChatMessage


# Atomic Redis Lua scripts using Redis server TIME so multiple workers share one clock.
LUA_RESERVE = """
if redis.replicate_commands then
  redis.replicate_commands()
end
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local requested = tonumber(ARGV[2])
local refill_per_ms = capacity / 60000.0

local t = redis.call('TIME')
local now_ms = (tonumber(t[1]) * 1000) + math.floor(tonumber(t[2]) / 1000)

local data = redis.call('HMGET', key, 'tokens', 'last_ms')
local tokens = tonumber(data[1])
local last_ms = tonumber(data[2])

if tokens == nil or last_ms == nil then
  tokens = capacity
  last_ms = now_ms
else
  local elapsed_ms = math.max(0, now_ms - last_ms)
  tokens = math.min(capacity, tokens + (elapsed_ms * refill_per_ms))
end

if requested > capacity then
  return {0, math.floor(tokens), 60, 1}
end

local ttl_sec = math.max(120, math.ceil((capacity / refill_per_ms) / 1000) + 60)

if tokens < requested then
  local deficit = requested - tokens
  local retry_sec = math.max(1, math.ceil((deficit / refill_per_ms) / 1000))
  redis.call('HSET', key, 'tokens', tostring(tokens), 'last_ms', tostring(now_ms))
  redis.call('EXPIRE', key, ttl_sec)
  return {0, math.floor(tokens), retry_sec, 0}
end

local new_tokens = tokens - requested
redis.call('HSET', key, 'tokens', tostring(new_tokens), 'last_ms', tostring(now_ms))
redis.call('EXPIRE', key, ttl_sec)
return {1, math.floor(new_tokens), 0, 0}
"""

LUA_SETTLE = """
if redis.replicate_commands then
  redis.replicate_commands()
end
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local delta = tonumber(ARGV[2])
local refill_per_ms = capacity / 60000.0

local t = redis.call('TIME')
local now_ms = (tonumber(t[1]) * 1000) + math.floor(tonumber(t[2]) / 1000)

local data = redis.call('HMGET', key, 'tokens', 'last_ms')
local tokens = tonumber(data[1])
local last_ms = tonumber(data[2])

if tokens == nil or last_ms == nil then
  tokens = capacity
else
  local elapsed_ms = math.max(0, now_ms - last_ms)
  tokens = math.min(capacity, tokens + (elapsed_ms * refill_per_ms))
end

local new_tokens = math.min(capacity, math.max(0, tokens + delta))
local ttl_sec = math.max(120, math.ceil((capacity / refill_per_ms) / 1000) + 60)
redis.call('HSET', key, 'tokens', tostring(new_tokens), 'last_ms', tostring(now_ms))
redis.call('EXPIRE', key, ttl_sec)
return math.floor(new_tokens)
"""

LUA_STATUS = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_per_ms = capacity / 60000.0

local t = redis.call('TIME')
local now_ms = (tonumber(t[1]) * 1000) + math.floor(tonumber(t[2]) / 1000)

local data = redis.call('HMGET', key, 'tokens', 'last_ms')
local tokens = tonumber(data[1])
local last_ms = tonumber(data[2])

if tokens == nil or last_ms == nil then
  return math.floor(capacity)
end

local elapsed_ms = math.max(0, now_ms - last_ms)
tokens = math.min(capacity, tokens + (elapsed_ms * refill_per_ms))
return math.floor(tokens)
"""


def estimate_input_tokens(messages: list[ChatMessage]) -> int:
    """Rough conservative token estimate (~4 chars/token + per-message framing)."""
    total_chars = sum(
        len(m.content) + len(m.role) + len(m.name or "") for m in messages
    )
    framing = len(messages) * 4 + 4
    return max(1, (total_chars + 3) // 4 + framing)


@dataclass
class Reservation:
    caller_id: str
    reserved_tokens: int
    remaining_tokens: float
    limit_tpm: int
    backend: str
    settled: bool = False


class RateLimitExceeded(Exception):
    def __init__(
        self,
        *,
        limit_tpm: int,
        remaining_tokens: float,
        requested_tokens: int,
        retry_after_sec: int,
        backend: str,
        exceeds_capacity: bool = False,
    ) -> None:
        self.limit_tpm = limit_tpm
        self.remaining_tokens = remaining_tokens
        self.requested_tokens = requested_tokens
        self.retry_after_sec = retry_after_sec
        self.backend = backend
        self.exceeds_capacity = exceeds_capacity
        if exceeds_capacity:
            msg = (
                f"Requested {requested_tokens} tokens exceeds bucket capacity "
                f"({limit_tpm} TPM). Lower max_tokens or shorten your prompt."
            )
        else:
            msg = (
                f"Rate limit exceeded: requested {requested_tokens} tokens, "
                f"{int(remaining_tokens)} remaining out of {limit_tpm} TPM. "
                f"Retry after {retry_after_sec}s."
            )
        super().__init__(msg)


class TokenBucketLimiter(Protocol):
    backend: str

    async def reserve(
        self, caller_id: str, requested_tokens: int, limit_tpm: int
    ) -> Reservation: ...

    async def settle(
        self, reservation: Reservation, actual_tokens_used: int
    ) -> int: ...

    async def status(self, caller_id: str, limit_tpm: int) -> dict[str, int | str]: ...


class InMemoryTokenBucketLimiter:
    """Single-process reserve-and-refund token bucket for local dev and tests."""

    backend = "memory"

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = asyncio.Lock()
        self._buckets: dict[str, dict[str, float]] = {}

    def _refill(
        self, caller_id: str, capacity: int, now: float
    ) -> tuple[float, float]:
        refill_rate = capacity / 60.0
        bucket = self._buckets.get(caller_id)
        if bucket is None:
            return float(capacity), refill_rate
        elapsed = max(0.0, now - bucket["last_ts"])
        tokens = min(float(capacity), bucket["tokens"] + elapsed * refill_rate)
        return tokens, refill_rate

    async def reserve(
        self, caller_id: str, requested_tokens: int, limit_tpm: int
    ) -> Reservation:
        requested = max(1, int(requested_tokens))
        capacity = max(1, int(limit_tpm))

        async with self._lock:
            now = self._clock()
            tokens, refill_rate = self._refill(caller_id, capacity, now)

            if requested > capacity:
                raise RateLimitExceeded(
                    limit_tpm=capacity,
                    remaining_tokens=tokens,
                    requested_tokens=requested,
                    retry_after_sec=60,
                    backend=self.backend,
                    exceeds_capacity=True,
                )

            if tokens < requested:
                deficit = requested - tokens
                retry_after = max(1, math.ceil(deficit / refill_rate))
                self._buckets[caller_id] = {"tokens": tokens, "last_ts": now}
                raise RateLimitExceeded(
                    limit_tpm=capacity,
                    remaining_tokens=tokens,
                    requested_tokens=requested,
                    retry_after_sec=retry_after,
                    backend=self.backend,
                )

            new_tokens = tokens - requested
            self._buckets[caller_id] = {"tokens": new_tokens, "last_ts": now}
            return Reservation(
                caller_id=caller_id,
                reserved_tokens=requested,
                remaining_tokens=new_tokens,
                limit_tpm=capacity,
                backend=self.backend,
            )

    async def settle(self, reservation: Reservation, actual_tokens_used: int) -> int:
        if reservation.settled:
            return int(reservation.remaining_tokens)
        reservation.settled = True

        actual = max(0, int(actual_tokens_used))
        delta = reservation.reserved_tokens - actual

        async with self._lock:
            now = self._clock()
            tokens, _ = self._refill(reservation.caller_id, reservation.limit_tpm, now)
            new_tokens = min(float(reservation.limit_tpm), max(0.0, tokens + delta))
            self._buckets[reservation.caller_id] = {"tokens": new_tokens, "last_ts": now}
            reservation.remaining_tokens = new_tokens
            return int(new_tokens)

    async def status(self, caller_id: str, limit_tpm: int) -> dict[str, int | str]:
        capacity = max(1, int(limit_tpm))
        async with self._lock:
            now = self._clock()
            tokens, _ = self._refill(caller_id, capacity, now)
            return {
                "caller_id": caller_id,
                "limit_tpm": capacity,
                "remaining_tokens": int(tokens),
                "backend": self.backend,
            }


class RedisTokenBucketLimiter:
    """Distributed atomic reserve-and-refund token bucket backed by Redis Lua."""

    backend = "redis"

    def __init__(self, redis_url: str, client: Any = None) -> None:
        self._redis_url = redis_url
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            import redis.asyncio as redis_async

            self._client = redis_async.from_url(self._redis_url, decode_responses=True)
        return self._client

    @staticmethod
    def _bucket_key(caller_id: str) -> str:
        return f"tg:bucket:{caller_id}"

    async def reserve(
        self, caller_id: str, requested_tokens: int, limit_tpm: int
    ) -> Reservation:
        requested = max(1, int(requested_tokens))
        capacity = max(1, int(limit_tpm))
        key = self._bucket_key(caller_id)

        result = await self._get_client().eval(
            LUA_RESERVE, 1, key, str(capacity), str(requested)
        )
        allowed, remaining, retry_after, exceeds_cap = (int(x) for x in result)
        if not allowed:
            raise RateLimitExceeded(
                limit_tpm=capacity,
                remaining_tokens=float(remaining),
                requested_tokens=requested,
                retry_after_sec=max(1, retry_after),
                backend=self.backend,
                exceeds_capacity=bool(exceeds_cap),
            )

        return Reservation(
            caller_id=caller_id,
            reserved_tokens=requested,
            remaining_tokens=float(remaining),
            limit_tpm=capacity,
            backend=self.backend,
        )

    async def settle(self, reservation: Reservation, actual_tokens_used: int) -> int:
        if reservation.settled:
            return int(reservation.remaining_tokens)
        reservation.settled = True

        actual = max(0, int(actual_tokens_used))
        delta = reservation.reserved_tokens - actual
        key = self._bucket_key(reservation.caller_id)

        remaining = await self._get_client().eval(
            LUA_SETTLE, 1, key, str(reservation.limit_tpm), str(delta)
        )
        new_tokens = int(remaining)
        reservation.remaining_tokens = float(new_tokens)
        return new_tokens

    async def status(self, caller_id: str, limit_tpm: int) -> dict[str, int | str]:
        capacity = max(1, int(limit_tpm))
        key = self._bucket_key(caller_id)
        remaining = await self._get_client().eval(LUA_STATUS, 1, key, str(capacity))
        return {
            "caller_id": caller_id,
            "limit_tpm": capacity,
            "remaining_tokens": int(remaining),
            "backend": self.backend,
        }

    async def close(self) -> None:
        if self._client is not None and hasattr(self._client, "aclose"):
            await self._client.aclose()


def create_limiter(settings: Settings) -> TokenBucketLimiter:
    if settings.limiter_backend == "redis":
        return RedisTokenBucketLimiter(redis_url=settings.redis_url)
    return InMemoryTokenBucketLimiter()
