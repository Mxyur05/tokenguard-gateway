import hashlib
import hmac
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status

from app.config import Settings, get_settings
from app.limiter import (
    RateLimitExceeded,
    TokenBucketLimiter,
    create_limiter,
    estimate_input_tokens,
)
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)

app = FastAPI(
    title="TokenGuard Gateway",
    description=(
        "OpenAI-compatible LLM gateway with virtual API key auth, "
        "reserve-and-refund token-bucket rate limiting, failover routing, "
        "and OpenTelemetry tracing."
    ),
    version="0.2.0",
)

_limiter_instance: Optional[TokenBucketLimiter] = None
_limiter_backend_key: Optional[tuple[str, str]] = None


@dataclass(frozen=True)
class CallerContext:
    caller_id: str
    tpm_limit: int


def get_limiter(settings: Settings = Depends(get_settings)) -> TokenBucketLimiter:
    global _limiter_instance, _limiter_backend_key
    key = (settings.limiter_backend, settings.redis_url)
    if _limiter_instance is None or _limiter_backend_key != key:
        _limiter_instance = create_limiter(settings)
        _limiter_backend_key = key
    return _limiter_instance


def verify_api_key(
    authorization: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> CallerContext:
    if not settings.require_auth:
        return CallerContext(caller_id="anonymous", tpm_limit=settings.default_tpm_limit)

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = authorization.removeprefix("Bearer ").strip()
    token_bytes = token.encode("utf-8")
    matched_key: Optional[str] = None
    for valid in settings.allowed_keys:
        if token and hmac.compare_digest(token_bytes, valid.encode("utf-8")):
            matched_key = valid

    if matched_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid gateway API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Hash caller ID so raw API keys never leak into headers, logs, or Redis keys.
    caller_id = hashlib.sha256(token_bytes).hexdigest()[:12]
    return CallerContext(
        caller_id=caller_id,
        tpm_limit=settings.tpm_limit_for_key(matched_key),
    )


@app.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "limiter_backend": settings.limiter_backend,
    }


@app.get("/v1/rate-limit")
async def rate_limit_status(
    caller: CallerContext = Depends(verify_api_key),
    limiter: TokenBucketLimiter = Depends(get_limiter),
) -> dict[str, int | str]:
    return await limiter.status(caller.caller_id, caller.tpm_limit)


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    payload: ChatCompletionRequest,
    response: Response,
    caller: CallerContext = Depends(verify_api_key),
    limiter: TokenBucketLimiter = Depends(get_limiter),
) -> ChatCompletionResponse:
    if payload.stream:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Streaming (stream=true) is not supported yet.",
        )

    estimated_input = estimate_input_tokens(payload.messages)
    reserved_tokens = estimated_input + payload.max_tokens

    try:
        reservation = await limiter.reserve(
            caller_id=caller.caller_id,
            requested_tokens=reserved_tokens,
            limit_tpm=caller.tpm_limit,
        )
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": {
                    "type": "rate_limit_exceeded",
                    "message": str(exc),
                    "limit_tpm": exc.limit_tpm,
                    "remaining_tokens": int(exc.remaining_tokens),
                    "requested_tokens": exc.requested_tokens,
                    "retry_after_sec": exc.retry_after_sec,
                }
            },
            headers={
                "Retry-After": str(exc.retry_after_sec),
                "X-RateLimit-Limit-Tokens": str(exc.limit_tpm),
                "X-RateLimit-Remaining-Tokens": str(int(exc.remaining_tokens)),
                "X-RateLimit-Backend": exc.backend,
            },
        ) from exc

    try:
        # Update 2 still uses the stub responder; Update 3 swaps in Groq -> Gemini -> Ollama.
        last_user_msg = next(
            (m.content for m in reversed(payload.messages) if m.role == "user"),
            payload.messages[-1].content,
        )
        reply_text = (
            f"[stub] TokenGuard received your request for model='{payload.model}': "
            f"{last_user_msg[:120]}"
        )
        prompt_tokens = estimated_input
        completion_tokens = max(1, (len(reply_text) + 3) // 4)
        total_tokens = prompt_tokens + completion_tokens
        remaining_after = await limiter.settle(reservation, total_tokens)
    except Exception:
        await limiter.settle(reservation, 0)
        raise

    response.headers["X-Gateway-Provider"] = "stub"
    response.headers["X-Gateway-Model"] = payload.model
    response.headers["X-Gateway-Caller"] = caller.caller_id
    response.headers["X-Fallback-Attempted"] = "false"
    response.headers["X-RateLimit-Limit-Tokens"] = str(caller.tpm_limit)
    response.headers["X-RateLimit-Remaining-Tokens"] = str(remaining_after)
    response.headers["X-RateLimit-Backend"] = reservation.backend

    return ChatCompletionResponse(
        model=payload.model,
        choices=[
            ChatCompletionChoice(
                message=ChatMessage(role="assistant", content=reply_text),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )
