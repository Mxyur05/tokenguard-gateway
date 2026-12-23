import hashlib
import hmac
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status

from app.config import Settings, get_settings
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
        "token-bucket rate limiting, failover routing, and OpenTelemetry tracing."
    ),
    version="0.1.0",
)


def verify_api_key(
    authorization: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> str:
    if not settings.require_auth:
        return "anonymous"

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = authorization.removeprefix("Bearer ").strip()
    token_bytes = token.encode("utf-8")
    if not token or not any(
        hmac.compare_digest(token_bytes, valid.encode("utf-8"))
        for valid in settings.allowed_keys
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid gateway API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Return a hashed caller ID so raw API keys never leak into headers or logs.
    return hashlib.sha256(token_bytes).hexdigest()[:12]


@app.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    payload: ChatCompletionRequest,
    response: Response,
    caller_id: str = Depends(verify_api_key),
) -> ChatCompletionResponse:
    if payload.stream:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Streaming (stream=true) is not supported yet.",
        )

    # Update 1 stub: replaced by reserve-and-refund limiter + real provider routing next.
    last_user_msg = next(
        (m.content for m in reversed(payload.messages) if m.role == "user"),
        payload.messages[-1].content,
    )
    reply_text = (
        f"[stub] TokenGuard received your request for model='{payload.model}': "
        f"{last_user_msg[:120]}"
    )
    prompt_tokens = max(1, sum(len(m.content) for m in payload.messages) // 4)
    completion_tokens = max(1, len(reply_text) // 4)

    response.headers["X-Gateway-Provider"] = "stub"
    response.headers["X-Gateway-Model"] = payload.model
    response.headers["X-Gateway-Caller"] = caller_id
    response.headers["X-Fallback-Attempted"] = "false"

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
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
