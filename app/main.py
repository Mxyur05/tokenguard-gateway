import hashlib
import hmac
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status

from app.config import Settings, get_settings
from app.limiter import (
    RateLimitExceeded,
    TokenBucketLimiter,
    create_limiter,
    estimate_input_tokens,
)
from app.router import (
    AllProvidersFailedError,
    ProviderRouter,
    UpstreamClientError,
    build_providers_from_settings,
)
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)
from app.telemetry import (
    ATTR_ATTEMPTS,
    ATTR_FALLBACK_ATTEMPTED,
    ATTR_INPUT_TOKENS,
    ATTR_OUTCOME,
    ATTR_OUTPUT_TOKENS,
    ATTR_PROVIDER,
    ATTR_RATE_LIMIT_BACKEND,
    ATTR_RATE_LIMIT_LIMIT_TPM,
    ATTR_RATE_LIMIT_REJECTED,
    ATTR_RATE_LIMIT_REMAINING,
    ATTR_RATE_LIMIT_RESERVED,
    ATTR_RESPONSE_MODEL,
    GatewayTelemetry,
)

_limiter_instance: Optional[TokenBucketLimiter] = None
_limiter_backend_key: Optional[tuple[str, str]] = None
_router_instance: Optional[ProviderRouter] = None
_router_config_key: Optional[tuple[object, ...]] = None
_telemetry_instance: Optional[GatewayTelemetry] = None
_telemetry_config_key: Optional[tuple[object, ...]] = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        if _router_instance is not None:
            await _router_instance.close()
        if _limiter_instance is not None and hasattr(_limiter_instance, "close"):
            await _limiter_instance.close()
        if _telemetry_instance is not None:
            _telemetry_instance.shutdown()


app = FastAPI(
    title="TokenGuard Gateway",
    description=(
        "OpenAI-compatible LLM gateway with virtual API key auth, "
        "reserve-and-refund token-bucket rate limiting, cooldown failover routing, "
        "and OpenTelemetry GenAI tracing."
    ),
    version="0.5.0",
    lifespan=lifespan,
)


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


def get_router(settings: Settings = Depends(get_settings)) -> ProviderRouter:
    global _router_instance, _router_config_key
    key = (
        settings.provider_order,
        settings.provider_timeout_sec,
        settings.cooldown_seconds,
        settings.groq_base_url,
        settings.groq_api_key,
        settings.groq_model,
        settings.gemini_base_url,
        settings.gemini_api_key,
        settings.gemini_model,
        settings.ollama_enabled,
        settings.ollama_base_url,
        settings.ollama_model,
        settings.ollama_reasoning_effort,
    )
    if _router_instance is None or _router_config_key != key:
        _router_instance = ProviderRouter(
            providers=build_providers_from_settings(settings),
            timeout_sec=settings.provider_timeout_sec,
            cooldown_sec=settings.cooldown_seconds,
        )
        _router_config_key = key
    return _router_instance


def get_telemetry(settings: Settings = Depends(get_settings)) -> GatewayTelemetry:
    global _telemetry_instance, _telemetry_config_key
    key = (
        settings.otel_enabled,
        settings.otel_service_name,
        settings.otel_exporter,
        settings.app_version,
    )
    if _telemetry_instance is None or _telemetry_config_key != key:
        if _telemetry_instance is not None:
            _telemetry_instance.shutdown()
        _telemetry_instance = GatewayTelemetry(
            enabled=settings.otel_enabled,
            service_name=settings.otel_service_name,
            service_version=settings.app_version,
            exporter=settings.otel_exporter,
        )
        _telemetry_config_key = key
    return _telemetry_instance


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

    caller_id = hashlib.sha256(token_bytes).hexdigest()[:12]
    return CallerContext(
        caller_id=caller_id,
        tpm_limit=settings.tpm_limit_for_key(matched_key),
    )


@app.get("/")
async def root(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "redoc": "/redoc",
            "chat_completions": "/v1/chat/completions",
            "rate_limit": "/v1/rate-limit",
            "providers": "/v1/providers",
            "telemetry_status": "/v1/telemetry/status",
        },
    }


@app.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "limiter_backend": settings.limiter_backend,
        "otel_exporter": settings.otel_exporter if settings.otel_enabled else "disabled",
    }


@app.get("/v1/rate-limit")
async def rate_limit_status(
    caller: CallerContext = Depends(verify_api_key),
    limiter: TokenBucketLimiter = Depends(get_limiter),
) -> dict[str, int | str]:
    return await limiter.status(caller.caller_id, caller.tpm_limit)


@app.get("/v1/providers")
async def provider_status(
    _: CallerContext = Depends(verify_api_key),
    router: ProviderRouter = Depends(get_router),
) -> dict[str, object]:
    return {"providers": router.status()}


@app.get("/v1/telemetry/status")
async def telemetry_status(
    _: CallerContext = Depends(verify_api_key),
    telemetry: GatewayTelemetry = Depends(get_telemetry),
) -> dict[str, object]:
    return telemetry.status()


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    payload: ChatCompletionRequest,
    response: Response,
    caller: CallerContext = Depends(verify_api_key),
    limiter: TokenBucketLimiter = Depends(get_limiter),
    router: ProviderRouter = Depends(get_router),
    telemetry: GatewayTelemetry = Depends(get_telemetry),
    settings: Settings = Depends(get_settings),
) -> ChatCompletionResponse:
    with telemetry.start_chat_span(
        caller_id=caller.caller_id, requested_model=payload.model
    ) as span_ctx:
        trace_id = span_ctx.trace_id
        span_headers = {"X-Trace-Id": trace_id} if trace_id else {}

        if payload.stream:
            span_ctx.set_attribute(ATTR_OUTCOME, "stream_rejected")
            span_ctx.mark_error("stream_not_supported", "Streaming is not supported yet.")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Streaming (stream=true) is not supported yet.",
                headers=span_headers,
            )

        estimated_input = estimate_input_tokens(payload.messages)
        reserved_tokens = estimated_input + payload.max_tokens
        span_ctx.set_attribute(ATTR_RATE_LIMIT_LIMIT_TPM, caller.tpm_limit)
        span_ctx.set_attribute(ATTR_RATE_LIMIT_RESERVED, reserved_tokens)

        try:
            reservation = await limiter.reserve(
                caller_id=caller.caller_id,
                requested_tokens=reserved_tokens,
                limit_tpm=caller.tpm_limit,
            )
        except RateLimitExceeded as exc:
            span_ctx.set_attribute(ATTR_RATE_LIMIT_BACKEND, exc.backend)
            span_ctx.set_attribute(ATTR_RATE_LIMIT_REMAINING, int(exc.remaining_tokens))
            span_ctx.set_attribute(ATTR_RATE_LIMIT_REJECTED, True)
            span_ctx.set_attribute(ATTR_OUTCOME, "rate_limited")
            span_ctx.mark_error("rate_limit_exceeded", str(exc))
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
                    **span_headers,
                },
            ) from exc

        span_ctx.set_attribute(ATTR_RATE_LIMIT_BACKEND, reservation.backend)
        span_ctx.set_attribute(ATTR_RATE_LIMIT_REJECTED, False)

        try:
            if not router.has_configured_providers():
                if not settings.enable_stub_fallback:
                    span_ctx.set_attribute(ATTR_OUTCOME, "no_providers")
                    span_ctx.mark_error(
                        "no_providers_configured",
                        "No LLM providers are configured.",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={
                            "error": {
                                "type": "no_providers_configured",
                                "message": (
                                    "No LLM providers are configured. Set API key + model in .env, "
                                    "enable Ollama, or set ENABLE_STUB_FALLBACK=true for local smoke tests."
                                ),
                            }
                        },
                        headers=span_headers,
                    )
                last_user_msg = next(
                    (m.content for m in reversed(payload.messages) if m.role == "user"),
                    payload.messages[-1].content,
                )
                reply_text = (
                    f"[stub] TokenGuard received your request for model='{payload.model}': "
                    f"{last_user_msg[:120]}"
                )
                completion_tokens = max(1, (len(reply_text) + 3) // 4)
                completion = ChatCompletionResponse(
                    model=payload.model,
                    choices=[
                        ChatCompletionChoice(
                            message=ChatMessage(role="assistant", content=reply_text),
                            finish_reason="stop",
                        )
                    ],
                    usage=UsageInfo(
                        prompt_tokens=estimated_input,
                        completion_tokens=completion_tokens,
                        total_tokens=estimated_input + completion_tokens,
                    ),
                )
                served_provider = "stub"
                served_model = payload.model
                fallback_attempted = False
                attempts_header = "stub:200"
            else:
                result = await router.complete(payload)
                completion = result.response
                served_provider = result.provider
                served_model = result.model
                fallback_attempted = result.fallback_attempted
                attempts_header = result.attempts_header

            remaining_after = await limiter.settle(reservation, completion.usage.total_tokens)
        except UpstreamClientError as exc:
            await limiter.settle(reservation, 0)
            span_ctx.set_attribute(ATTR_PROVIDER, exc.provider)
            span_ctx.set_attribute(ATTR_ATTEMPTS, f"{exc.provider}:{exc.status_code}")
            span_ctx.set_attribute(ATTR_OUTCOME, "client_error")
            span_ctx.mark_error("upstream_client_error", exc.message)
            raise HTTPException(
                status_code=exc.status_code,
                detail={
                    "error": {
                        "type": "upstream_client_error",
                        "provider": exc.provider,
                        "message": exc.message,
                    }
                },
                headers={
                    "X-Gateway-Provider": exc.provider,
                    "X-Gateway-Attempts": f"{exc.provider}:{exc.status_code}",
                    **span_headers,
                },
            ) from exc
        except AllProvidersFailedError as exc:
            await limiter.settle(reservation, 0)
            attempts_str = "->".join(a.as_token() for a in exc.attempts)
            span_ctx.set_attribute(ATTR_FALLBACK_ATTEMPTED, len(exc.attempts) > 1)
            span_ctx.set_attribute(ATTR_ATTEMPTS, attempts_str)
            span_ctx.set_attribute(ATTR_OUTCOME, "upstream_unavailable")
            span_ctx.mark_error("upstream_unavailable", str(exc))
            headers = {
                "X-Fallback-Attempted": "true" if len(exc.attempts) > 1 else "false",
                "X-Gateway-Attempts": attempts_str,
                **span_headers,
            }
            if exc.retry_after_sec is not None:
                headers["Retry-After"] = str(exc.retry_after_sec)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": {
                        "type": "upstream_unavailable",
                        "message": str(exc),
                        "attempts": [a.as_dict() for a in exc.attempts],
                    }
                },
                headers=headers,
            ) from exc
        except HTTPException:
            await limiter.settle(reservation, 0)
            raise
        except Exception:
            await limiter.settle(reservation, 0)
            raise

        span_ctx.set_attribute(ATTR_PROVIDER, served_provider)
        span_ctx.set_attribute(ATTR_RESPONSE_MODEL, served_model)
        span_ctx.set_attribute(ATTR_INPUT_TOKENS, completion.usage.prompt_tokens)
        span_ctx.set_attribute(ATTR_OUTPUT_TOKENS, completion.usage.completion_tokens)
        span_ctx.set_attribute(ATTR_FALLBACK_ATTEMPTED, fallback_attempted)
        span_ctx.set_attribute(ATTR_ATTEMPTS, attempts_header)
        span_ctx.set_attribute(ATTR_RATE_LIMIT_REMAINING, remaining_after)
        span_ctx.set_attribute(ATTR_OUTCOME, "ok")
        span_ctx.mark_ok()

        response.headers["X-Gateway-Provider"] = served_provider
        response.headers["X-Gateway-Model"] = served_model
        response.headers["X-Gateway-Caller"] = caller.caller_id
        response.headers["X-Fallback-Attempted"] = "true" if fallback_attempted else "false"
        response.headers["X-Gateway-Attempts"] = attempts_header
        response.headers["X-RateLimit-Limit-Tokens"] = str(caller.tpm_limit)
        response.headers["X-RateLimit-Remaining-Tokens"] = str(remaining_after)
        response.headers["X-RateLimit-Backend"] = reservation.backend
        if trace_id:
            response.headers["X-Trace-Id"] = trace_id
        return completion
