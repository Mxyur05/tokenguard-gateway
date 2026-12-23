import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx

from app.config import Settings
from app.limiter import estimate_input_tokens
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str
    model: str
    requires_auth: bool = True
    enabled: bool = True
    reasoning_effort: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(
            self.enabled
            and self.base_url.strip()
            and self.model.strip()
            and (self.api_key.strip() or not self.requires_auth)
        )


@dataclass(frozen=True)
class ProviderAttempt:
    provider: str
    model: str
    status: str
    error: Optional[str] = None

    def as_token(self) -> str:
        return f"{self.provider}:{self.status}"

    def as_dict(self) -> dict[str, str]:
        data = {"provider": self.provider, "model": self.model, "status": self.status}
        if self.error:
            data["error"] = self.error
        return data


@dataclass(frozen=True)
class RouterResult:
    provider: str
    model: str
    response: ChatCompletionResponse
    fallback_attempted: bool
    attempts: list[ProviderAttempt]

    @property
    def attempts_header(self) -> str:
        return "->".join(a.as_token() for a in self.attempts)


class UpstreamClientError(Exception):
    def __init__(self, provider: str, status_code: int, message: str) -> None:
        self.provider = provider
        self.status_code = status_code
        self.message = message
        super().__init__(f"{provider} returned HTTP {status_code}: {message}")


class AllProvidersFailedError(Exception):
    def __init__(
        self,
        attempts: list[ProviderAttempt],
        retry_after_sec: Optional[int] = None,
    ) -> None:
        self.attempts = attempts
        self.retry_after_sec = retry_after_sec
        summary = "->".join(a.as_token() for a in attempts) or "none"
        super().__init__(f"All configured providers failed ({summary}).")


def build_providers_from_settings(settings: Settings) -> list[ProviderConfig]:
    registry = {
        "groq": ProviderConfig(
            name="groq",
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            requires_auth=True,
            enabled=True,
        ),
        "gemini": ProviderConfig(
            name="gemini",
            base_url=settings.gemini_base_url,
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            requires_auth=True,
            enabled=True,
        ),
        "ollama": ProviderConfig(
            name="ollama",
            base_url=settings.ollama_base_url,
            api_key="",
            model=settings.ollama_model,
            requires_auth=False,
            enabled=settings.ollama_enabled,
            reasoning_effort=settings.ollama_reasoning_effort,
        ),
    }
    ordered: list[ProviderConfig] = []
    seen: set[str] = set()
    for name in settings.ordered_provider_names:
        if name in registry and name not in seen:
            ordered.append(registry[name])
            seen.add(name)
    return ordered


def _safe_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return max(0, parsed)


class ProviderRouter:
    """Async OpenAI-compatible failover router with per-provider cooldowns."""

    def __init__(
        self,
        providers: list[ProviderConfig],
        timeout_sec: float = 20.0,
        cooldown_sec: int = 30,
        client: Optional[httpx.AsyncClient] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._providers = list(providers)
        self._timeout_sec = timeout_sec
        self._cooldown_sec = max(1, int(cooldown_sec))
        self._client = client
        self._owns_client = client is None
        self._clock = clock
        self._cooldown_until: dict[str, float] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_sec)
        return self._client

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def has_configured_providers(self) -> bool:
        return any(p.is_configured for p in self._providers)

    def _cooldown_remaining(self, provider_name: str, now: float) -> int:
        until = self._cooldown_until.get(provider_name, 0.0)
        remaining = until - now
        if remaining <= 0:
            return 0
        return max(1, math.ceil(remaining))

    def _set_cooldown(self, provider_name: str, seconds: int) -> None:
        self._cooldown_until[provider_name] = self._clock() + max(1, seconds)

    def _parse_retry_after(self, raw_header: Optional[str]) -> int:
        if not raw_header:
            return self._cooldown_sec
        try:
            seconds = math.ceil(float(raw_header.strip()))
        except ValueError:
            return self._cooldown_sec
        return min(300, max(1, seconds))

    def _select_order(self, requested_model: str) -> list[ProviderConfig]:
        configured = [p for p in self._providers if p.is_configured]
        target = requested_model.strip().lower()
        if not target or target == "auto":
            return configured
        preferred = [
            p for p in configured if p.name == target or p.model.lower() == target
        ]
        if not preferred:
            return configured
        rest = [p for p in configured if p not in preferred]
        return preferred + rest

    def status(self) -> list[dict[str, Any]]:
        now = self._clock()
        items: list[dict[str, Any]] = []
        for p in self._providers:
            rem = self._cooldown_remaining(p.name, now)
            items.append(
                {
                    "name": p.name,
                    "enabled": p.enabled,
                    "configured": p.is_configured,
                    "has_api_key": bool(p.api_key.strip()) if p.requires_auth else None,
                    "model": p.model or None,
                    "reasoning_effort": p.reasoning_effort.strip() or None,
                    "in_cooldown": rem > 0,
                    "cooldown_remaining_sec": rem,
                }
            )
        return items

    @staticmethod
    def _parse_response(
        data: Any, provider: ProviderConfig, payload: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        if not isinstance(data, dict):
            raise ValueError("Response JSON must be an object.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Response missing non-empty choices.")
        choice0 = choices[0]
        if not isinstance(choice0, dict):
            raise ValueError("First choice must be an object.")
        msg = choice0.get("message")
        if not isinstance(msg, dict):
            raise ValueError("Choice message must be an object.")

        raw_reasoning = msg.get("reasoning")
        if not isinstance(raw_reasoning, str):
            raw_reasoning = msg.get("reasoning_content")
        reasoning = (
            raw_reasoning if isinstance(raw_reasoning, str) and raw_reasoning else None
        )

        raw_content = msg.get("content")
        if raw_content is None and reasoning is not None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            raise ValueError("Choice message missing string content.")

        raw_reason = choice0.get("finish_reason")
        finish_reason = raw_reason if raw_reason in ("stop", "length") else "stop"

        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tok = _safe_int(raw_usage.get("prompt_tokens"))
        completion_tok = _safe_int(raw_usage.get("completion_tokens"))
        total_tok = _safe_int(raw_usage.get("total_tokens"))

        if prompt_tok is None:
            prompt_tok = estimate_input_tokens(payload.messages)
        if completion_tok is None:
            completion_tok = max(1, (len(content) + len(reasoning or "") + 3) // 4)
        if total_tok is None or total_tok == 0:
            total_tok = prompt_tok + completion_tok

        resp_id = data.get("id")
        if not isinstance(resp_id, str) or not resp_id:
            resp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        raw_created = data.get("created")
        created = (
            int(raw_created)
            if isinstance(raw_created, (int, float)) and not isinstance(raw_created, bool)
            else int(time.time())
        )
        served_model = data.get("model")
        if not isinstance(served_model, str) or not served_model:
            served_model = provider.model

        return ChatCompletionResponse(
            id=resp_id,
            created=created,
            model=served_model,
            choices=[
                ChatCompletionChoice(
                    message=ChatMessage(
                        role="assistant",
                        content=content,
                        reasoning=reasoning,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tok,
                completion_tokens=completion_tok,
                total_tokens=total_tok,
            ),
        )

    async def complete(self, payload: ChatCompletionRequest) -> RouterResult:
        ordered = self._select_order(payload.model)
        if not ordered:
            raise AllProvidersFailedError(attempts=[], retry_after_sec=None)

        client = self._get_client()
        attempts: list[ProviderAttempt] = []
        body_base: dict[str, Any] = {
            "messages": [
                m.model_dump(exclude={"reasoning"}, exclude_none=True)
                for m in payload.messages
            ],
            "temperature": payload.temperature,
            "max_tokens": payload.max_tokens,
            "stream": False,
        }

        for provider in ordered:
            rem = self._cooldown_remaining(provider.name, self._clock())
            if rem > 0:
                attempts.append(
                    ProviderAttempt(
                        provider=provider.name,
                        model=provider.model,
                        status="cooldown",
                        error=f"cooling down for {rem}s",
                    )
                )
                continue

            url = f"{provider.base_url.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if provider.api_key.strip():
                headers["Authorization"] = f"Bearer {provider.api_key.strip()}"
            req_body = {"model": provider.model, **body_base}
            effort = (payload.reasoning_effort or provider.reasoning_effort).strip()
            if effort:
                req_body["reasoning_effort"] = effort

            try:
                resp = await client.post(
                    url, json=req_body, headers=headers, timeout=self._timeout_sec
                )
            except httpx.TimeoutException:
                self._set_cooldown(provider.name, self._cooldown_sec)
                attempts.append(
                    ProviderAttempt(provider.name, provider.model, "timeout", "request timed out")
                )
                continue
            except httpx.TransportError as exc:
                self._set_cooldown(provider.name, self._cooldown_sec)
                attempts.append(
                    ProviderAttempt(
                        provider.name, provider.model, "network_error", type(exc).__name__
                    )
                )
                continue

            code = resp.status_code
            if code == 429:
                wait_sec = self._parse_retry_after(resp.headers.get("Retry-After"))
                self._set_cooldown(provider.name, wait_sec)
                attempts.append(
                    ProviderAttempt(
                        provider.name, provider.model, "429", f"rate limited (cooldown {wait_sec}s)"
                    )
                )
                continue

            if code in (400, 404, 422):
                raise UpstreamClientError(
                    provider=provider.name,
                    status_code=code,
                    message=resp.text[:300],
                )

            if code >= 500 or code in (401, 403) or code < 200 or code >= 300:
                self._set_cooldown(provider.name, self._cooldown_sec)
                attempts.append(
                    ProviderAttempt(provider.name, provider.model, str(code), resp.text[:160])
                )
                continue

            try:
                parsed = self._parse_response(resp.json(), provider, payload)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                self._set_cooldown(provider.name, self._cooldown_sec)
                attempts.append(
                    ProviderAttempt(provider.name, provider.model, "bad_payload", str(exc)[:160])
                )
                continue

            attempts.append(ProviderAttempt(provider.name, parsed.model, "200"))
            return RouterResult(
                provider=provider.name,
                model=parsed.model,
                response=parsed,
                fallback_attempted=len(attempts) > 1,
                attempts=attempts,
            )

        now = self._clock()
        cooldowns = [
            c for c in (self._cooldown_remaining(p.name, now) for p in ordered) if c > 0
        ]
        raise AllProvidersFailedError(
            attempts=attempts,
            retry_after_sec=min(cooldowns) if cooldowns else None,
        )
