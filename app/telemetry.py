import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span, Status, StatusCode

# OpenTelemetry GenAI attribute names isolated here for easy updates.
ATTR_OPERATION_NAME = "gen_ai.operation.name"
ATTR_PROVIDER = "gen_ai.provider.name"
ATTR_REQUEST_MODEL = "gen_ai.request.model"
ATTR_RESPONSE_MODEL = "gen_ai.response.model"
ATTR_INPUT_TOKENS = "gen_ai.usage.input_tokens"
ATTR_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
ATTR_OPERATION_DURATION = "gen_ai.client.operation.duration"
ATTR_ERROR_TYPE = "error.type"

# TokenGuard gateway metadata (never stores raw API keys or prompt text).
ATTR_CALLER_ID = "tokenguard.caller_id"
ATTR_RATE_LIMIT_BACKEND = "tokenguard.rate_limit.backend"
ATTR_RATE_LIMIT_LIMIT_TPM = "tokenguard.rate_limit.limit_tpm"
ATTR_RATE_LIMIT_RESERVED = "tokenguard.rate_limit.reserved_tokens"
ATTR_RATE_LIMIT_REMAINING = "tokenguard.rate_limit.remaining_tokens"
ATTR_RATE_LIMIT_REJECTED = "tokenguard.rate_limit.rejected"
ATTR_FALLBACK_ATTEMPTED = "tokenguard.fallback.attempted"
ATTR_ATTEMPTS = "tokenguard.attempts"
ATTR_OUTCOME = "tokenguard.outcome"


@dataclass
class ChatSpanContext:
    span: Span
    _error_set: bool = False

    @property
    def trace_id(self) -> Optional[str]:
        ctx = self.span.get_span_context()
        if not ctx.is_valid:
            return None
        return f"{ctx.trace_id:032x}"

    def set_attribute(self, key: str, value: str | int | float | bool) -> None:
        if self.span.is_recording():
            self.span.set_attribute(key, value)

    def mark_ok(self) -> None:
        if self.span.is_recording():
            self.span.set_status(Status(StatusCode.OK))

    def mark_error(self, error_type: str, description: str) -> None:
        if self.span.is_recording():
            self.span.set_attribute(ATTR_ERROR_TYPE, error_type)
            self.span.set_status(Status(StatusCode.ERROR, description[:200]))
            self._error_set = True


class GatewayTelemetry:
    """Dedicated OpenTelemetry TracerProvider wrapper for TokenGuard.

    Uses a local TracerProvider (instead of mutating the global provider)
    so unit tests stay isolated and deterministic.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        service_name: str = "tokenguard-gateway",
        service_version: str = "0.5.0",
        exporter: str = "none",
    ) -> None:
        self.enabled = bool(enabled and exporter != "none")
        self.service_name = service_name
        self.exporter_name = exporter if self.enabled else "disabled"
        self._provider: Optional[TracerProvider] = None
        self._tracer: Optional[trace.Tracer] = None
        self._memory_exporter: Optional[InMemorySpanExporter] = None

        if self.enabled:
            resource = Resource.create(
                {
                    "service.name": service_name,
                    "service.version": service_version,
                }
            )
            self._provider = TracerProvider(resource=resource)
            if exporter == "console":
                self._provider.add_span_processor(
                    SimpleSpanProcessor(ConsoleSpanExporter())
                )
            elif exporter == "memory":
                self._memory_exporter = InMemorySpanExporter()
                self._provider.add_span_processor(
                    SimpleSpanProcessor(self._memory_exporter)
                )
            self._tracer = self._provider.get_tracer(service_name, service_version)

    @contextmanager
    def start_chat_span(
        self, *, caller_id: str, requested_model: str
    ) -> Iterator[ChatSpanContext]:
        start = time.perf_counter()
        if not self.enabled or self._tracer is None:
            yield ChatSpanContext(span=trace.INVALID_SPAN)
            return

        with self._tracer.start_as_current_span("chat") as span:
            ctx = ChatSpanContext(span=span)
            ctx.set_attribute(ATTR_OPERATION_NAME, "chat")
            ctx.set_attribute(ATTR_REQUEST_MODEL, requested_model)
            ctx.set_attribute(ATTR_CALLER_ID, caller_id)
            try:
                yield ctx
            except Exception as exc:
                if not ctx._error_set:
                    ctx.mark_error(type(exc).__name__, str(exc))
                raise
            finally:
                duration_sec = max(0.0, time.perf_counter() - start)
                ctx.set_attribute(ATTR_OPERATION_DURATION, round(duration_sec, 6))

    def get_finished_spans(self) -> list[ReadableSpan]:
        if self._memory_exporter is None:
            return []
        return list(self._memory_exporter.get_finished_spans())

    def clear(self) -> None:
        if self._memory_exporter is not None:
            self._memory_exporter.clear()

    def status(self, limit: int = 20) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "service_name": self.service_name,
            "exporter": self.exporter_name,
        }
        if self._memory_exporter is not None:
            spans = self.get_finished_spans()[-max(1, limit) :]
            payload["recent_spans"] = [
                {
                    "name": s.name,
                    "trace_id": (
                        f"{s.context.trace_id:032x}"
                        if s.context and s.context.is_valid
                        else None
                    ),
                    "status": s.status.status_code.name,
                    "attributes": dict(s.attributes or {}),
                }
                for s in spans
            ]
        return payload

    def shutdown(self) -> None:
        if self._provider is not None:
            self._provider.shutdown()
            self._provider = None
