

https://github.com/user-attachments/assets/682bfcce-2dfd-48ea-982d-ae7260559075

# tokenguard-gateway

OpenAI-compatible LLM gateway built with FastAPI and Pydantic v2. Centralises virtual API key auth, reserve-and-refund token-bucket rate limiting, provider cooldown failover (Groq -> Gemini -> Ollama), and privacy-safe OpenTelemetry GenAI tracing across AI applications.
![tokenguard-gateway v0.5.0 demo](assets/tokenguard-demo.gif)

## Status

- [x] **Update 1:** FastAPI scaffold, Pydantic v2 `/v1/chat/completions` contract, timing-safe Bearer auth, stub response, `pytest` smoke suite
- [x] **Update 2:** Reserve-and-refund TPM token bucket (`app/limiter.py` with in-memory mode + atomic Redis Lua scripts), `GET /v1/rate-limit`, `429 Retry-After` headers
- [x] **Update 3:** Async `httpx` router (`app/router.py`, Groq -> Gemini -> Ollama) with per-provider cooldown circuit-breaking, `Retry-After` respect, `GET /v1/providers`, and gateway headers
- [x] **Update 4:** OpenTelemetry GenAI tracing (`app/telemetry.py`) with `X-Trace-Id`, privacy-safe span attributes, and `GET /v1/telemetry/status`
- [x] **Update 5:** Edge-case test suite (`tests/test_edge_cases.py`), Mermaid architecture diagram, client integration snippets, and documented v1 limitations
- [x] **Update 6 (`0.5.0`):** Root `GET /` metadata route, thinking-model `reasoning_effort` passthrough + `OLLAMA_REASONING_EFFORT` default, `message.reasoning` capture, and `tests/test_thinking_and_root.py`

## Architecture

```mermaid
flowchart TD
    Client["Client App (OpenAI SDK / curl)"] --> Auth["Timing-Safe Bearer Auth (SHA-256 caller_id)"]
    Auth --> Span["OpenTelemetry GenAI Span (X-Trace-Id)"]
    Span --> StreamGuard{"stream == true?"}
    StreamGuard -- "Yes" --> Err400["400 Bad Request (no tokens spent)"]
    StreamGuard -- "No" --> Reserve["Reserve estimated_in + max_tokens"]
    Reserve -- "Insufficient TPM" --> Err429["429 Too Many Requests + Retry-After"]
    Reserve -- "OK" --> Router["ProviderRouter (Groq -> Gemini -> Ollama)"]
    Router -- "429 / 5xx / timeout / bad_payload / network_error" --> Cooldown["Set provider cooldown & try next"]
    Cooldown --> Router
    Router -- "400 / 404 / 422" --> RefundClient["Settle(0) full refund -> propagate status"]
    Router -- "All failed" --> Refund503["Settle(0) full refund -> 503 + Retry-After"]
    Router -- "200 OK" --> Settle["Settle(actual total_tokens) & refund delta"]
    Settle --> Out["200 OpenAI JSON + X-Gateway-* / X-RateLimit-* / X-Trace-Id"]
```

## Modules

| File | Responsibility |
| --- | --- |
| `app/config.py` | Pydantic Settings loader (`.env`), virtual keys, per-key TPM limits, provider and OTel config |
| `app/schemas.py` | OpenAI-compatible request/response Pydantic v2 models (including optional `reasoning_effort` and `message.reasoning`) |
| `app/limiter.py` | Reserve-and-refund TPM token bucket (in-memory + atomic Redis Lua script backends) |
| `app/router.py` | Async `httpx` failover router with per-provider cooldowns, `Retry-After` parsing, and reasoning passthrough |
| `app/telemetry.py` | Isolated OpenTelemetry `TracerProvider` emitting `gen_ai.*` and `tokenguard.*` spans |
| `app/main.py` | FastAPI endpoints, timing-safe auth, response headers, and lifespan cleanup |

## Endpoints

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/` | No | Service metadata card and endpoint directory |
| `GET` | `/health` | No | Service health, version, active limiter backend, and OTel exporter |
| `POST` | `/v1/chat/completions` | Bearer | Rate-limited, traced, failover-routed chat completions |
| `GET` | `/v1/rate-limit` | Bearer | Current caller token-bucket state |
| `GET` | `/v1/providers` | Bearer | Provider config status and cooldown timers (never exposes API keys) |
| `GET` | `/v1/telemetry/status` | Bearer | Tracing status and recent spans (when `OTEL_EXPORTER=memory`) |

## Key Response Headers

| Header | Description |
| --- | --- |
| `X-Gateway-Provider` | Provider that served the request (`groq`, `gemini`, `ollama`, or `stub`) |
| `X-Gateway-Model` | Model name returned by the upstream provider |
| `X-Gateway-Caller` | 12-char SHA-256 hash prefix of the caller key (`anonymous` when auth disabled) |
| `X-Fallback-Attempted` | `true` if failover ran across more than one provider |
| `X-Gateway-Attempts` | Compact trace of attempts (for example `groq:429->gemini:200`) |
| `X-RateLimit-Limit-Tokens` | Caller's configured TPM capacity |
| `X-RateLimit-Remaining-Tokens` | Remaining bucket balance after settle/refund |
| `X-RateLimit-Backend` | `memory` or `redis` |
| `X-Trace-Id` | 32-hex OpenTelemetry trace ID (omitted when tracing is disabled) |

## Configuration (`.env`)

| Variable | Default | Notes |
| --- | --- | --- |
| `REQUIRE_AUTH` | `true` | Set `false` only for local experiments |
| `GATEWAY_API_KEYS` | `tg-dev-local` | Comma-separated virtual keys for calling apps |
| `LIMITER_BACKEND` | `memory` | `memory` or `redis` |
| `DEFAULT_TPM_LIMIT` | `4000` | Default tokens-per-minute bucket capacity |
| `KEY_TPM_LIMITS` | _(empty)_ | Optional overrides: `key1:1200,key2:8000` |
| `REDIS_URL` | `redis://localhost:6379/0` | Used when `LIMITER_BACKEND=redis` |
| `PROVIDER_ORDER` | `groq,gemini,ollama` | Default failover order when `model` is omitted or `"auto"` |
| `PROVIDER_TIMEOUT_SEC` | `20` | Per-provider HTTP timeout in seconds (raise to `60` for local 3–4B Ollama cold loads) |
| `COOLDOWN_SECONDS` | `30` | Default circuit-breaker cooldown (capped `Retry-After` overrides on `429`) |
| `ENABLE_STUB_FALLBACK` | `true` (`.env.example`) / `false` (code) | Returns `[stub]` replies only when zero providers are configured |
| `OLLAMA_REASONING_EFFORT` | `none` (`.env.example`) / _(empty)_ (code) | Default `reasoning_effort` forwarded to Ollama when callers omit it (prevents empty `content` on thinking models like `qwen3.5:4b`) |
| `OTEL_ENABLED` | `true` | Enable or disable OpenTelemetry span recording |
| `OTEL_EXPORTER` | `console` (`.env.example`) / `none` (code) | `console`, `memory`, or `none` |

## Quickstart (PowerShell, Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs` (click **Try it out** and enter `Bearer tg-dev-local` in the `authorization` field).

## Client Integration

### Python (`openai` SDK)

Install the client library in your calling app (`pip install openai`), then point `base_url` at the gateway:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="tg-dev-local",
)

resp = client.chat.completions.create(
    model="auto",  # or "groq", "gemini", "ollama", or a configured model id
    messages=[{"role": "user", "content": "Give one line on token buckets."}],
    max_tokens=64,
)
print(resp.choices[0].message.content)
```

### PowerShell Smoke Test

```powershell
$Headers = @{ Authorization = "Bearer tg-dev-local" }
$Body = @{
    model = "auto"
    messages = @(@{ role = "user"; content = "Hello TokenGuard" })
    max_tokens = 128
} | ConvertTo-Json -Depth 4

$Res = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:8000/v1/chat/completions" `
    -Headers $Headers -ContentType "application/json" -Body $Body
$Res.Headers["X-Gateway-Provider"], $Res.Headers["X-Gateway-Attempts"], $Res.Headers["X-Trace-Id"]
$Res.Content
```

## Honest Limitations (v1)

- **Non-streaming only:** `stream=true` is rejected with `400` without consuming tokens.
- **Heuristic pre-reservation:** Input tokens are estimated using a lightweight character heuristic before calling upstream providers, then reconciled on `settle()`.
- **Local cooldown state:** Provider cooldown timestamps live in-process inside `ProviderRouter`; horizontal multi-worker deployments would share state via Redis.
- **No OTLP exporter yet:** Tracing currently supports `console`, `memory`, and `none` exporters (privacy-safe: raw API keys, prompts, completions, and reasoning text are never recorded).
- **TestClient warning:** `fastapi.testclient` currently prints a `StarletteDeprecationWarning` regarding `httpx` vs `httpx2`.
