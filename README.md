# tokenguard-gateway

OpenAI-compatible LLM gateway built with FastAPI and Pydantic v2. Centralises virtual API key auth, reserve-and-refund token-bucket rate limiting, provider cooldown failover (Groq -> Gemini -> Ollama), and OpenTelemetry GenAI tracing across multiple AI apps.

## Status

- [x] **Update 1:** FastAPI scaffold, Pydantic v2 `/v1/chat/completions` contract, timing-safe Bearer auth, stub response, `pytest` smoke suite
- [x] **Update 2:** Reserve-and-refund TPM token bucket (`app/limiter.py` with in-memory mode + atomic Redis Lua scripts), `GET /v1/rate-limit`, `429 Retry-After` headers, and unit/API tests *(in-memory tested end-to-end; Redis Lua wrapper tested with a stub client—live Redis check pending Docker/Upstash)*
- [ ] **Update 3:** Async `httpx` router (Groq -> Gemini -> Ollama) with cooldown failover
- [ ] **Update 4:** OpenTelemetry GenAI tracing (`app/telemetry.py`)
- [ ] **Update 5:** Mock-upstream failure tests and full architecture documentation

## Quickstart (PowerShell, Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`

## Rate-Limiting Config (`.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LIMITER_BACKEND` | `memory` | `memory` for single-process local runs, `redis` for atomic Redis Lua buckets |
| `DEFAULT_TPM_LIMIT` | `4000` | Tokens-per-minute bucket capacity per API key |
| `KEY_TPM_LIMITS` | *(empty)* | Optional per-key overrides, e.g. `tg-dev-local:4000,tg-batch:1000` |
| `REDIS_URL` | `redis://localhost:6379/0` | Used when `LIMITER_BACKEND=redis` |
