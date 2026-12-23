# tokenguard-gateway

OpenAI-compatible LLM gateway built with FastAPI and Pydantic v2. Centralises virtual API key auth, reserve-and-refund token-bucket rate limiting, provider cooldown failover (Groq -> Gemini -> Ollama), and OpenTelemetry GenAI tracing across multiple AI apps.

## Status

- [x] **Update 1:** FastAPI scaffold, Pydantic v2 `/v1/chat/completions` contract, timing-safe Bearer auth, stub response, `pytest` smoke suite
- [x] **Update 2:** Reserve-and-refund TPM token bucket (`app/limiter.py` with in-memory mode + atomic Redis Lua scripts), `GET /v1/rate-limit`, `429 Retry-After` headers
- [x] **Update 3:** Async `httpx` router (`app/router.py`, Groq -> Gemini -> Ollama) with per-provider cooldown circuit-breaking, `Retry-After` respect, `GET /v1/providers`, and gateway headers
- [x] **Update 4:** OpenTelemetry GenAI tracing (`app/telemetry.py`) with `X-Trace-Id`, privacy-safe span attributes, and `GET /v1/telemetry/status`
- [ ] **Update 5:** Full architecture diagram, client integration examples, and final edge-case tests

## Quickstart (PowerShell, Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`
