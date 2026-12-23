# tokenguard-gateway

OpenAI-compatible LLM gateway built with FastAPI and Pydantic v2. Designed to centralise virtual API key auth, reserve-and-refund token-bucket rate limiting, provider cooldown failover (Groq -> Gemini -> Ollama), and OpenTelemetry GenAI tracing across multiple AI apps.

## Status

- [x] **Update 1:** FastAPI scaffold, Pydantic v2 `/v1/chat/completions` contract, timing-safe Bearer auth, stub response, `pytest` smoke suite
- [ ] **Update 2:** Reserve-and-refund TPM token bucket (Redis Lua + in-memory mode + `429 Retry-After`)
- [ ] **Update 3:** Async `httpx` router (Groq -> Gemini -> Ollama) with cooldown failover
- [ ] **Update 4:** OpenTelemetry GenAI tracing (`app/telemetry.py`)
- [ ] **Update 5:** Mock-upstream failure tests and full architecture documentation

## Quickstart (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m pytest -v
uvicorn app.main:app --reload
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`
