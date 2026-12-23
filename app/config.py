from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "tokenguard-gateway"
    app_version: str = "0.5.0"
    environment: str = "development"
    require_auth: bool = True
    gateway_api_keys: str = "tg-dev-local"

    limiter_backend: Literal["memory", "redis"] = "memory"
    default_tpm_limit: int = 4000
    key_tpm_limits: str = ""
    redis_url: str = "redis://localhost:6379/0"

    provider_order: str = "groq,gemini,ollama"
    provider_timeout_sec: float = 20.0
    cooldown_seconds: int = 30
    enable_stub_fallback: bool = False

    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = ""

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = ""

    ollama_enabled: bool = False
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = ""
    ollama_reasoning_effort: str = ""

    otel_enabled: bool = True
    otel_service_name: str = "tokenguard-gateway"
    otel_exporter: Literal["none", "console", "memory"] = "none"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_keys(self) -> list[str]:
        return [k.strip() for k in self.gateway_api_keys.split(",") if k.strip()]

    @property
    def ordered_provider_names(self) -> list[str]:
        return [p.strip().lower() for p in self.provider_order.split(",") if p.strip()]

    @property
    def key_limits_map(self) -> dict[str, int]:
        limits: dict[str, int] = {}
        for item in self.key_tpm_limits.split(","):
            item = item.strip()
            if not item or ":" not in item:
                continue
            key, raw_limit = item.split(":", 1)
            key = key.strip()
            raw_limit = raw_limit.strip()
            if key and raw_limit.isdigit():
                val = int(raw_limit)
                if val > 0:
                    limits[key] = val
        return limits

    def tpm_limit_for_key(self, raw_key: str) -> int:
        return self.key_limits_map.get(raw_key, self.default_tpm_limit)


def get_settings() -> Settings:
    return Settings()
