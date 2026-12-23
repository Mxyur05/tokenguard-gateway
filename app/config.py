from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "tokenguard-gateway"
    app_version: str = "0.2.0"
    environment: str = "development"
    require_auth: bool = True
    gateway_api_keys: str = "tg-dev-local"

    limiter_backend: Literal["memory", "redis"] = "memory"
    default_tpm_limit: int = 4000
    key_tpm_limits: str = ""
    redis_url: str = "redis://localhost:6379/0"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_keys(self) -> list[str]:
        return [k.strip() for k in self.gateway_api_keys.split(",") if k.strip()]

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
