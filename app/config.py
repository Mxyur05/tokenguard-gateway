from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "tokenguard-gateway"
    app_version: str = "0.1.0"
    environment: str = "development"
    require_auth: bool = True
    gateway_api_keys: str = "tg-dev-local"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def allowed_keys(self) -> list[str]:
        return [k.strip() for k in self.gateway_api_keys.split(",") if k.strip()]


def get_settings() -> Settings:
    return Settings()
