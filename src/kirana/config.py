from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPrice(BaseModel):
    input: Decimal = Field(ge=0, allow_inf_nan=False)
    output: Decimal = Field(ge=0, allow_inf_nan=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    groq_api_key: SecretStr = SecretStr("")
    llm_model: str = "groq/openai/gpt-oss-20b"
    router_model: str = "groq/openai/gpt-oss-20b"
    llm_timeout_seconds: float = Field(default=30, gt=0)
    llm_max_attempts: int = Field(default=2, ge=1)
    llm_min_interval_seconds: float = Field(default=0, ge=0)
    eval_min_interval_seconds: float = Field(default=12, ge=0, allow_inf_nan=False)
    llm_prices_inr_per_million: dict[str, ModelPrice] = Field(default_factory=dict)
    graph_token_budget: int = Field(default=40000, gt=0)
    database_url: SecretStr = SecretStr("postgresql+psycopg://kirana:kirana@localhost:5432/kirana")
    nyaya_api_url: str = "http://localhost:8000"
    nyaya_api_key: SecretStr = SecretStr("")
    nyaya_timeout_seconds: float = Field(default=30, gt=0)
    kirana_api_key: SecretStr = SecretStr("")
    session_secret: SecretStr = SecretStr("")
    session_ttl_minutes: int = Field(default=60, gt=0)
    session_rate_limit: str = "10/hour"
    cors_origins: str = "http://localhost:5173,http://localhost:8080"
    rate_limit: str = "30/hour"
    request_timeout_seconds: float = Field(default=120, gt=0)
    max_steps: int = Field(default=12, gt=0)
    max_retries_extract: int = Field(default=2, ge=0)
    upload_dir: Path = Path("data/uploads")
    upload_max_mb: int = Field(default=5, gt=0)
    upload_max_files: int = Field(default=10, gt=0)
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = ""

    @model_validator(mode="after")
    def require_production_secrets(self) -> Self:
        if self.app_env == "production":
            for name in ("kirana_api_key", "session_secret"):
                if not getattr(self, name).get_secret_value().strip():
                    raise ValueError(f"{name.upper()} is required in production")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
