from enum import Enum

from pydantic import Field
from pydantic_settings import BaseSettings


class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    AZURE_OPENAI = "azure_openai"


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    llm_provider: LLMProvider = LLMProvider.OLLAMA
    model_name: str = "llama3.1:8b"
    base_url: str | None = None
    api_key: str | None = None
    azure_api_version: str = "2024-12-01-preview"
    temperature: float = 0.0
    max_tokens: int = 4096

    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    max_retries: int = 3
    retry_base_delay: float = 1.0

    redis_url: str = "redis://localhost:6379"
    log_level: str = "INFO"


def get_settings() -> Settings:
    return Settings()
