from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "olama"
    model_name: str = "qwen3.6:35b-a3b"
    llm_timeout_seconds: float = 120.0
    max_input_chars: int = 20_000
    ocr_base_url: str = "http://localhost:8001"

@lru_cache
def get_settings() -> Settings:
    return Settings()