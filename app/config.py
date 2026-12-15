import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "gemini", "openai", "anthropic", "openai_compatible"]


class RuntimeLLMConfig(BaseModel):
    """Persisted user-selected model/provider settings editable from the Web UI."""

    provider: LLMProvider = "ollama"
    model_name: str | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    custom_openai_base_url: str | None = None
    custom_openai_api_key: str | None = None
    custom_model_name: str | None = None
    saved_models: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = "ollama"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    model_name: str = "qwen3.6:35b-a3b"
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    custom_openai_base_url: str | None = None
    custom_openai_api_key: str | None = None
    llm_timeout_seconds: float = 300.0
    llm_max_concurrency: int = 1
    embedding_model: str = "auto"
    enable_semantic_router: bool = True
    max_input_chars: int = 20_000
    ocr_base_url: str = "http://localhost:8001"
    plan_cache_dir: str = "/tmp/clinical_extract_cache/plans"
    watcher_db_path: str = "/tmp/clinical_extract_cache/watcher.db"
    llm_config_path: str = "/tmp/clinical_extract_cache/llm_config.json"
    api_auth_token: str | None = None
    allowed_pdf_dirs: str | None = None


def parse_model_spec(model_spec: str | None, settings: Settings) -> tuple[LLMProvider, str]:
    """Resolve a model string like 'gemini/gemini-2.5-flash' or 'gemma4:31b' into (provider, raw_model)."""
    raw = (model_spec or settings.model_name).strip()
    for prefix, prov in (
        ("gemini/", "gemini"),
        ("openai/", "openai"),
        ("anthropic/", "anthropic"),
        ("custom/", "openai_compatible"),
        ("openai_compatible/", "openai_compatible"),
        ("ollama/", "ollama"),
    ):
        if raw.lower().startswith(prefix):
            return prov, raw[len(prefix):].strip()
    # Unprefixed Ollama tags (e.g. 'gemma4:31b', 'qwen3.6:27b', 'llama3:latest') always route to local Ollama
    # even when the user's active top-bar provider is a cloud API like Gemini or OpenAI!
    if ":" in raw and not raw.lower().startswith(("http://", "https://")):
        return "ollama", raw
    # Bare model spec inherits active provider unless explicitly prefixed
    return settings.llm_provider, raw


def load_runtime_llm_config(path: str | Path) -> RuntimeLLMConfig | None:
    cfg_path = Path(path)
    if not cfg_path.exists():
        return None
    try:
        return RuntimeLLMConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_runtime_llm_config(path: str | Path, cfg: RuntimeLLMConfig) -> None:
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
    try:
        os.chmod(cfg_path, 0o600)
    except OSError:
        pass


def apply_runtime_llm_config(settings: Settings) -> Settings:
    """Overlay persisted Web UI provider/model/API-key settings onto base env Settings."""
    rt = load_runtime_llm_config(settings.llm_config_path)
    if not rt:
        return settings
    updates: dict = {"llm_provider": rt.provider}
    if rt.model_name:
        updates["model_name"] = rt.model_name
    if rt.gemini_api_key:
        updates["gemini_api_key"] = rt.gemini_api_key
    if rt.openai_api_key:
        updates["openai_api_key"] = rt.openai_api_key
    if rt.anthropic_api_key:
        updates["anthropic_api_key"] = rt.anthropic_api_key
    if rt.custom_openai_base_url:
        updates["custom_openai_base_url"] = rt.custom_openai_base_url
    if rt.custom_openai_api_key:
        updates["custom_openai_api_key"] = rt.custom_openai_api_key
    return settings.model_copy(update=updates)


def mask_api_key(key: str | None) -> str | None:
    if not key or not key.strip():
        return None
    clean = key.strip()
    if len(clean) <= 6:
        return "••••"
    return f"••••{clean[-4:]}"


class LLMConfigUpdateRequest(BaseModel):
    provider: LLMProvider | None = None
    model_name: str | None = None
    gemini_api_key: str | None = Field(default=None, description="Set to non-empty string to save; empty string clears.")
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    custom_openai_base_url: str | None = None
    custom_openai_api_key: str | None = None
    custom_model_name: str | None = None
    saved_models: list[str] | None = Field(
        default=None,
        description="Optional explicit list of user-specified model specs (e.g. 'gemini/gemini-4-hydrogen').",
    )


def canonicalize_model_spec(spec: str, default_provider: LLMProvider = "ollama") -> str:
    """Normalize a model spec to '<provider>/<model>' (using 'custom/' for openai_compatible)."""
    raw = spec.strip()
    if not raw:
        return ""
    for prefix, canonical_prefix in (
        ("gemini/", "gemini/"),
        ("openai/", "openai/"),
        ("anthropic/", "anthropic/"),
        ("custom/", "custom/"),
        ("openai_compatible/", "custom/"),
        ("ollama/", "ollama/"),
    ):
        if raw.lower().startswith(prefix):
            return f"{canonical_prefix}{raw[len(prefix):].strip()}"
    prefix = "custom" if default_provider == "openai_compatible" else default_provider
    return f"{prefix}/{raw}"


def get_settings() -> Settings:
    return apply_runtime_llm_config(Settings())