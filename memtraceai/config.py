from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEMTRACE_",
        env_file=".env",
        extra="ignore",
    )

    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    chat_base_url: str | None = None
    chat_api_key: str | None = None
    embed_base_url: str | None = None
    embed_api_key: str | None = None
    chat_model: str = "qwen2.5:7b"
    embed_model: str = "bge-m3"
    database_path: Path = Path("./data/memtrace.db")
    model_timeout: float = Field(default=30.0, gt=0)
    model_retries: int = Field(default=2, ge=0)
    dedup_threshold: float = Field(default=0.92, ge=0, le=1)
    conflict_threshold: float = Field(default=0.60, ge=0, le=1)
    decay_half_life_days: float = Field(default=30.0, gt=0)
