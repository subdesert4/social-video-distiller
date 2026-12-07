"""Configuración centralizada con Pydantic Settings."""
from __future__ import annotations
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="gemma3:12b")
    ollama_timeout: float = Field(default=300.0)
    ollama_think: bool | None = Field(default=None)
    whisper_model: str = Field(default="large-v3")
    whisper_device: str = Field(default="cuda")
    whisper_compute_type: str = Field(default="float16")
    output_dir: Path = Field(default=Path("./output"))
    cookies_from_browser: str | None = Field(default=None)
    cookies_file: str | None = Field(default=None)


def get_settings(**overrides: object) -> Settings:
    return Settings(**{k: v for k, v in overrides.items() if v is not None})
