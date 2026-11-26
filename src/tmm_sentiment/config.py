"""Configuration loading and validation."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "tmm_config.yaml"


class EventConfig(BaseModel):
    name: str = "Tugu Muda Marathon"
    city: str = "Semarang"
    province: str = "Central Java"
    timezone: str = "Asia/Jakarta"


class PhaseWindow(BaseModel):
    start: date
    end: date


class EditionConfig(BaseModel):
    label: str
    race_day: date
    categories: list[str] = Field(default_factory=list)
    windows: dict[str, PhaseWindow] = Field(default_factory=dict)


class PlatformsConfig(BaseModel):
    official_handles: dict[str, list[str]] = Field(default_factory=dict)
    facebook_groups: list[str] = Field(default_factory=list)
    search_keywords: list[str] = Field(default_factory=list)


class AspectMetadata(BaseModel):
    label: str
    description: str
    cues: list[str] = Field(default_factory=list)


class ScraperConfig(BaseModel):
    profiles_dir: str = ".browser_profiles"
    min_delay_seconds: float = 4.5
    max_delay_seconds: float = 9.0
    max_scrolls_per_query: int = 15
    max_comments_per_post: int = 40
    checkpoint_every: int = 10
    headless_default: bool = False


class GeminiConfig(BaseModel):
    model: str = "gemini-2.5-flash"
    batch_size: int = 12
    max_concurrency: int = 4
    requests_per_minute: int = 120
    temperature: float = 0.1
    max_retries: int = 4
    prompt_version: str = "v1.0"
    input_cost_per_1m_usd: float = 0.30
    output_cost_per_1m_usd: float = 2.50


class AppConfig(BaseModel):
    event: EventConfig = Field(default_factory=EventConfig)
    editions: dict[str, EditionConfig] = Field(default_factory=dict)
    platforms: PlatformsConfig = Field(default_factory=PlatformsConfig)
    aspects: dict[str, AspectMetadata] = Field(default_factory=dict)
    scraper: ScraperConfig = Field(default_factory=ScraperConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    db_path: str = "data/tmm_sentiment.db"

    def resolve_path(self, raw_path: str | Path) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def official_handles_for(self, platform: str) -> set[str]:
        handles = self.platforms.official_handles.get(platform.lower(), [])
        return {h.lstrip("@").strip().lower() for h in handles if h.strip()}


def _parse_int_env(name: str) -> int | None:
    val = os.getenv(name, "").strip()
    if not val:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load YAML config from disk and overlay environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    raw_data: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            raw_data = yaml.safe_load(fh) or {}

    config = AppConfig.model_validate(raw_data)

    if db_env := os.getenv("TMM_DB_PATH", "").strip():
        config.db_path = db_env
    if model_env := os.getenv("GEMINI_MODEL", "").strip():
        config.gemini.model = model_env
    if conc_env := _parse_int_env("TMM_GEMINI_CONCURRENCY"):
        config.gemini.max_concurrency = max(1, conc_env)
    if batch_env := _parse_int_env("TMM_GEMINI_BATCH_SIZE"):
        config.gemini.batch_size = max(1, batch_env)
    if rpm_env := _parse_int_env("TMM_GEMINI_RPM"):
        config.gemini.requests_per_minute = max(1, rpm_env)

    return config
