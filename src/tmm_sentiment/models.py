"""Core data models, enums, and structured schemas for TMM sentiment analysis."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Platform(StrEnum):
    INSTAGRAM = "instagram"
    THREADS = "threads"
    X = "x"
    FACEBOOK = "facebook"


class PostType(StrEnum):
    POST = "post"
    COMMENT = "comment"
    REPLY = "reply"


class Edition(StrEnum):
    Y2024 = "2024"
    Y2025 = "2025"
    Y2026 = "2026"
    Y2027 = "2027"
    MULTI_YEAR = "multi_year"
    UNKNOWN = "unknown"


class LifecyclePhase(StrEnum):
    REGISTRATION = "registration"
    RACEPACK_COLLECTION = "racepack_collection"
    RACE_DAY = "race_day"
    POST_RACE = "post_race"
    GENERAL = "general"


CONCRETE_LIFECYCLE_PHASES: frozenset[LifecyclePhase] = frozenset(
    {
        LifecyclePhase.REGISTRATION,
        LifecyclePhase.RACEPACK_COLLECTION,
        LifecyclePhase.RACE_DAY,
        LifecyclePhase.POST_RACE,
    }
)


class SentimentLabel(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class AspectName(StrEnum):
    REGISTRATION_WEBSITE = "registration_website"
    RACEPACK_COLLECTION = "racepack_collection"
    JERSEY_MEDAL = "jersey_medal"
    ROUTE_STERILIZATION = "route_sterilization"
    HYDRATION_WATER_STATIONS = "hydration_water_stations"
    MARSHALS_SAFETY_MEDICAL = "marshals_safety_medical"
    SEMARANG_TRAFFIC_IMPACT = "semarang_traffic_impact"
    EVENT_MANAGEMENT_COMMS = "event_management_comms"
    RACE_ATMOSPHERE = "race_atmosphere"


class StakeholderRole(StrEnum):
    RUNNER_PARTICIPANT = "runner_participant"
    LOCAL_SEMARANG_RESIDENT = "local_semarang_resident"
    SPECTATOR_GENERAL_PUBLIC = "spectator_general_public"
    ORGANIZER_OFFICIAL = "organizer_official"
    UNKNOWN = "unknown"


class LanguageCode(StrEnum):
    ID = "id"
    JV = "jv"
    EN = "en"
    MIXED = "mixed"
    OTHER = "other"


def make_post_id(platform: Platform | str, native_id: str) -> str:
    """Create a deterministic SHA-256 post ID from platform and native ID."""
    platform_val = platform.value if isinstance(platform, Platform) else str(platform).lower()
    raw = f"{platform_val}:{native_id.strip()}".encode()
    return hashlib.sha256(raw).hexdigest()


class RawPost(BaseModel):
    """Normalized social media post or comment collected by scrapers or importers."""

    platform: Platform
    native_id: str
    parent_post_id: str | None = None
    parent_native_id: str | None = None
    post_type: PostType = PostType.POST
    source_query: str = ""
    author_handle: str = ""
    is_official_post: bool = False
    text: str
    published_at: datetime | None = None
    url: str = ""
    likes_count: int = 0
    replies_count: int = 0
    reposts_count: int = 0
    posted_edition: Edition = Edition.UNKNOWN
    posted_phase: LifecyclePhase = LifecyclePhase.GENERAL
    raw_json: dict[str, Any] = Field(default_factory=dict)
    scraped_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def id(self) -> str:
        return make_post_id(self.platform, self.native_id)

    def resolved_parent_post_id(self) -> str | None:
        if self.parent_post_id:
            return self.parent_post_id
        if self.parent_native_id:
            return make_post_id(self.platform, self.parent_native_id)
        return None


class AspectScore(BaseModel):
    """Sentiment extracted for a single marathon aspect mentioned in a post."""

    aspect: AspectName
    sentiment: SentimentLabel
    evidence: str = ""


class PostAnalysis(BaseModel):
    """Structured Gemini analysis output for a single post/comment."""

    post_id: str
    sentiment: SentimentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    discussed_edition: Edition = Edition.UNKNOWN
    discussed_phase: LifecyclePhase = LifecyclePhase.GENERAL
    stakeholder_role: StakeholderRole = StakeholderRole.UNKNOWN
    is_sarcastic: bool = False
    sarcasm_note: str | None = None
    language: LanguageCode = LanguageCode.ID
    english_translation: str = ""
    is_relevant: bool = True
    summary_reason: str = ""
    aspects: list[AspectScore] = Field(default_factory=list)


class BatchAnalysisResponse(BaseModel):
    """Structured batch output returned by Gemini."""

    items: list[PostAnalysis]


class ScrapeCheckpoint(BaseModel):
    """Resumable checkpoint state for a scraper source query/handle."""

    platform: Platform
    source_key: str
    cursor_json: dict[str, Any] = Field(default_factory=dict)
    items_collected: int = 0
    updated_at: datetime | None = None
