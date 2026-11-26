"""Hybrid edition and lifecycle phase attribution logic."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from tmm_sentiment.config import AppConfig
from tmm_sentiment.models import (
    CONCRETE_LIFECYCLE_PHASES,
    Edition,
    LifecyclePhase,
)


def resolve_posted_attribution(
    published_at: datetime | None,
    config: AppConfig,
) -> tuple[Edition, LifecyclePhase]:
    """Deterministically assign (posted_edition, posted_phase) from post timestamp."""
    if published_at is None:
        return Edition.UNKNOWN, LifecyclePhase.GENERAL

    tz = ZoneInfo(config.event.timezone)
    if published_at.tzinfo is None:
        local_dt = published_at.replace(tzinfo=UTC).astimezone(tz)
    else:
        local_dt = published_at.astimezone(tz)

    post_date = local_dt.date()

    for edition_key, edition_cfg in config.editions.items():
        for phase_key, window in edition_cfg.windows.items():
            if window.start <= post_date <= window.end:
                try:
                    edition = Edition(edition_key)
                except ValueError:
                    edition = Edition.UNKNOWN
                try:
                    phase = LifecyclePhase(phase_key)
                except ValueError:
                    phase = LifecyclePhase.GENERAL
                return edition, phase

    return Edition.UNKNOWN, LifecyclePhase.GENERAL


def resolve_effective_attribution(
    posted_edition: Edition | str,
    posted_phase: LifecyclePhase | str,
    discussed_edition: Edition | str,
    discussed_phase: LifecyclePhase | str,
) -> tuple[Edition, LifecyclePhase]:
    """Combine deterministic timestamp attribution with Gemini semantic attribution.

    - Prefers `discussed_edition` unless it is `unknown` (falls back to `posted_edition`).
    - Prefers `discussed_phase` when it names one of the 4 concrete lifecycle stages
      (registration, racepack_collection, race_day, post_race); otherwise falls back to `posted_phase`.
    """
    p_ed = posted_edition if isinstance(posted_edition, Edition) else Edition(str(posted_edition))
    p_ph = (
        posted_phase
        if isinstance(posted_phase, LifecyclePhase)
        else LifecyclePhase(str(posted_phase))
    )
    d_ed = (
        discussed_edition
        if isinstance(discussed_edition, Edition)
        else Edition(str(discussed_edition))
    )
    d_ph = (
        discussed_phase
        if isinstance(discussed_phase, LifecyclePhase)
        else LifecyclePhase(str(discussed_phase))
    )

    effective_edition = d_ed if d_ed != Edition.UNKNOWN else p_ed
    effective_phase = d_ph if d_ph in CONCRETE_LIFECYCLE_PHASES else p_ph
    return effective_edition, effective_phase
