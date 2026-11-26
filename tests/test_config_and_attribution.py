"""Tests for configuration loading and hybrid edition/phase attribution."""

from __future__ import annotations

from datetime import UTC, datetime

from tmm_sentiment.attribution import (
    resolve_effective_attribution,
    resolve_posted_attribution,
)
from tmm_sentiment.config import load_config
from tmm_sentiment.models import AspectName, Edition, LifecyclePhase


def test_config_loads_editions_aspects_and_keywords() -> None:
    cfg = load_config()
    assert set(["2024", "2025", "2026", "2027"]).issubset(cfg.editions.keys())
    assert len(cfg.aspects) == 9
    for aspect in AspectName:
        assert aspect.value in cfg.aspects
    assert "tugumudamarathon" in cfg.official_handles_for("instagram")
    assert "Tugu Muda Marathon" in cfg.platforms.search_keywords
    assert "TMM" not in cfg.platforms.search_keywords  # avoid bare ambiguous acronym


def test_resolve_posted_attribution_across_all_editions() -> None:
    cfg = load_config()

    # 2024 Inaugural (May 19, 2024 WIB)
    assert resolve_posted_attribution(datetime(2024, 3, 1, 10, 0, tzinfo=UTC), cfg) == (
        Edition.Y2024,
        LifecyclePhase.REGISTRATION,
    )
    assert resolve_posted_attribution(datetime(2024, 5, 17, 10, 0, tzinfo=UTC), cfg) == (
        Edition.Y2024,
        LifecyclePhase.RACEPACK_COLLECTION,
    )
    assert resolve_posted_attribution(datetime(2024, 5, 19, 1, 0, tzinfo=UTC), cfg) == (
        Edition.Y2024,
        LifecyclePhase.RACE_DAY,
    )
    assert resolve_posted_attribution(datetime(2024, 5, 25, 10, 0, tzinfo=UTC), cfg) == (
        Edition.Y2024,
        LifecyclePhase.POST_RACE,
    )

    # 2025 Edition (April 13, 2025)
    assert resolve_posted_attribution(datetime(2025, 4, 13, 2, 0, tzinfo=UTC), cfg) == (
        Edition.Y2025,
        LifecyclePhase.RACE_DAY,
    )

    # 2026 Edition (April 26, 2026)
    assert resolve_posted_attribution(datetime(2026, 4, 24, 8, 0, tzinfo=UTC), cfg) == (
        Edition.Y2026,
        LifecyclePhase.RACEPACK_COLLECTION,
    )
    assert resolve_posted_attribution(datetime(2026, 4, 26, 3, 0, tzinfo=UTC), cfg) == (
        Edition.Y2026,
        LifecyclePhase.RACE_DAY,
    )

    # 2027 Early Buzz (Nov 2026)
    assert resolve_posted_attribution(datetime(2026, 11, 25, 5, 0, tzinfo=UTC), cfg) == (
        Edition.Y2027,
        LifecyclePhase.REGISTRATION,
    )

    # Missing or out-of-range dates
    assert resolve_posted_attribution(None, cfg) == (Edition.UNKNOWN, LifecyclePhase.GENERAL)
    assert resolve_posted_attribution(datetime(2021, 1, 1, tzinfo=UTC), cfg) == (
        Edition.UNKNOWN,
        LifecyclePhase.GENERAL,
    )


def test_resolve_effective_attribution_hybrid_overrides_and_fallbacks() -> None:
    # 2026 post-race post looking back at 2024 race_day
    eff_ed, eff_ph = resolve_effective_attribution(
        Edition.Y2026,
        LifecyclePhase.POST_RACE,
        Edition.Y2024,
        LifecyclePhase.RACE_DAY,
    )
    assert eff_ed == Edition.Y2024
    assert eff_ph == LifecyclePhase.RACE_DAY

    # Multi-year comparison keeps multi_year edition, falls back to posted phase if discussed is general
    eff_ed2, eff_ph2 = resolve_effective_attribution(
        Edition.Y2026,
        LifecyclePhase.POST_RACE,
        Edition.MULTI_YEAR,
        LifecyclePhase.GENERAL,
    )
    assert eff_ed2 == Edition.MULTI_YEAR
    assert eff_ph2 == LifecyclePhase.POST_RACE

    # Unknown discussed edition falls back to posted edition
    eff_ed3, eff_ph3 = resolve_effective_attribution(
        Edition.Y2025,
        LifecyclePhase.RACEPACK_COLLECTION,
        Edition.UNKNOWN,
        LifecyclePhase.GENERAL,
    )
    assert eff_ed3 == Edition.Y2025
    assert eff_ph3 == LifecyclePhase.RACEPACK_COLLECTION
