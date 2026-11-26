"""Tests for Gemini batch analyzer with mocked google-genai client."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from tmm_sentiment.analyzer.gemini_client import (
    GeminiAnalyzer,
    _is_retryable_error,
    estimate_cost,
)
from tmm_sentiment.config import load_config
from tmm_sentiment.db import Database
from tmm_sentiment.models import (
    AspectName,
    AspectScore,
    BatchAnalysisResponse,
    Edition,
    LanguageCode,
    LifecyclePhase,
    Platform,
    PostAnalysis,
    PostType,
    RawPost,
    SentimentLabel,
    StakeholderRole,
)


def test_estimate_cost_returns_expected_structure() -> None:
    cfg = load_config()
    est = estimate_cost(1000, cfg)
    assert est["posts"] == 1000
    assert est["batches"] > 0
    assert est["estimated_cost_usd"] > 0


def test_gemini_batch_analyzer_retries_fallback_and_resumes(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.gemini.batch_size = 2
    cfg.gemini.max_concurrency = 1
    cfg.gemini.max_retries = 2

    db = Database(tmp_path / "gemini_test.db")
    parent = RawPost(
        platform=Platform.INSTAGRAM,
        native_id="off_1",
        post_type=PostType.POST,
        author_handle="tugumudamarathon",
        is_official_post=True,
        text="Info resmi TMM 2024.",
        published_at=datetime(2024, 5, 19, 3, 0, tzinfo=UTC),
        posted_edition=Edition.Y2024,
        posted_phase=LifecyclePhase.RACE_DAY,
    )
    child = RawPost(
        platform=Platform.INSTAGRAM,
        native_id="pub_1",
        parent_native_id="off_1",
        post_type=PostType.COMMENT,
        author_handle="pelari_1",
        is_official_post=False,
        text="Mantap banget airnya habis di KM 5 👍",
        published_at=datetime(2024, 5, 19, 4, 0, tzinfo=UTC),
        posted_edition=Edition.Y2024,
        posted_phase=LifecyclePhase.RACE_DAY,
    )
    db.upsert_posts([parent, child])

    captured_prompts: list[str] = []
    call_counter = {"n": 0}

    class FakeModels:
        def generate_content(self, model: str, contents: str, config: Any) -> Any:
            call_counter["n"] += 1
            captured_prompts.append(contents)
            # Call 1: simulate transient 429 error to test retry
            if call_counter["n"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            # Call 2: return only `parent.id` to test missing-ID per-item fallback for `child.id`
            if call_counter["n"] == 2:
                return SimpleNamespace(
                    parsed=BatchAnalysisResponse(
                        items=[
                            PostAnalysis(
                                post_id=parent.id,
                                sentiment=SentimentLabel.NEUTRAL,
                                confidence=0.95,
                                discussed_edition=Edition.Y2024,
                                discussed_phase=LifecyclePhase.RACE_DAY,
                                stakeholder_role=StakeholderRole.ORGANIZER_OFFICIAL,
                                is_sarcastic=False,
                                language=LanguageCode.ID,
                                english_translation="Official TMM 2024 notice.",
                                is_relevant=True,
                                aspects=[
                                    AspectScore(
                                        aspect=AspectName.EVENT_MANAGEMENT_COMMS,
                                        sentiment=SentimentLabel.NEUTRAL,
                                        evidence="Info resmi",
                                    )
                                ],
                            )
                        ]
                    ),
                    usage_metadata=SimpleNamespace(prompt_token_count=400, candidates_token_count=120),
                )
            # Call 3: per-item fallback for `child.id`
            return SimpleNamespace(
                parsed=BatchAnalysisResponse(
                    items=[
                        PostAnalysis(
                            post_id=child.id,
                            sentiment=SentimentLabel.NEGATIVE,
                            confidence=0.98,
                            discussed_edition=Edition.Y2024,
                            discussed_phase=LifecyclePhase.RACE_DAY,
                            stakeholder_role=StakeholderRole.RUNNER_PARTICIPANT,
                            is_sarcastic=True,
                            sarcasm_note="Ironic praise criticizing empty water station.",
                            language=LanguageCode.ID,
                            english_translation="Awesome, water ran out at KM 5.",
                            is_relevant=True,
                            aspects=[
                                AspectScore(
                                    aspect=AspectName.HYDRATION_WATER_STATIONS,
                                    sentiment=SentimentLabel.NEGATIVE,
                                    evidence="airnya habis di KM 5",
                                )
                            ],
                        )
                    ]
                ),
                usage_metadata=SimpleNamespace(prompt_token_count=250, candidates_token_count=90),
            )

    fake_client = SimpleNamespace(models=FakeModels())
    analyzer = GeminiAnalyzer(config=cfg, db=db, client=fake_client)
    res = analyzer.analyze_pending(show_progress=False, include_official=True)

    assert res == {"queued": 2, "analyzed": 2, "batches": 1}
    assert call_counter["n"] == 3
    # Verify parent official post text was included in prompt context for child comment
    assert any("Info resmi TMM 2024." in p for p in captured_prompts)

    # Resuming again should find 0 pending posts
    res_again = analyzer.analyze_pending(show_progress=False, include_official=True)
    assert res_again == {"queued": 0, "analyzed": 0, "batches": 0}

    stats = db.get_db_stats()
    assert stats["analyzed_posts"] == 2
    assert stats["prompt_tokens"] == 650
    assert stats["output_tokens"] == 210
    assert stats["estimated_cost_usd"] > 0


def test_gemini_batched_fallback_aliases_and_public_only_default(tmp_path: Path) -> None:
    assert _is_retryable_error(RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel")) is False

    cfg = load_config()
    cfg.gemini.batch_size = 10
    cfg.gemini.max_concurrency = 1
    cfg.gemini.max_retries = 0

    db = Database(tmp_path / "gemini_alias_test.db")
    posts = [
        RawPost(
            platform=Platform.INSTAGRAM,
            native_id="official_skip",
            post_type=PostType.POST,
            author_handle="tugumudamarathon",
            is_official_post=True,
            text="Info resmi TMM.",
            published_at=datetime(2026, 4, 26, 1, 0, tzinfo=UTC),
        ),
        RawPost(
            platform=Platform.INSTAGRAM,
            native_id="pub_a",
            post_type=PostType.POST,
            author_handle="runner_a",
            is_official_post=False,
            text="Rute 2026 mantap!",
            published_at=datetime(2026, 4, 26, 3, 0, tzinfo=UTC),
        ),
        RawPost(
            platform=Platform.THREADS,
            native_id="pub_b",
            post_type=PostType.POST,
            author_handle="runner_b",
            is_official_post=False,
            text="WS KM 15 segar pol.",
            published_at=datetime(2026, 4, 26, 4, 0, tzinfo=UTC),
        ),
        RawPost(
            platform=Platform.FACEBOOK,
            native_id="pub_c",
            post_type=PostType.POST,
            author_handle="warga_c",
            is_official_post=False,
            text="Simpang Lima macet pas race.",
            published_at=datetime(2026, 4, 26, 5, 0, tzinfo=UTC),
        ),
    ]
    db.upsert_posts(posts)

    def _make_item(alias: str, sentiment: SentimentLabel) -> PostAnalysis:
        return PostAnalysis(
            post_id=alias,
            sentiment=sentiment,
            confidence=0.95,
            discussed_edition=Edition.Y2026,
            discussed_phase=LifecyclePhase.RACE_DAY,
            stakeholder_role=StakeholderRole.RUNNER_PARTICIPANT,
            is_sarcastic=False,
            language=LanguageCode.ID,
            english_translation="Translated",
            is_relevant=True,
        )

    calls = {"n": 0}

    class AliasModels:
        def generate_content(self, model: str, contents: str, config: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                # Verify official post was excluded and aliases "1","2","3" were sent
                assert "Info resmi TMM." not in contents
                assert '"post_id":"1"' in contents
                assert '"post_id":"3"' in contents
                return SimpleNamespace(
                    parsed=BatchAnalysisResponse(items=[_make_item("1", SentimentLabel.POSITIVE)]),
                    usage_metadata=SimpleNamespace(prompt_token_count=300, candidates_token_count=60),
                )
            # Call 2: single batched fallback containing the 2 missing posts ("1" and "2")
            return SimpleNamespace(
                parsed=BatchAnalysisResponse(
                    items=[
                        _make_item("1", SentimentLabel.POSITIVE),
                        _make_item("2", SentimentLabel.NEGATIVE),
                    ]
                ),
                usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=100),
            )

    analyzer = GeminiAnalyzer(config=cfg, db=db, client=SimpleNamespace(models=AliasModels()))
    res = analyzer.analyze_pending(show_progress=False)

    assert res == {"queued": 3, "analyzed": 3, "batches": 1}
    assert calls["n"] == 2
    saved_df = db.fetch_joined_dataframe()
    assert int(saved_df["sentiment"].notna().sum()) == 3
    official_row = saved_df[saved_df["native_id"] == "official_skip"].iloc[0]
    assert pd.isna(official_row["sentiment"])
