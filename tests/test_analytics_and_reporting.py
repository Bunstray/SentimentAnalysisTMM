"""Tests for public-only analytics hygiene, static reports, and Streamlit dashboard."""

from __future__ import annotations

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tmm_sentiment.analytics import SentimentAnalytics
from tmm_sentiment.analyzer.mock_analyzer import MockAnalyzer
from tmm_sentiment.config import PROJECT_ROOT, load_config
from tmm_sentiment.db import Database
from tmm_sentiment.importers import import_file
from tmm_sentiment.reporting.generator import generate_report


def _build_demo_db(db_path: Path) -> Database:
    cfg = load_config()
    db = Database(db_path)
    db.set_meta("dataset_kind", "demo")
    fixture_file = PROJECT_ROOT / "fixtures" / "sample_posts.json"
    import_file(fixture_file, db=db, config=cfg)
    MockAnalyzer(config=cfg, db=db).analyze_pending(force=True)
    return db


def test_official_posts_strictly_excluded_and_hybrid_attribution(tmp_path: Path) -> None:
    cfg = load_config()
    db = _build_demo_db(tmp_path / "analytics_demo.db")

    analytics_hybrid = SentimentAnalytics(db=db, config=cfg, attribution_mode="hybrid")
    kpis = analytics_hybrid.overview_kpis()

    # Fixtures contain 8 official posts + 116 public items (including 2 irrelevant noise items)
    assert kpis["official_posts_excluded"] == 8
    assert kpis["irrelevant_excluded"] == 2
    assert kpis["total_public_posts"] == 114
    assert (analytics_hybrid.df["is_official_post"] == 0).all()
    assert not analytics_hybrid.df["author_handle"].isin(["tugumudamarathon"]).any()

    # Edition evolution spans 2024-2027 + multi_year
    ed_df = analytics_hybrid.edition_breakdown()
    editions_present = set(ed_df["edition"])
    assert {"2024", "2025", "2026", "2027", "multi_year"}.issubset(editions_present)

    # 2024 Inaugural should have negative net sentiment, improving significantly by 2026
    net_2024 = float(ed_df.loc[ed_df["edition"] == "2024", "net_sentiment"].iloc[0])
    net_2026 = float(ed_df.loc[ed_df["edition"] == "2026", "net_sentiment"].iloc[0])
    assert net_2024 < 0
    assert net_2026 > net_2024

    # All 9 aspects appear in aspect breakdown
    asp_df = analytics_hybrid.aspect_breakdown()
    assert len(asp_df) == 9

    # Hybrid vs posted attribution differs because cross-year lookbacks are tagged `multi_year`
    analytics_posted = SentimentAnalytics(db=db, config=cfg, attribution_mode="posted")
    assert "multi_year" not in set(analytics_posted.df["edition"])


def test_static_report_and_charts_generation(tmp_path: Path) -> None:
    cfg = load_config()
    db = _build_demo_db(tmp_path / "report_demo.db")
    out_dir = tmp_path / "report_out"

    artifacts = generate_report(db=db, config=cfg, out_dir=out_dir, attribution_mode="hybrid")

    expected_keys = [
        "html",
        "markdown",
        "edition_sentiment_trend",
        "lifecycle_phase_heatmap",
        "aspect_net_sentiment_by_edition",
        "platform_comparison",
        "stakeholder_sentiment",
        "sarcasm_by_edition_platform",
    ]
    for key in expected_keys:
        p = artifacts[key]
        assert p.exists(), f"Missing artifact {key}: {p}"
        assert p.stat().st_size > 0, f"Empty artifact {key}: {p}"

    html_content = artifacts["html"].read_text(encoding="utf-8")
    md_content = artifacts["markdown"].read_text(encoding="utf-8")
    assert "DEMO DATA NOTICE" in html_content
    assert "DEMO DATA NOTICE" in md_content
    assert "English Translation" in html_content


def test_streamlit_dashboard_renders_without_errors(tmp_path: Path) -> None:
    db_file = tmp_path / "st_demo.db"
    _build_demo_db(db_file)

    prev_env = os.environ.get("TMM_DB_PATH")
    os.environ["TMM_DB_PATH"] = str(db_file)
    try:
        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=20)
        at.run()
        assert not at.exception
        assert len(at.warning) >= 1  # Demo data banner displayed
        assert len(at.metric) == 5

        # Toggle Sarcastic-only checkbox and rerun
        if at.checkbox:
            at.checkbox[0].check().run()
            assert not at.exception
    finally:
        if prev_env is None:
            os.environ.pop("TMM_DB_PATH", None)
        else:
            os.environ["TMM_DB_PATH"] = prev_env
