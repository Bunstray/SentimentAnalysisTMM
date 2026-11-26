"""Tests for SQLite WAL persistence, parent linking, checkpoints, and file importers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tmm_sentiment.config import load_config
from tmm_sentiment.db import Database
from tmm_sentiment.importers import import_file
from tmm_sentiment.models import (
    Edition,
    LifecyclePhase,
    Platform,
    PostType,
    RawPost,
    ScrapeCheckpoint,
)


def test_sqlite_wal_upsert_idempotency_and_parent_linking(tmp_path: Path) -> None:
    db_file = tmp_path / "test_tmm.db"
    db = Database(db_file)

    with db.connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

    # Insert child comment BEFORE parent official post (order independence)
    child = RawPost(
        platform=Platform.INSTAGRAM,
        native_id="c_101",
        parent_native_id="post_100",
        post_type=PostType.COMMENT,
        author_handle="runner_a",
        is_official_post=False,
        text="Mantap min airnya aman!",
        published_at=datetime(2025, 4, 13, 5, 0, tzinfo=UTC),
        likes_count=10,
        posted_edition=Edition.Y2025,
        posted_phase=LifecyclePhase.RACE_DAY,
    )
    parent = RawPost(
        platform=Platform.INSTAGRAM,
        native_id="post_100",
        post_type=PostType.POST,
        author_handle="tugumudamarathon",
        is_official_post=True,
        text="Selamat finis pelari TMM 2025!",
        published_at=datetime(2025, 4, 13, 4, 0, tzinfo=UTC),
        likes_count=500,
        posted_edition=Edition.Y2025,
        posted_phase=LifecyclePhase.RACE_DAY,
    )

    ins1, upd1 = db.upsert_posts([child, parent])
    assert (ins1, upd1) == (2, 0)

    # Re-upsert with higher likes should update, not duplicate
    child_updated = child.model_copy(update={"likes_count": 45})
    ins2, upd2 = db.upsert_posts([child_updated])
    assert (ins2, upd2) == (0, 1)

    stats = db.get_db_stats()
    assert stats["total_posts"] == 2
    assert stats["official_posts"] == 1
    assert stats["public_posts"] == 1

    parent_map = db.get_parent_context_map([child.resolved_parent_post_id() or ""])
    assert parent.id in parent_map
    assert parent_map[parent.id]["author_handle"] == "tugumudamarathon"


def test_checkpoints_roundtrip(tmp_path: Path) -> None:
    db = Database(tmp_path / "ckpt.db")
    ckpt = ScrapeCheckpoint(
        platform=Platform.X,
        source_key="x_search:2024:Tugu Muda Marathon",
        cursor_json={"scroll": 12, "completed": False},
        items_collected=88,
    )
    db.save_checkpoint(ckpt)
    loaded = db.load_checkpoint(Platform.X, "x_search:2024:Tugu Muda Marathon")
    assert loaded is not None
    assert loaded.items_collected == 88
    assert loaded.cursor_json["scroll"] == 12


def test_import_csv_json_and_xlsx(tmp_path: Path) -> None:
    cfg = load_config()
    db = Database(tmp_path / "import.db")

    # CSV import using flexible column aliases
    csv_path = tmp_path / "x_export.csv"
    pd.DataFrame(
        [
            {
                "tweet_id": "tx_1",
                "username": "tugumudamarathon",
                "content": "Official announcement TMM 2026!",
                "created_at": "2026-01-15T09:00:00+07:00",
                "likes": 120,
            },
            {
                "tweet_id": "tx_2",
                "username": "pelari_biasa",
                "content": "Siap ikut 42K TMM 2026!",
                "created_at": "2026-04-26T10:00:00+07:00",
                "likes": 15,
            },
        ]
    ).to_csv(csv_path, index=False)

    ins_csv, _ = import_file(csv_path, db=db, config=cfg, default_platform=Platform.X)
    assert ins_csv == 2

    # JSON import with mixed platforms
    json_path = tmp_path / "fb_export.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    "platform": "facebook",
                    "id": "fb_99",
                    "author": "warga_smg",
                    "message": "Pandanaran macet pagi ini karena marathon.",
                    "timestamp": "2025-04-13T08:00:00+07:00",
                    "reactions": 33,
                }
            ]
        ),
        encoding="utf-8",
    )
    ins_json, _ = import_file(json_path, db=db, config=cfg)
    assert ins_json == 1

    # XLSX import
    xlsx_path = tmp_path / "threads_export.xlsx"
    pd.DataFrame(
        [
            {
                "platform": "threads",
                "id": "th_55",
                "author": "andi_run",
                "text": "RPC 2025 cepat banget!",
                "published_at": "2025-04-11T14:00:00+07:00",
            }
        ]
    ).to_excel(xlsx_path, index=False)
    ins_xlsx, _ = import_file(xlsx_path, db=db, config=cfg)
    assert ins_xlsx == 1

    stats = db.get_db_stats()
    assert stats["total_posts"] == 4
    assert stats["official_posts"] == 1
    assert stats["by_platform"] == {"x": 2, "facebook": 1, "threads": 1}
