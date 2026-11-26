"""SQLite persistence layer (WAL mode) for posts, analyses, checkpoints, and LLM usage."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tmm_sentiment.attribution import resolve_effective_attribution
from tmm_sentiment.models import (
    Edition,
    LifecyclePhase,
    Platform,
    PostAnalysis,
    PostType,
    RawPost,
    ScrapeCheckpoint,
)


def _to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _parse_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val)
    except ValueError:
        return None


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS db_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    native_id TEXT NOT NULL,
    parent_post_id TEXT,
    post_type TEXT NOT NULL,
    source_query TEXT NOT NULL DEFAULT '',
    author_handle TEXT NOT NULL DEFAULT '',
    is_official_post INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    published_at TEXT,
    url TEXT NOT NULL DEFAULT '',
    likes_count INTEGER NOT NULL DEFAULT 0,
    replies_count INTEGER NOT NULL DEFAULT 0,
    reposts_count INTEGER NOT NULL DEFAULT 0,
    posted_edition TEXT NOT NULL DEFAULT 'unknown',
    posted_phase TEXT NOT NULL DEFAULT 'general',
    raw_json TEXT NOT NULL DEFAULT '{}',
    scraped_at TEXT NOT NULL,
    UNIQUE(platform, native_id)
);

CREATE INDEX IF NOT EXISTS idx_posts_platform ON posts(platform);
CREATE INDEX IF NOT EXISTS idx_posts_published_at ON posts(published_at);
CREATE INDEX IF NOT EXISTS idx_posts_official ON posts(is_official_post);
CREATE INDEX IF NOT EXISTS idx_posts_parent ON posts(parent_post_id);
CREATE INDEX IF NOT EXISTS idx_posts_posted_ed_ph ON posts(posted_edition, posted_phase);

CREATE TABLE IF NOT EXISTS analyses (
    post_id TEXT PRIMARY KEY,
    sentiment TEXT NOT NULL,
    confidence REAL NOT NULL,
    discussed_edition TEXT NOT NULL DEFAULT 'unknown',
    discussed_phase TEXT NOT NULL DEFAULT 'general',
    effective_edition TEXT NOT NULL DEFAULT 'unknown',
    effective_phase TEXT NOT NULL DEFAULT 'general',
    stakeholder_role TEXT NOT NULL DEFAULT 'unknown',
    is_sarcastic INTEGER NOT NULL DEFAULT 0,
    sarcasm_note TEXT,
    language TEXT NOT NULL DEFAULT 'id',
    english_translation TEXT NOT NULL DEFAULT '',
    is_relevant INTEGER NOT NULL DEFAULT 1,
    summary_reason TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    analyzed_at TEXT NOT NULL,
    FOREIGN KEY(post_id) REFERENCES posts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_analyses_sentiment ON analyses(sentiment);
CREATE INDEX IF NOT EXISTS idx_analyses_effective ON analyses(effective_edition, effective_phase);
CREATE INDEX IF NOT EXISTS idx_analyses_relevant ON analyses(is_relevant);

CREATE TABLE IF NOT EXISTS aspect_sentiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id TEXT NOT NULL,
    aspect TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    UNIQUE(post_id, aspect),
    FOREIGN KEY(post_id) REFERENCES posts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_aspect_name ON aspect_sentiments(aspect, sentiment);

CREATE TABLE IF NOT EXISTS scrape_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    items_collected INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    note TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS scrape_checkpoints (
    platform TEXT NOT NULL,
    source_key TEXT NOT NULL,
    cursor_json TEXT NOT NULL DEFAULT '{}',
    items_collected INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(platform, source_key)
);

CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    batch_size INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);
"""


class Database:
    """Thread-friendly SQLite database wrapper using WAL mode."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO db_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM db_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def upsert_posts(self, posts: Sequence[RawPost]) -> tuple[int, int]:
        """Insert or update posts idempotently. Returns (inserted_count, updated_count)."""
        if not posts:
            return 0, 0

        inserted = 0
        updated = 0
        with self.connect() as conn:
            existing_ids = {
                row["id"]
                for row in conn.execute("SELECT id FROM posts").fetchall()
            }
            for post in posts:
                post_id = post.id
                parent_id = post.resolved_parent_post_id()
                existed = post_id in existing_ids
                conn.execute(
                    """
                    INSERT INTO posts (
                        id, platform, native_id, parent_post_id, post_type,
                        source_query, author_handle, is_official_post, text,
                        published_at, url, likes_count, replies_count, reposts_count,
                        posted_edition, posted_phase, raw_json, scraped_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(platform, native_id) DO UPDATE SET
                        parent_post_id = COALESCE(excluded.parent_post_id, posts.parent_post_id),
                        post_type = excluded.post_type,
                        source_query = CASE
                            WHEN posts.source_query = '' THEN excluded.source_query
                            ELSE posts.source_query
                        END,
                        author_handle = CASE
                            WHEN excluded.author_handle != '' THEN excluded.author_handle
                            ELSE posts.author_handle
                        END,
                        is_official_post = MAX(posts.is_official_post, excluded.is_official_post),
                        text = CASE
                            WHEN length(excluded.text) > length(posts.text) THEN excluded.text
                            ELSE posts.text
                        END,
                        published_at = COALESCE(excluded.published_at, posts.published_at),
                        url = CASE WHEN excluded.url != '' THEN excluded.url ELSE posts.url END,
                        likes_count = MAX(posts.likes_count, excluded.likes_count),
                        replies_count = MAX(posts.replies_count, excluded.replies_count),
                        reposts_count = MAX(posts.reposts_count, excluded.reposts_count),
                        posted_edition = CASE
                            WHEN excluded.posted_edition != 'unknown' THEN excluded.posted_edition
                            ELSE posts.posted_edition
                        END,
                        posted_phase = CASE
                            WHEN excluded.posted_phase != 'general' THEN excluded.posted_phase
                            ELSE posts.posted_phase
                        END,
                        raw_json = excluded.raw_json,
                        scraped_at = excluded.scraped_at
                    """,
                    (
                        post_id,
                        post.platform.value,
                        post.native_id,
                        parent_id,
                        post.post_type.value,
                        post.source_query,
                        post.author_handle,
                        1 if post.is_official_post else 0,
                        post.text,
                        _to_iso(post.published_at),
                        post.url,
                        int(post.likes_count),
                        int(post.replies_count),
                        int(post.reposts_count),
                        post.posted_edition.value,
                        post.posted_phase.value,
                        json.dumps(post.raw_json, ensure_ascii=False, default=str),
                        _to_iso(post.scraped_at) or datetime.now(UTC).isoformat(),
                    ),
                )
                if existed:
                    updated += 1
                else:
                    inserted += 1
                    existing_ids.add(post_id)
        return inserted, updated

    def get_unanalyzed_posts(
        self,
        limit: int | None = None,
        force: bool = False,
        include_official: bool = True,
    ) -> list[RawPost]:
        """Return posts needing analysis."""
        where_clauses: list[str] = []
        if not force:
            where_clauses.append("a.post_id IS NULL")
        if not include_official:
            where_clauses.append("p.is_official_post = 0")

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

        query = f"""
            SELECT p.*
            FROM posts p
            LEFT JOIN analyses a ON p.id = a.post_id
            {where_sql}
            ORDER BY COALESCE(p.published_at, p.scraped_at) ASC
            {limit_sql}
        """
        with self.connect() as conn:
            rows = conn.execute(query).fetchall()
        return [self._row_to_raw_post(r) for r in rows]

    def get_parent_context_map(self, parent_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Lookup parent posts by ID to give comments/replies thread context."""
        clean_ids = sorted({pid for pid in parent_ids if pid})
        if not clean_ids:
            return {}
        placeholders = ",".join("?" for _ in clean_ids)
        query = f"""
            SELECT id, platform, author_handle, is_official_post, text, published_at, url
            FROM posts
            WHERE id IN ({placeholders})
        """
        with self.connect() as conn:
            rows = conn.execute(query, clean_ids).fetchall()
        return {str(r["id"]): dict(r) for r in rows}

    def save_analyses(
        self,
        analyses: Sequence[PostAnalysis],
        model_name: str,
        prompt_version: str,
    ) -> int:
        """Persist PostAnalysis records and aspect scores transactionally."""
        if not analyses:
            return 0

        now_iso = datetime.now(UTC).isoformat()
        saved = 0
        with self.connect() as conn:
            post_ids = [a.post_id for a in analyses]
            placeholders = ",".join("?" for _ in post_ids)
            post_rows = conn.execute(
                f"SELECT id, posted_edition, posted_phase FROM posts WHERE id IN ({placeholders})",
                post_ids,
            ).fetchall()
            posted_map = {
                str(r["id"]): (str(r["posted_edition"]), str(r["posted_phase"]))
                for r in post_rows
            }

            for item in analyses:
                if item.post_id not in posted_map:
                    continue
                posted_ed_str, posted_ph_str = posted_map[item.post_id]
                eff_ed, eff_ph = resolve_effective_attribution(
                    posted_ed_str,
                    posted_ph_str,
                    item.discussed_edition,
                    item.discussed_phase,
                )

                conn.execute(
                    """
                    INSERT INTO analyses (
                        post_id, sentiment, confidence,
                        discussed_edition, discussed_phase,
                        effective_edition, effective_phase,
                        stakeholder_role, is_sarcastic, sarcasm_note,
                        language, english_translation, is_relevant,
                        summary_reason, model_name, prompt_version, analyzed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(post_id) DO UPDATE SET
                        sentiment = excluded.sentiment,
                        confidence = excluded.confidence,
                        discussed_edition = excluded.discussed_edition,
                        discussed_phase = excluded.discussed_phase,
                        effective_edition = excluded.effective_edition,
                        effective_phase = excluded.effective_phase,
                        stakeholder_role = excluded.stakeholder_role,
                        is_sarcastic = excluded.is_sarcastic,
                        sarcasm_note = excluded.sarcasm_note,
                        language = excluded.language,
                        english_translation = excluded.english_translation,
                        is_relevant = excluded.is_relevant,
                        summary_reason = excluded.summary_reason,
                        model_name = excluded.model_name,
                        prompt_version = excluded.prompt_version,
                        analyzed_at = excluded.analyzed_at
                    """,
                    (
                        item.post_id,
                        item.sentiment.value,
                        float(item.confidence),
                        item.discussed_edition.value,
                        item.discussed_phase.value,
                        eff_ed.value,
                        eff_ph.value,
                        item.stakeholder_role.value,
                        1 if item.is_sarcastic else 0,
                        item.sarcasm_note,
                        item.language.value,
                        item.english_translation,
                        1 if item.is_relevant else 0,
                        item.summary_reason,
                        model_name,
                        prompt_version,
                        now_iso,
                    ),
                )

                conn.execute("DELETE FROM aspect_sentiments WHERE post_id = ?", (item.post_id,))
                seen_aspects: set[str] = set()
                for asp in item.aspects:
                    asp_val = asp.aspect.value
                    if asp_val in seen_aspects:
                        continue
                    seen_aspects.add(asp_val)
                    conn.execute(
                        """
                        INSERT INTO aspect_sentiments (post_id, aspect, sentiment, evidence)
                        VALUES (?, ?, ?, ?)
                        """,
                        (item.post_id, asp_val, asp.sentiment.value, asp.evidence),
                    )
                saved += 1
        return saved

    def start_scrape_run(self, platform: Platform | str, mode: str) -> int:
        p_val = platform.value if isinstance(platform, Platform) else str(platform)
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scrape_runs (platform, mode, status, items_collected, started_at)
                VALUES (?, ?, 'running', 0, ?)
                """,
                (p_val, mode, datetime.now(UTC).isoformat()),
            )
            return int(cur.lastrowid or 0)

    def finish_scrape_run(
        self,
        run_id: int,
        status: str,
        items_collected: int,
        note: str = "",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE scrape_runs
                SET status = ?, items_collected = ?, finished_at = ?, note = ?
                WHERE id = ?
                """,
                (status, int(items_collected), datetime.now(UTC).isoformat(), note, run_id),
            )

    def save_checkpoint(self, checkpoint: ScrapeCheckpoint) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO scrape_checkpoints (
                    platform, source_key, cursor_json, items_collected, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(platform, source_key) DO UPDATE SET
                    cursor_json = excluded.cursor_json,
                    items_collected = excluded.items_collected,
                    updated_at = excluded.updated_at
                """,
                (
                    checkpoint.platform.value,
                    checkpoint.source_key,
                    json.dumps(checkpoint.cursor_json, ensure_ascii=False),
                    int(checkpoint.items_collected),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def load_checkpoint(
        self,
        platform: Platform | str,
        source_key: str,
    ) -> ScrapeCheckpoint | None:
        p_val = platform.value if isinstance(platform, Platform) else str(platform)
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT platform, source_key, cursor_json, items_collected, updated_at
                FROM scrape_checkpoints
                WHERE platform = ? AND source_key = ?
                """,
                (p_val, source_key),
            ).fetchone()
        if not row:
            return None
        return ScrapeCheckpoint(
            platform=Platform(row["platform"]),
            source_key=str(row["source_key"]),
            cursor_json=json.loads(row["cursor_json"] or "{}"),
            items_collected=int(row["items_collected"]),
            updated_at=_parse_dt(row["updated_at"]),
        )

    def list_posts_for_comment_harvest(
        self,
        platform: Platform | str,
        limit: int = 200,
    ) -> list[tuple[str, str]]:
        """Return (native_id, url) for root posts prioritized by official status & reply count."""
        p_val = platform.value if isinstance(platform, Platform) else str(platform)
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT native_id, url
                FROM posts
                WHERE platform = ? AND post_type = 'post'
                ORDER BY is_official_post DESC, replies_count DESC, published_at DESC
                LIMIT ?
                """,
                (p_val, int(limit)),
            ).fetchall()
        return [(str(r["native_id"]), str(r["url"] or "")) for r in rows]

    def record_llm_usage(
        self,
        run_id: str,
        model_name: str,
        batch_size: int,
        prompt_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_usage (
                    run_id, model_name, batch_size, prompt_tokens,
                    output_tokens, estimated_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    model_name,
                    int(batch_size),
                    int(prompt_tokens),
                    int(output_tokens),
                    float(estimated_cost_usd),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def fetch_joined_dataframe(self) -> pd.DataFrame:
        """Fetch posts joined with their analyses and parent post context."""
        query = """
            SELECT
                p.id,
                p.platform,
                p.native_id,
                p.parent_post_id,
                p.post_type,
                p.source_query,
                p.author_handle,
                p.is_official_post,
                p.text,
                p.published_at,
                p.url,
                p.likes_count,
                p.replies_count,
                p.reposts_count,
                p.posted_edition,
                p.posted_phase,
                p.scraped_at,
                parent.text AS parent_text,
                parent.author_handle AS parent_author_handle,
                parent.is_official_post AS parent_is_official_post,
                parent.url AS parent_url,
                a.sentiment,
                a.confidence,
                a.discussed_edition,
                a.discussed_phase,
                a.effective_edition,
                a.effective_phase,
                a.stakeholder_role,
                a.is_sarcastic,
                a.sarcasm_note,
                a.language,
                a.english_translation,
                a.is_relevant,
                a.summary_reason,
                a.model_name,
                a.prompt_version,
                a.analyzed_at
            FROM posts p
            LEFT JOIN posts parent ON p.parent_post_id = parent.id
            LEFT JOIN analyses a ON p.id = a.post_id
        """
        with self.connect() as conn:
            df = pd.read_sql_query(query, conn)
        return df

    def fetch_aspects_dataframe(self) -> pd.DataFrame:
        """Fetch aspect_sentiments joined with post and analysis metadata."""
        query = """
            SELECT
                asp.post_id,
                asp.aspect,
                asp.sentiment AS aspect_sentiment,
                asp.evidence,
                p.platform,
                p.is_official_post,
                p.published_at,
                p.posted_edition,
                p.posted_phase,
                p.likes_count,
                p.replies_count,
                p.reposts_count,
                p.text,
                p.url,
                p.author_handle,
                a.sentiment AS overall_sentiment,
                a.discussed_edition,
                a.discussed_phase,
                a.effective_edition,
                a.effective_phase,
                a.stakeholder_role,
                a.is_sarcastic,
                a.english_translation,
                a.is_relevant
            FROM aspect_sentiments asp
            INNER JOIN posts p ON asp.post_id = p.id
            INNER JOIN analyses a ON asp.post_id = a.post_id
        """
        with self.connect() as conn:
            df = pd.read_sql_query(query, conn)
        return df

    def get_db_stats(self) -> dict[str, Any]:
        """Return summary statistics for status inspection."""
        with self.connect() as conn:
            total_posts = int(conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0])
            official_posts = int(
                conn.execute("SELECT COUNT(*) FROM posts WHERE is_official_post = 1").fetchone()[0]
            )
            analyzed_posts = int(conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])
            relevant_public_analyzed = int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM posts p
                    INNER JOIN analyses a ON p.id = a.post_id
                    WHERE p.is_official_post = 0 AND a.is_relevant = 1
                    """
                ).fetchone()[0]
            )
            by_platform = {
                str(r["platform"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT platform, COUNT(*) AS cnt FROM posts GROUP BY platform"
                ).fetchall()
            }
            by_edition = {
                str(r["ed"]): int(r["cnt"])
                for r in conn.execute(
                    """
                    SELECT COALESCE(a.effective_edition, p.posted_edition) AS ed, COUNT(*) AS cnt
                    FROM posts p
                    LEFT JOIN analyses a ON p.id = a.post_id
                    GROUP BY ed
                    """
                ).fetchall()
            }
            by_phase = {
                str(r["ph"]): int(r["cnt"])
                for r in conn.execute(
                    """
                    SELECT COALESCE(a.effective_phase, p.posted_phase) AS ph, COUNT(*) AS cnt
                    FROM posts p
                    LEFT JOIN analyses a ON p.id = a.post_id
                    GROUP BY ph
                    """
                ).fetchall()
            }
            llm_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd
                FROM llm_usage
                """
            ).fetchone()
        return {
            "db_path": str(self.db_path),
            "dataset_kind": self.get_meta("dataset_kind", "live"),
            "total_posts": total_posts,
            "official_posts": official_posts,
            "public_posts": total_posts - official_posts,
            "analyzed_posts": analyzed_posts,
            "relevant_public_analyzed": relevant_public_analyzed,
            "by_platform": by_platform,
            "by_edition": by_edition,
            "by_phase": by_phase,
            "prompt_tokens": int(llm_row["prompt_tokens"]) if llm_row else 0,
            "output_tokens": int(llm_row["output_tokens"]) if llm_row else 0,
            "estimated_cost_usd": float(llm_row["estimated_cost_usd"]) if llm_row else 0.0,
        }

    @staticmethod
    def _row_to_raw_post(row: sqlite3.Row) -> RawPost:
        return RawPost(
            platform=Platform(row["platform"]),
            native_id=str(row["native_id"]),
            parent_post_id=row["parent_post_id"],
            post_type=PostType(row["post_type"]),
            source_query=str(row["source_query"] or ""),
            author_handle=str(row["author_handle"] or ""),
            is_official_post=bool(row["is_official_post"]),
            text=str(row["text"]),
            published_at=_parse_dt(row["published_at"]),
            url=str(row["url"] or ""),
            likes_count=int(row["likes_count"] or 0),
            replies_count=int(row["replies_count"] or 0),
            reposts_count=int(row["reposts_count"] or 0),
            posted_edition=Edition(row["posted_edition"] or "unknown"),
            posted_phase=LifecyclePhase(row["posted_phase"] or "general"),
            raw_json=json.loads(row["raw_json"] or "{}"),
            scraped_at=_parse_dt(row["scraped_at"]) or datetime.now(UTC),
        )
