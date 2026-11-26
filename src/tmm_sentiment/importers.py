"""Pluggable importer for CSV, XLSX, JSON, and JSONL social media exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from tmm_sentiment.config import AppConfig
from tmm_sentiment.db import Database
from tmm_sentiment.models import Platform, PostType, RawPost
from tmm_sentiment.scrapers.base import build_raw_post, parse_timestamp

FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "platform": ("platform", "source_platform", "network"),
    "native_id": ("native_id", "post_id", "id", "tweet_id", "shortcode", "comment_id"),
    "parent_native_id": ("parent_native_id", "parent_id", "in_reply_to_id", "parent_post_id"),
    "post_type": ("post_type", "type", "item_type"),
    "source_query": ("source_query", "query", "keyword", "hashtag"),
    "author_handle": ("author_handle", "author", "username", "handle", "user", "screen_name"),
    "is_official_post": ("is_official_post", "is_official", "official"),
    "text": ("text", "content", "comment", "caption", "body", "full_text", "message"),
    "published_at": ("published_at", "created_at", "date", "timestamp", "posted_at"),
    "url": ("url", "permalink", "link", "post_url"),
    "likes_count": ("likes_count", "likes", "like_count", "favorite_count", "reactions"),
    "replies_count": ("replies_count", "replies", "reply_count", "comments_count", "comment_count"),
    "reposts_count": ("reposts_count", "reposts", "retweets_count", "shares_count", "shares"),
}


def _first_non_empty(record: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    lower_map = {str(k).strip().lower(): v for k, v in record.items()}
    for alias in aliases:
        if alias in lower_map:
            val = lower_map[alias]
            if val is not None and not (isinstance(val, float) and pd.isna(val)):
                s_val = str(val).strip()
                if s_val != "" and s_val.lower() != "nan":
                    return val
    return None


def _safe_int(val: Any) -> int:
    if val is None:
        return 0
    try:
        return max(0, int(float(val)))
    except (TypeError, ValueError):
        return 0


def _load_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return [r for r in data["items"] if isinstance(r, dict)]
        raise ValueError(f"Unsupported JSON structure in {path}")
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line_s = line.strip()
                if line_s:
                    obj = json.loads(line_s)
                    if isinstance(obj, dict):
                        records.append(obj)
        return records
    if suffix == ".csv":
        return pd.read_csv(path).to_dict(orient="records")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path).to_dict(orient="records")
    raise ValueError(f"Unsupported file extension '{suffix}'. Use .json, .jsonl, .csv, or .xlsx.")


def parse_records_to_posts(
    records: list[dict[str, Any]],
    config: AppConfig,
    default_platform: Platform | None = None,
) -> list[RawPost]:
    """Normalize arbitrary exported records into RawPost instances."""
    posts: list[RawPost] = []
    for rec in records:
        text_val = _first_non_empty(rec, FIELD_ALIASES["text"])
        if not text_val:
            continue
        text = str(text_val).strip()

        plat_val = _first_non_empty(rec, FIELD_ALIASES["platform"]) or (
            default_platform.value if default_platform else None
        )
        if not plat_val:
            raise ValueError(
                "Record missing 'platform' column and no --platform default was provided."
            )
        platform = Platform(str(plat_val).strip().lower())

        native_val = _first_non_empty(rec, FIELD_ALIASES["native_id"])
        if native_val is not None:
            native_id = str(native_val).strip()
        else:
            native_id = hashlib.sha1(f"{platform.value}:{text}".encode()).hexdigest()[:20]

        parent_val = _first_non_empty(rec, FIELD_ALIASES["parent_native_id"])
        parent_native_id = str(parent_val).strip() if parent_val is not None else None

        ptype_val = _first_non_empty(rec, FIELD_ALIASES["post_type"])
        if ptype_val is not None:
            post_type = PostType(str(ptype_val).strip().lower())
        elif parent_native_id:
            post_type = PostType.COMMENT
        else:
            post_type = PostType.POST

        author_val = _first_non_empty(rec, FIELD_ALIASES["author_handle"])
        author = str(author_val).strip() if author_val is not None else ""

        dt_val = _first_non_empty(rec, FIELD_ALIASES["published_at"])
        published_at = parse_timestamp(dt_val)

        post = build_raw_post(
            platform=platform,
            native_id=native_id,
            parent_native_id=parent_native_id,
            post_type=post_type,
            source_query=str(_first_non_empty(rec, FIELD_ALIASES["source_query"]) or "imported"),
            author_handle=author,
            text=text,
            published_at=published_at,
            url=str(_first_non_empty(rec, FIELD_ALIASES["url"]) or ""),
            likes_count=_safe_int(_first_non_empty(rec, FIELD_ALIASES["likes_count"])),
            replies_count=_safe_int(_first_non_empty(rec, FIELD_ALIASES["replies_count"])),
            reposts_count=_safe_int(_first_non_empty(rec, FIELD_ALIASES["reposts_count"])),
            config=config,
            raw_json=rec,
        )

        # Allow explicit override if dataset explicitly flagged is_official_post
        explicit_official = _first_non_empty(rec, FIELD_ALIASES["is_official_post"])
        if explicit_official is not None:
            if isinstance(explicit_official, bool):
                post.is_official_post = explicit_official
            else:
                post.is_official_post = str(explicit_official).strip().lower() in {
                    "1",
                    "true",
                    "yes",
                }
        posts.append(post)
    return posts


def import_file(
    path: Path | str,
    db: Database,
    config: AppConfig,
    default_platform: Platform | None = None,
) -> tuple[int, int]:
    """Import records from JSON/JSONL/CSV/XLSX into the SQLite database."""
    file_path = Path(path)
    records = _load_records(file_path)
    posts = parse_records_to_posts(records, config=config, default_platform=default_platform)
    return db.upsert_posts(posts)
