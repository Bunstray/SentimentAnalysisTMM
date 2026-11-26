"""Shared Playwright scraper infrastructure, login/CAPTCHA pause logic, and JSON helpers."""

from __future__ import annotations

import asyncio
import json
import random
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console

from tmm_sentiment.attribution import resolve_posted_attribution
from tmm_sentiment.config import AppConfig
from tmm_sentiment.db import Database
from tmm_sentiment.models import Platform, PostType, RawPost, ScrapeCheckpoint

console = Console()

LOGIN_WALL_URL_PATTERNS = (
    "/accounts/login",
    "/login",
    "/i/flow/login",
    "/checkpoint",
    "/challenge",
)

CHALLENGE_TEXT_MARKERS = (
    "verify you are human",
    "confirm you are human",
    "complete the security check",
    "unusual login activity",
    "suspicious activity",
    "captcha",
    "recaptcha",
    "hcaptcha",
    "cloudflare",
    "help us confirm it's you",
    "bantu kami mengonfirmasi",
)


class ChallengeOrLoginRequired(RuntimeError):
    """Raised when headless mode hits a login wall, checkpoint, or CAPTCHA."""


def is_official_author(platform: Platform, handle: str, config: AppConfig) -> bool:
    """Return True if author handle matches configured official organizer handles."""
    clean = handle.lstrip("@").strip().lower()
    if not clean:
        return False
    return clean in config.official_handles_for(platform.value)


def parse_timestamp(value: Any) -> datetime | None:
    """Parse epoch seconds/milliseconds, ISO-8601, or Twitter date strings to UTC datetime."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        if ts <= 0:
            return None
        try:
            return datetime.fromtimestamp(ts, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None

    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return parse_timestamp(int(text))

    # ISO-8601 variants
    iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        pass

    # Twitter / X legacy format: "Sun May 19 04:15:00 +0000 2024"
    for fmt in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(text, fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def walk_json_dicts(obj: Any) -> Iterator[dict[str, Any]]:
    """Yield every dict nested inside JSON-like structures iteratively."""
    stack: list[Any] = [obj]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            yield current
            for val in current.values():
                if isinstance(val, (dict, list)):
                    stack.append(val)
        elif isinstance(current, list):
            for item in current:
                if isinstance(item, (dict, list)):
                    stack.append(item)


def parse_json_payload_variants(body_text: str) -> list[Any]:
    """Parse standard JSON, Instagram/Facebook `for (;;);` prefix, or JSONL payloads."""
    cleaned = body_text.strip()
    if not cleaned:
        return []
    if cleaned.startswith("for (;;);"):
        cleaned = cleaned[len("for (;;);") :].lstrip()

    results: list[Any] = []
    try:
        results.append(json.loads(cleaned))
        return results
    except json.JSONDecodeError:
        pass

    for line in cleaned.splitlines():
        line_s = line.strip()
        if not line_s or not (line_s.startswith("{") or line_s.startswith("[")):
            continue
        try:
            results.append(json.loads(line_s))
        except json.JSONDecodeError:
            continue
    return results


def build_raw_post(
    *,
    platform: Platform,
    native_id: str,
    text: str,
    config: AppConfig,
    author_handle: str = "",
    published_at: datetime | None = None,
    post_type: PostType = PostType.POST,
    parent_native_id: str | None = None,
    source_query: str = "",
    url: str = "",
    likes_count: int = 0,
    replies_count: int = 0,
    reposts_count: int = 0,
    raw_json: dict[str, Any] | None = None,
) -> RawPost:
    """Create a normalized RawPost with deterministic posted_edition/phase and official tagging."""
    posted_edition, posted_phase = resolve_posted_attribution(published_at, config)
    official = is_official_author(platform, author_handle, config)
    return RawPost(
        platform=platform,
        native_id=str(native_id).strip(),
        parent_native_id=str(parent_native_id).strip() if parent_native_id else None,
        post_type=post_type,
        source_query=source_query,
        author_handle=author_handle.lstrip("@").strip(),
        is_official_post=official,
        text=re.sub(r"\s+\n", "\n", text).strip(),
        published_at=published_at,
        url=url,
        likes_count=max(0, int(likes_count or 0)),
        replies_count=max(0, int(replies_count or 0)),
        reposts_count=max(0, int(reposts_count or 0)),
        posted_edition=posted_edition,
        posted_phase=posted_phase,
        raw_json=raw_json or {},
    )


class BasePlaywrightScraper(ABC):
    """Base browser-automation scraper using persistent user profiles per platform."""

    platform: Platform
    login_url: str

    def __init__(self, config: AppConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self.profiles_root = config.resolve_path(config.scraper.profiles_dir)
        self.profile_dir: Path = self.profiles_root / self.platform.value
        self.profile_dir.mkdir(parents=True, exist_ok=True)

    async def interactive_login(self) -> None:
        """Open a headed browser with the persistent profile so the user can sign in once."""
        from playwright.async_api import async_playwright

        console.print(
            f"[bold cyan]Opening {self.platform.value.upper()} login browser[/bold cyan] "
            f"(profile: {self.profile_dir})"
        )
        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=False,
                viewport={"width": 1280, "height": 900},
                locale="id-ID",
            )
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(self.login_url, wait_until="domcontentloaded")
            console.print(
                "[yellow]Please sign in manually in the browser window (solve any 2FA/CAPTCHA if shown).[/yellow]"
            )
            await asyncio.to_thread(
                input,
                f"Press Enter here once {self.platform.value} login is complete to save session cookies...",
            )
            await context.close()
        console.print(f"[green]Saved {self.platform.value} browser session.[/green]")

    async def scrape(
        self,
        *,
        max_items: int = 500,
        headed: bool = True,
        resume: bool = True,
    ) -> int:
        """Run platform scrape with persistent session, checkpoints, and polite delays."""
        from playwright.async_api import async_playwright

        run_id = self.db.start_scrape_run(
            self.platform,
            "headed" if headed else "headless",
        )
        total_saved = 0
        try:
            async with async_playwright() as p:
                context = await p.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    headless=not headed,
                    viewport={"width": 1366, "height": 900},
                    locale="id-ID",
                )
                try:
                    total_saved = await self._scrape_context(
                        context=context,
                        max_items=max_items,
                        headed=headed,
                        resume=resume,
                    )
                finally:
                    await context.close()
            self.db.finish_scrape_run(run_id, "completed", total_saved)
        except ChallengeOrLoginRequired as exc:
            self.db.finish_scrape_run(run_id, "paused_for_user", total_saved, str(exc))
            raise
        except Exception as exc:
            self.db.finish_scrape_run(run_id, "failed", total_saved, str(exc))
            raise
        return total_saved

    @abstractmethod
    async def _scrape_context(
        self,
        *,
        context: Any,
        max_items: int,
        headed: bool,
        resume: bool,
    ) -> int:
        """Platform-specific scraping implementation."""

    async def check_for_challenge_or_login(
        self,
        page: Any,
        *,
        headed: bool,
        source_key: str,
        cursor_json: dict[str, Any],
        items_collected: int,
    ) -> None:
        """Detect login walls or CAPTCHA challenges.

        Never attempts to solve or bypass a CAPTCHA. Instead, persists checkpoint state
        and asks the user to intervene in headed mode (or raises in headless mode).
        """
        current_url = (page.url or "").lower()
        is_login_wall = any(pat in current_url for pat in LOGIN_WALL_URL_PATTERNS)

        has_captcha_frame = False
        try:
            has_captcha_frame = (
                await page.locator(
                    "iframe[src*='recaptcha'], iframe[src*='hcaptcha'], iframe[src*='challenges.cloudflare.com']"
                ).count()
                > 0
            )
        except Exception:
            has_captcha_frame = False

        body_sample = ""
        try:
            body_sample = (await page.locator("body").inner_text(timeout=1500)).lower()[:1200]
        except Exception:
            body_sample = ""

        has_marker = any(marker in body_sample for marker in CHALLENGE_TEXT_MARKERS)

        if not (is_login_wall or has_captcha_frame or has_marker):
            return

        self.save_checkpoint(source_key, cursor_json, items_collected)
        reason = "login wall" if is_login_wall else "security check / CAPTCHA"

        if not headed:
            raise ChallengeOrLoginRequired(
                f"{self.platform.value} encountered a {reason} at {page.url}. "
                f"Checkpoint saved ({items_collected} items). Re-run with `--headed --resume` "
                f"or run `tmm-sentiment login --platform {self.platform.value}`."
            )

        console.print(
            f"\n[bold yellow]Paused ({self.platform.value}): detected {reason} at {page.url}.[/bold yellow]\n"
            "Checkpoint saved. Complete the login/verification manually in the browser window."
        )
        await asyncio.to_thread(
            input,
            "Press Enter to resume scraping once you are past the prompt (or Ctrl+C to stop cleanly)...",
        )

    async def human_delay(self) -> None:
        """Sleep a randomized human-like delay between page interactions."""
        lo = min(self.config.scraper.min_delay_seconds, self.config.scraper.max_delay_seconds)
        hi = max(self.config.scraper.min_delay_seconds, self.config.scraper.max_delay_seconds)
        await asyncio.sleep(random.uniform(lo, hi))

    def load_checkpoint(self, source_key: str) -> ScrapeCheckpoint | None:
        return self.db.load_checkpoint(self.platform, source_key)

    def save_checkpoint(
        self,
        source_key: str,
        cursor_json: dict[str, Any],
        items_collected: int,
    ) -> None:
        self.db.save_checkpoint(
            ScrapeCheckpoint(
                platform=self.platform,
                source_key=source_key,
                cursor_json=cursor_json,
                items_collected=items_collected,
            )
        )

    def flush_posts(self, posts: list[RawPost]) -> int:
        """Deduplicate within batch and upsert to SQLite. Returns count of newly inserted rows."""
        if not posts:
            return 0
        deduped: dict[str, RawPost] = {}
        for post in posts:
            if not post.text or not post.native_id:
                continue
            deduped[post.id] = post
        inserted, _ = self.db.upsert_posts(list(deduped.values()))
        return inserted
