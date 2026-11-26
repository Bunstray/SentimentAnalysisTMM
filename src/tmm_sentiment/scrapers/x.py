"""X (Twitter) Playwright scraper with edition-sliced date search and GraphQL parser."""

from __future__ import annotations

from datetime import timedelta
from typing import Any
from urllib.parse import quote

from tmm_sentiment.config import AppConfig
from tmm_sentiment.models import Platform, PostType, RawPost
from tmm_sentiment.scrapers.base import (
    BasePlaywrightScraper,
    build_raw_post,
    parse_json_payload_variants,
    parse_timestamp,
    walk_json_dicts,
)


def build_x_search_queries(config: AppConfig) -> list[tuple[str, str]]:
    """Build official handle queries and edition-sliced search queries for multi-year recall."""
    queries: list[tuple[str, str]] = []
    for handle in config.platforms.official_handles.get("x", []):
        clean = handle.lstrip("@").strip()
        queries.append((f"official:{clean}", f"from:{clean}"))

    edition_ranges: list[tuple[str, str, str]] = []
    for ed_key, ed_cfg in sorted(config.editions.items()):
        starts = [w.start for w in ed_cfg.windows.values()]
        ends = [w.end for w in ed_cfg.windows.values()]
        if starts and ends:
            since_str = min(starts).isoformat()
            until_str = (max(ends) + timedelta(days=1)).isoformat()
            edition_ranges.append((ed_key, since_str, until_str))

    for kw in config.platforms.search_keywords:
        term = f'"{kw}"' if " " in kw else kw
        for ed_key, since_str, until_str in edition_ranges:
            q_str = f"{term} since:{since_str} until:{until_str}"
            queries.append((f"x_search:{ed_key}:{kw}", q_str))

    return queries


def _unwrap_tweet_result(node: dict[str, Any]) -> dict[str, Any] | None:
    if node.get("__typename") == "TweetWithVisibilityResults" and isinstance(
        node.get("tweet"), dict
    ):
        node = node["tweet"]
    if isinstance(node.get("legacy"), dict) and "full_text" in node["legacy"]:
        return node
    return None


def _extract_x_handle(tweet_node: dict[str, Any]) -> str:
    user_res = ((tweet_node.get("core") or {}).get("user_results") or {}).get("result") or {}
    legacy_user = user_res.get("legacy") or {}
    core_user = user_res.get("core") or {}
    return str(legacy_user.get("screen_name") or core_user.get("screen_name") or "")


def parse_x_graphql_payload(
    payload: Any,
    source_query: str,
    config: AppConfig,
    default_parent_native_id: str | None = None,
) -> list[RawPost]:
    """Extract tweets and replies from X GraphQL SearchTimeline / UserTweets / TweetDetail payloads."""
    collected: dict[str, RawPost] = {}

    for node in walk_json_dicts(payload):
        tweet_node = _unwrap_tweet_result(node)
        if not tweet_node:
            continue

        legacy = tweet_node["legacy"]
        native_id = str(legacy.get("id_str") or tweet_node.get("rest_id") or "").strip()
        if not native_id:
            continue

        note_text = (
            ((tweet_node.get("note_tweet") or {}).get("note_tweet_results") or {})
            .get("result", {})
            .get("text")
        )
        text = str(note_text or legacy.get("full_text") or "").strip()
        if not text:
            continue

        author = _extract_x_handle(tweet_node)
        ts = parse_timestamp(legacy.get("created_at"))
        in_reply_to = legacy.get("in_reply_to_status_id_str")
        if not in_reply_to and default_parent_native_id and native_id != default_parent_native_id:
            in_reply_to = default_parent_native_id

        post_type = PostType.REPLY if in_reply_to else PostType.POST
        likes = int(legacy.get("favorite_count") or 0)
        replies = int(legacy.get("reply_count") or 0)
        reposts = int(legacy.get("retweet_count") or 0) + int(legacy.get("quote_count") or 0)
        url = f"https://x.com/{author or 'i'}/status/{native_id}"

        post = build_raw_post(
            platform=Platform.X,
            native_id=native_id,
            parent_native_id=str(in_reply_to) if in_reply_to else None,
            post_type=post_type,
            source_query=source_query,
            author_handle=author,
            text=text,
            published_at=ts,
            url=url,
            likes_count=likes,
            replies_count=replies,
            reposts_count=reposts,
            config=config,
            raw_json=tweet_node,
        )
        collected[post.id] = post

    return list(collected.values())


class XScraper(BasePlaywrightScraper):
    platform = Platform.X
    login_url = "https://x.com/i/flow/login"

    async def _scrape_context(
        self,
        *,
        context: Any,
        max_items: int,
        headed: bool,
        resume: bool,
    ) -> int:
        page = context.pages[0] if context.pages else await context.new_page()
        total_inserted = 0
        pending_posts: list[RawPost] = []
        detail_targets: list[tuple[str, str]] = []
        active_query = ""
        active_parent: str | None = None

        async def handle_response(response: Any) -> None:
            url = response.url
            if "/i/api/graphql/" not in url and "SearchTimeline" not in url and "TweetDetail" not in url:
                return
            try:
                body = await response.text()
            except Exception:
                return
            for payload in parse_json_payload_variants(body):
                parsed = parse_x_graphql_payload(
                    payload,
                    source_query=active_query,
                    config=self.config,
                    default_parent_native_id=active_parent,
                )
                for p in parsed:
                    pending_posts.append(p)
                    if p.post_type == PostType.POST and p.replies_count > 0 and p.url:
                        pair = (p.native_id, p.url)
                        if pair not in detail_targets:
                            detail_targets.append(pair)

        page.on("response", handle_response)

        for source_key, query_str in build_x_search_queries(self.config):
            if total_inserted >= max_items:
                break
            ckpt = self.load_checkpoint(source_key) if resume else None
            if ckpt and ckpt.cursor_json.get("completed"):
                continue

            active_query = source_key
            active_parent = None
            search_url = f"https://x.com/search?q={quote(query_str)}&src=typed_query&f=live"
            await page.goto(search_url, wait_until="domcontentloaded")
            await self.human_delay()
            await self.check_for_challenge_or_login(
                page,
                headed=headed,
                source_key=source_key,
                cursor_json={"url": search_url, "completed": False},
                items_collected=total_inserted,
            )

            stagnant_scrolls = 0
            last_count = 0
            for scroll_idx in range(self.config.scraper.max_scrolls_per_query):
                if total_inserted >= max_items:
                    break
                await page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
                await self.human_delay()
                if pending_posts:
                    inserted = self.flush_posts(pending_posts)
                    total_inserted += inserted
                    pending_posts.clear()
                    self.save_checkpoint(
                        source_key,
                        {"url": search_url, "scroll": scroll_idx, "completed": False},
                        total_inserted,
                    )
                if total_inserted == last_count:
                    stagnant_scrolls += 1
                    if stagnant_scrolls >= 4:
                        break
                else:
                    stagnant_scrolls = 0
                    last_count = total_inserted

            self.save_checkpoint(source_key, {"url": search_url, "completed": True}, total_inserted)

        for tweet_id, tweet_url in detail_targets:
            if total_inserted >= max_items:
                break
            detail_key = f"tweet_replies:{tweet_id}"
            ckpt = self.load_checkpoint(detail_key) if resume else None
            if ckpt and ckpt.cursor_json.get("completed"):
                continue

            active_query = detail_key
            active_parent = tweet_id
            await page.goto(tweet_url, wait_until="domcontentloaded")
            await self.human_delay()
            for _ in range(5):
                await page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
                await self.human_delay()

            if pending_posts:
                total_inserted += self.flush_posts(pending_posts)
                pending_posts.clear()
            self.save_checkpoint(detail_key, {"url": tweet_url, "completed": True}, total_inserted)

        if pending_posts:
            total_inserted += self.flush_posts(pending_posts)
        return total_inserted
