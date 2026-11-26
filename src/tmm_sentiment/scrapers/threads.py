"""Threads Playwright scraper and GraphQL payload parser."""

from __future__ import annotations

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


def _extract_threads_post(
    post_obj: dict[str, Any],
    *,
    source_query: str,
    config: AppConfig,
    parent_native_id: str | None = None,
    force_reply: bool = False,
) -> RawPost | None:
    caption = post_obj.get("caption")
    text = ""
    if isinstance(caption, dict) and caption.get("text"):
        text = str(caption["text"])
    elif isinstance(post_obj.get("text"), str):
        text = str(post_obj["text"])
    text = text.strip()
    if not text:
        return None

    code = post_obj.get("code")
    pk = post_obj.get("pk") or post_obj.get("id")
    native_id = str(code or pk or "").strip()
    if not native_id:
        return None

    user = post_obj.get("user") or {}
    author = str(user.get("username") or "")
    ts = parse_timestamp(post_obj.get("taken_at"))
    tpa = post_obj.get("text_post_app_info") or {}

    reply_parent = parent_native_id
    if not reply_parent and tpa.get("reply_to_post_id"):
        reply_parent = str(tpa["reply_to_post_id"])
    is_reply = force_reply or bool(reply_parent and reply_parent != native_id) or bool(
        tpa.get("is_reply")
    )

    likes = int(post_obj.get("like_count") or 0)
    replies = int(tpa.get("direct_reply_count") or 0)
    reposts = int(tpa.get("repost_count") or 0) + int(tpa.get("quote_count") or 0)
    url = (
        f"https://www.threads.net/@{author}/post/{code}"
        if author and code
        else ""
    )

    return build_raw_post(
        platform=Platform.THREADS,
        native_id=native_id,
        parent_native_id=reply_parent if is_reply and reply_parent != native_id else None,
        post_type=PostType.REPLY if is_reply else PostType.POST,
        source_query=source_query,
        author_handle=author,
        text=text,
        published_at=ts,
        url=url,
        likes_count=likes,
        replies_count=replies,
        reposts_count=reposts,
        config=config,
        raw_json=post_obj,
    )


def parse_threads_graphql_payload(
    payload: Any,
    source_query: str,
    config: AppConfig,
    default_parent_native_id: str | None = None,
) -> list[RawPost]:
    """Extract Threads posts and replies from GraphQL JSON payloads."""
    collected: dict[str, RawPost] = {}
    seen_post_obj_ids: set[int] = set()

    for node in walk_json_dicts(payload):
        if isinstance(node.get("thread_items"), list):
            items = node["thread_items"]
            root_id = default_parent_native_id
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                post_obj = item.get("post") if isinstance(item.get("post"), dict) else item
                if not isinstance(post_obj, dict):
                    continue
                seen_post_obj_ids.add(id(post_obj))
                item_id = str(post_obj.get("code") or post_obj.get("pk") or "")
                if idx == 0 and not root_id and item_id:
                    root_id = item_id
                    parsed = _extract_threads_post(
                        post_obj,
                        source_query=source_query,
                        config=config,
                    )
                else:
                    is_reply = bool(root_id and item_id and item_id != root_id)
                    parsed = _extract_threads_post(
                        post_obj,
                        source_query=source_query,
                        config=config,
                        parent_native_id=root_id if is_reply else None,
                        force_reply=is_reply,
                    )
                if parsed:
                    collected[parsed.id] = parsed
            continue

        if id(node) in seen_post_obj_ids:
            continue

        if "text_post_app_info" in node and ("code" in node or "pk" in node):
            item_id = str(node.get("code") or node.get("pk") or "")
            is_reply = bool(
                default_parent_native_id and item_id and item_id != default_parent_native_id
            )
            parsed = _extract_threads_post(
                node,
                source_query=source_query,
                config=config,
                parent_native_id=default_parent_native_id if is_reply else None,
                force_reply=is_reply,
            )
            if parsed:
                collected[parsed.id] = parsed

    return list(collected.values())


class ThreadsScraper(BasePlaywrightScraper):
    platform = Platform.THREADS
    login_url = "https://www.threads.net/login"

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
        discovered_threads: list[tuple[str, str]] = [
            pair
            for pair in self.db.list_posts_for_comment_harvest(Platform.THREADS, limit=200)
            if pair[1]
        ]
        active_query = ""
        active_parent: str | None = None

        def _collect_parsed(parsed: list[RawPost]) -> None:
            for p in parsed:
                pending_posts.append(p)
                if p.post_type == PostType.POST and p.url:
                    pair = (p.native_id, p.url)
                    if pair not in discovered_threads:
                        discovered_threads.append(pair)

        async def extract_embedded_json() -> None:
            try:
                scripts = await page.evaluate(
                    "() => Array.from(document.querySelectorAll('script[type=\"application/json\"]')).map(s => s.textContent || '')"
                )
            except Exception:
                return
            for raw_script in scripts or []:
                for payload in parse_json_payload_variants(raw_script):
                    _collect_parsed(
                        parse_threads_graphql_payload(
                            payload,
                            source_query=active_query,
                            config=self.config,
                            default_parent_native_id=active_parent,
                        )
                    )

        async def handle_response(response: Any) -> None:
            if not active_query:
                return
            if "graphql" not in response.url and "/api/" not in response.url:
                return
            try:
                body = await response.text()
            except Exception:
                return
            for payload in parse_json_payload_variants(body):
                _collect_parsed(
                    parse_threads_graphql_payload(
                        payload,
                        source_query=active_query,
                        config=self.config,
                        default_parent_native_id=active_parent,
                    )
                )

        page.on("response", handle_response)

        targets: list[tuple[str, str]] = []
        for handle in self.config.platforms.official_handles.get("threads", []):
            clean = handle.lstrip("@").strip()
            targets.append((f"official:{clean}", f"https://www.threads.net/@{clean}"))
        for kw in self.config.platforms.search_keywords:
            targets.append(
                (
                    f"search:{kw}",
                    f"https://www.threads.net/search?q={quote(kw)}&serp_type=default",
                )
            )

        discovery_cap = min(max_items, max(20, max_items // 2))

        for source_key, url in targets:
            if total_inserted >= discovery_cap:
                break
            ckpt = self.load_checkpoint(source_key) if resume else None
            if ckpt and ckpt.cursor_json.get("completed"):
                continue

            active_query = source_key
            active_parent = None
            await page.goto(url, wait_until="domcontentloaded")
            await self.human_delay()
            await self.check_for_challenge_or_login(
                page,
                headed=headed,
                source_key=source_key,
                cursor_json={"url": url, "completed": False},
                items_collected=total_inserted,
            )
            await extract_embedded_json()
            if pending_posts:
                total_inserted += self.flush_posts(pending_posts)
                pending_posts.clear()

            for scroll_idx in range(self.config.scraper.max_scrolls_per_query):
                if total_inserted >= discovery_cap:
                    break
                await page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
                await self.human_delay()
                if pending_posts:
                    total_inserted += self.flush_posts(pending_posts)
                    pending_posts.clear()
                    self.save_checkpoint(
                        source_key,
                        {"url": url, "scroll": scroll_idx, "completed": False},
                        total_inserted,
                    )

            self.save_checkpoint(
                source_key,
                {"url": url, "completed": total_inserted < discovery_cap},
                total_inserted,
            )

        for native_id, thread_url in discovered_threads:
            if total_inserted >= max_items:
                break
            detail_key = f"thread_replies:{native_id}"
            ckpt = self.load_checkpoint(detail_key) if resume else None
            if ckpt and ckpt.cursor_json.get("completed"):
                continue

            active_query = detail_key
            active_parent = native_id
            await page.goto(thread_url, wait_until="domcontentloaded")
            await self.human_delay()
            await extract_embedded_json()
            for _ in range(4):
                if total_inserted >= max_items:
                    break
                await page.evaluate("window.scrollBy(0, document.body.scrollHeight)")
                await self.human_delay()

            if pending_posts:
                total_inserted += self.flush_posts(pending_posts)
                pending_posts.clear()
            self.save_checkpoint(
                detail_key,
                {"url": thread_url, "completed": total_inserted < max_items},
                total_inserted,
            )

        if pending_posts:
            total_inserted += self.flush_posts(pending_posts)
        return total_inserted
