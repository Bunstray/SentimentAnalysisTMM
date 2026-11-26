"""Facebook Playwright scraper and GraphQL/DOM parser."""

from __future__ import annotations

import hashlib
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


def _fb_author(node: dict[str, Any]) -> str:
    actors = node.get("actors")
    if isinstance(actors, list) and actors and isinstance(actors[0], dict):
        actor = actors[0]
        url = str(actor.get("url") or "")
        if "facebook.com/" in url:
            slug = url.rstrip("/").split("/")[-1].split("?")[0]
            if slug and slug not in ("profile.php", "people"):
                return slug
        return str(actor.get("name") or "")
    author = node.get("author")
    if isinstance(author, dict):
        return str(author.get("name") or author.get("id") or "")
    return ""


def _fb_counts(feedback: dict[str, Any] | None) -> tuple[int, int, int]:
    if not isinstance(feedback, dict):
        return 0, 0, 0
    likes = (
        (feedback.get("reaction_count") or {}).get("count")
        or (feedback.get("reactors") or {}).get("count")
        or 0
    )
    replies = (
        feedback.get("total_comment_count")
        or (feedback.get("comments") or {}).get("total_count")
        or (feedback.get("comment_rendering_instance") or {})
        .get("comments", {})
        .get("total_count")
        or 0
    )
    reposts = (feedback.get("share_count") or {}).get("count") or 0
    return int(likes or 0), int(replies or 0), int(reposts or 0)


def _fb_creation_time(node: dict[str, Any]) -> Any:
    if node.get("creation_time") is not None:
        return node.get("creation_time")
    comet = node.get("comet_sections")
    if isinstance(comet, dict):
        ts_story = (comet.get("timestamp") or {}).get("story")
        if isinstance(ts_story, dict) and ts_story.get("creation_time") is not None:
            return ts_story.get("creation_time")
        ctx = comet.get("context_layout")
        if isinstance(ctx, dict):
            story_comet = (ctx.get("story") or {}).get("comet_sections") or {}
            metadata = story_comet.get("metadata")
            meta_items = metadata if isinstance(metadata, list) else [metadata]
            for item in meta_items:
                if not isinstance(item, dict):
                    continue
                for sub_key in ("story", "timestamp_story"):
                    sub = item.get(sub_key)
                    if isinstance(sub, dict) and sub.get("creation_time") is not None:
                        return sub.get("creation_time")
                if item.get("creation_time") is not None:
                    return item.get("creation_time")
    return None


def parse_facebook_graphql_payload(
    payload: Any,
    source_query: str,
    config: AppConfig,
    default_parent_native_id: str | None = None,
) -> list[RawPost]:
    """Extract Facebook posts and comments from Relay/GraphQL payloads."""
    collected: dict[str, RawPost] = {}
    posts_by_norm_text: dict[str, tuple[tuple[Any, ...], RawPost]] = {}

    for node in walk_json_dicts(payload):
        # 1. Comment object shape
        body = node.get("preferred_body") or node.get("body")
        if isinstance(body, dict) and isinstance(body.get("text"), str) and ("created_time" in node or "author" in node):
            text = body["text"].strip()
            cid = str(node.get("legacy_fbid") or node.get("id") or "").strip()
            if text and cid:
                author = _fb_author(node)
                ts = parse_timestamp(node.get("created_time"))
                likes, replies, reposts = _fb_counts(node.get("feedback"))
                comment = build_raw_post(
                    platform=Platform.FACEBOOK,
                    native_id=f"fb_comment_{cid}",
                    parent_native_id=default_parent_native_id,
                    post_type=PostType.COMMENT,
                    source_query=source_query,
                    author_handle=author,
                    text=text,
                    published_at=ts,
                    url=str(node.get("url") or ""),
                    likes_count=likes,
                    replies_count=replies,
                    reposts_count=reposts,
                    config=config,
                    raw_json=node,
                )
                collected[comment.id] = comment
            continue

        # 2. Post story shape (message.text)
        msg = node.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("text"), str):
            text = msg["text"].strip()
            if not text:
                continue
            creation_raw = _fb_creation_time(node)
            if (
                not node.get("post_id")
                and not node.get("story_fbid")
                and not node.get("actors")
                and creation_raw is None
            ):
                continue
            native_id = str(
                node.get("post_id")
                or node.get("story_fbid")
                or node.get("id")
                or ""
            ).strip()
            if not native_id:
                native_id = f"fb_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]}"
            author = _fb_author(node)
            ts = parse_timestamp(creation_raw)
            likes, replies, reposts = _fb_counts(node.get("feedback"))
            url = str(node.get("permalink_url") or node.get("wwwURL") or node.get("url") or "")
            post = build_raw_post(
                platform=Platform.FACEBOOK,
                native_id=native_id,
                post_type=PostType.POST,
                source_query=source_query,
                author_handle=author,
                text=text,
                published_at=ts,
                url=url,
                likes_count=likes,
                replies_count=replies,
                reposts_count=reposts,
                config=config,
                raw_json=node,
            )
            norm_text = " ".join(post.text.split())
            score = (
                post.native_id.isdigit(),
                bool(post.author_handle),
                post.published_at is not None,
                bool(post.url),
                post.likes_count + post.replies_count + post.reposts_count,
            )
            prev = posts_by_norm_text.get(norm_text)
            if prev is None or score > prev[0]:
                posts_by_norm_text[norm_text] = (score, post)

    for _, post in posts_by_norm_text.values():
        collected[post.id] = post

    return list(collected.values())


class FacebookScraper(BasePlaywrightScraper):
    platform = Platform.FACEBOOK
    login_url = "https://www.facebook.com/login"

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
        active_query = ""

        async def handle_response(response: Any) -> None:
            if not active_query:
                return
            if "/api/graphql/" not in response.url:
                return
            try:
                body = await response.text()
            except Exception:
                return
            for payload in parse_json_payload_variants(body):
                parsed = parse_facebook_graphql_payload(
                    payload,
                    source_query=active_query,
                    config=self.config,
                )
                pending_posts.extend(parsed)

        page.on("response", handle_response)

        targets: list[tuple[str, str]] = []
        for handle in self.config.platforms.official_handles.get("facebook", []):
            clean = handle.lstrip("@").strip()
            targets.append((f"official:{clean}", f"https://www.facebook.com/{clean}"))
        for kw in self.config.platforms.search_keywords:
            targets.append(
                (f"search:{kw}", f"https://www.facebook.com/search/posts/?q={quote(kw)}")
            )
        for idx, group_url in enumerate(self.config.platforms.facebook_groups):
            targets.append((f"fb_group:{idx}", group_url))

        for source_key, url in targets:
            if total_inserted >= max_items:
                break
            ckpt = self.load_checkpoint(source_key) if resume else None
            if ckpt and ckpt.cursor_json.get("completed"):
                continue

            active_query = source_key
            await page.goto(url, wait_until="domcontentloaded")
            await self.human_delay()
            await self.check_for_challenge_or_login(
                page,
                headed=headed,
                source_key=source_key,
                cursor_json={"url": url, "completed": False},
                items_collected=total_inserted,
            )

            try:
                scripts = await page.evaluate(
                    "() => Array.from(document.querySelectorAll('script[type=\"application/json\"]')).map(s => s.textContent || '')"
                )
            except Exception:
                scripts = []
            for raw_script in scripts or []:
                for payload in parse_json_payload_variants(raw_script):
                    pending_posts.extend(
                        parse_facebook_graphql_payload(
                            payload,
                            source_query=active_query,
                            config=self.config,
                        )
                    )
            if pending_posts:
                total_inserted += self.flush_posts(pending_posts)
                pending_posts.clear()

            for scroll_idx in range(self.config.scraper.max_scrolls_per_query):
                if total_inserted >= max_items:
                    break
                # Expand visible comments buttons carefully
                try:
                    see_more = page.locator(
                        "div[role='button']:has-text('View more comments'), "
                        "div[role='button']:has-text('Lihat komentar lainnya')"
                    )
                    btn_count = min(3, await see_more.count())
                    for idx in range(btn_count):
                        try:
                            await see_more.nth(idx).click(timeout=1500)
                        except Exception:
                            break
                except Exception:
                    pass

                # Semantic DOM fallback for articles if GraphQL did not yield items
                if not pending_posts:
                    try:
                        articles = await page.locator("div[role='article']").all()
                        for art in articles[:15]:
                            raw_text = (await art.inner_text(timeout=1000)).strip()
                            if len(raw_text) < 25:
                                continue
                            if "tugu muda" not in raw_text.lower() and "tmm" not in raw_text.lower() and not source_key.startswith("official:"):
                                continue
                            dom_id = f"fb_dom_{hashlib.sha1(raw_text.encode('utf-8')).hexdigest()[:16]}"
                            pending_posts.append(
                                build_raw_post(
                                    platform=Platform.FACEBOOK,
                                    native_id=dom_id,
                                    source_query=source_key,
                                    author_handle=source_key.split(":", 1)[1] if source_key.startswith("official:") else "",
                                    text=raw_text[:2000],
                                    config=self.config,
                                )
                            )
                    except Exception:
                        pass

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
                {"url": url, "completed": total_inserted < max_items},
                total_inserted,
            )

        if pending_posts:
            total_inserted += self.flush_posts(pending_posts)
        return total_inserted
