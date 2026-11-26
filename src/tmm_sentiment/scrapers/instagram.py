"""Instagram Playwright scraper and GraphQL/REST payload parser."""

from __future__ import annotations

import hashlib
import re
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

SHORTCODE_RE = re.compile(r"/p/([A-Za-z0-9_-]+)|/reel/([A-Za-z0-9_-]+)")


def _extract_caption(node: dict[str, Any]) -> str:
    cap = node.get("caption")
    if isinstance(cap, dict) and cap.get("text"):
        return str(cap["text"])
    if isinstance(cap, str) and cap:
        return cap
    edge_cap = node.get("edge_media_to_caption")
    if isinstance(edge_cap, dict):
        edges = edge_cap.get("edges") or []
        if edges and isinstance(edges[0], dict):
            text = (edges[0].get("node") or {}).get("text")
            if text:
                return str(text)
    return ""


def _build_ig_comment(
    comment: dict[str, Any],
    *,
    parent_id: str | None,
    source_query: str,
    config: AppConfig,
) -> RawPost | None:
    text = str(comment.get("text") or "").strip()
    cid = str(comment.get("pk") or comment.get("id") or "").strip()
    if not text or not cid:
        return None
    user = comment.get("user") or comment.get("owner") or {}
    author = str(user.get("username") or "")
    ts = parse_timestamp(
        comment.get("created_at_utc") or comment.get("created_at") or comment.get("taken_at")
    )
    likes = (
        comment.get("comment_like_count")
        or (comment.get("edge_liked_by") or {}).get("count")
        or 0
    )
    return build_raw_post(
        platform=Platform.INSTAGRAM,
        native_id=f"comment_{cid}",
        parent_native_id=parent_id or (str(comment["media_id"]) if comment.get("media_id") else None),
        post_type=PostType.COMMENT,
        source_query=source_query,
        author_handle=author,
        text=text,
        published_at=ts,
        likes_count=int(likes or 0),
        config=config,
        raw_json=comment,
    )


def parse_instagram_graphql_payload(
    payload: Any,
    source_query: str,
    config: AppConfig,
    default_parent_native_id: str | None = None,
) -> list[RawPost]:
    """Extract Instagram posts and comments from intercepted GraphQL/v1 JSON payloads."""
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        data_keys = set(payload["data"].keys())
        if data_keys & {
            "xdt_api__v1__feed__timeline__connection",
            "xdt_api__v1__feed__reels_tray",
            "xdt_api__v1__feed__reels_tray_connection",
        }:
            return []

    collected: dict[str, RawPost] = {}

    def _store(item: RawPost | None) -> None:
        if not item:
            return
        prev = collected.get(item.id)
        if prev is None or (item.parent_native_id and not prev.parent_native_id):
            collected[item.id] = item

    for node in walk_json_dicts(payload):
        # 1. Explicit comments arrays (v1/media/*/comments or preview comments)
        for list_key in ("comments", "preview_comments"):
            if isinstance(node.get(list_key), list):
                media_parent = str(node.get("media_id") or "") or default_parent_native_id
                for c_item in node[list_key]:
                    if isinstance(c_item, dict):
                        _store(
                            _build_ig_comment(
                                c_item,
                                parent_id=media_parent,
                                source_query=source_query,
                                config=config,
                            )
                        )

        # 2. GraphQL comment edges & modern *comment*connection containers
        parent_code = str(node.get("shortcode") or node.get("code") or "") or default_parent_native_id
        for edge_key in ("edge_media_to_parent_comment", "edge_media_to_comment"):
            edge_container = node.get(edge_key)
            if isinstance(edge_container, dict) and isinstance(edge_container.get("edges"), list):
                for edge in edge_container["edges"]:
                    c_node = edge.get("node") if isinstance(edge, dict) else None
                    if isinstance(c_node, dict):
                        _store(
                            _build_ig_comment(
                                c_node,
                                parent_id=parent_code,
                                source_query=source_query,
                                config=config,
                            )
                        )

        for k, v in node.items():
            k_low = k.lower()
            if (
                "comment" in k_low
                and "connection" in k_low
                and isinstance(v, dict)
                and isinstance(v.get("edges"), list)
            ):
                for edge in v["edges"]:
                    c_node = edge.get("node") if isinstance(edge, dict) else None
                    if isinstance(c_node, dict):
                        _store(
                            _build_ig_comment(
                                c_node,
                                parent_id=parent_code,
                                source_query=source_query,
                                config=config,
                            )
                        )

        # 3. Single comment object shape
        if (
            "text" in node
            and "caption" not in node
            and ("pk" in node or "id" in node)
            and any(
                marker in node
                for marker in (
                    "comment_like_count",
                    "parent_comment_id",
                    "child_comment_count",
                    "has_liked_comment",
                    "did_report_as_spam",
                )
            )
        ):
            _store(
                _build_ig_comment(
                    node,
                    parent_id=default_parent_native_id,
                    source_query=source_query,
                    config=config,
                )
            )
            continue

        # 4. Post / Reel media object
        shortcode = node.get("code") or node.get("shortcode")
        pk = node.get("pk") or node.get("id")
        caption_text = _extract_caption(node)
        if (shortcode or pk) and caption_text and ("taken_at" in node or "taken_at_timestamp" in node or "edge_media_to_caption" in node):
            native_id = str(shortcode or pk)
            if default_parent_native_id and native_id != default_parent_native_id:
                continue
            user_obj = node.get("user") or node.get("owner") or {}
            author = str(user_obj.get("username") or "")
            ts = parse_timestamp(node.get("taken_at") or node.get("taken_at_timestamp"))
            likes = (
                node.get("like_count")
                or (node.get("edge_liked_by") or {}).get("count")
                or (node.get("edge_media_preview_like") or {}).get("count")
                or 0
            )
            replies = (
                node.get("comment_count")
                or (node.get("edge_media_to_comment") or {}).get("count")
                or (node.get("edge_media_to_parent_comment") or {}).get("count")
                or 0
            )
            url = f"https://www.instagram.com/p/{shortcode}/" if shortcode else ""
            post = build_raw_post(
                platform=Platform.INSTAGRAM,
                native_id=native_id,
                post_type=PostType.POST,
                source_query=source_query,
                author_handle=author,
                text=caption_text,
                published_at=ts,
                url=url,
                likes_count=int(likes or 0),
                replies_count=int(replies or 0),
                config=config,
                raw_json=node,
            )
            collected[post.id] = post

    return list(collected.values())


class InstagramScraper(BasePlaywrightScraper):
    platform = Platform.INSTAGRAM
    login_url = "https://www.instagram.com/accounts/login/"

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
        captured_shortcodes: list[str] = [
            nid
            for nid, _ in self.db.list_posts_for_comment_harvest(Platform.INSTAGRAM, limit=200)
        ]
        active_query = ""
        active_parent: str | None = None
        pending_posts: list[RawPost] = []

        def _collect_parsed(parsed: list[RawPost]) -> None:
            for p in parsed:
                pending_posts.append(p)
                if p.post_type == PostType.POST and p.native_id not in captured_shortcodes:
                    captured_shortcodes.append(p.native_id)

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
                        parse_instagram_graphql_payload(
                            payload,
                            source_query=active_query,
                            config=self.config,
                            default_parent_native_id=active_parent,
                        )
                    )

        async def extract_dom_comments(shortcode: str) -> list[RawPost]:
            js = """
            () => {
                const skipNav = ['/p/', '/reel/', '/explore/', '/accounts/', '/stories/', '/direct/'];
                const noise = new Set(['reply', 'balas', 'see translation', 'lihat terjemahan', 'edited', 'diedit', 'hide replies', 'sembunyikan balasan']);
                const results = [];
                const seen = new Set();
                const root = document.querySelector('main') || document.body;
                const times = root.querySelectorAll('time[datetime]');
                for (const t of times) {
                    const dt = t.getAttribute('datetime') || '';
                    let box = t.parentElement;
                    let author = '';
                    let foundContainer = null;
                    for (let depth = 0; depth < 6 && box; depth++) {
                        if (box.querySelector('h1')) {
                            foundContainer = null;
                            break;
                        }
                        const links = box.querySelectorAll('a[href^="/"]');
                        for (const a of links) {
                            const href = a.getAttribute('href') || '';
                            if (skipNav.some(p => href.startsWith(p))) continue;
                            const m = href.match(/^\\/([A-Za-z0-9._]+)\\/?$/);
                            if (m) {
                                author = m[1];
                                break;
                            }
                        }
                        if (author && box.querySelectorAll('span[dir="auto"]').length >= 1) {
                            foundContainer = box;
                            break;
                        }
                        box = box.parentElement;
                    }
                    if (!foundContainer || !author) continue;
                    const parts = [];
                    for (const sp of foundContainer.querySelectorAll('span[dir="auto"]')) {
                        if (sp.closest('a')) continue;
                        const txt = (sp.innerText || '').trim();
                        if (!txt || txt === author) continue;
                        const low = txt.toLowerCase();
                        if (noise.has(low)) continue;
                        if (/^\\d+\\s*(likes?|suka|w|d|h|m|s|minggu|hari|jam|menit)$/i.test(low)) continue;
                        if (/^(view|lihat)\\s+(all|semua|\\d+)/i.test(low)) continue;
                        if (!parts.includes(txt)) parts.push(txt);
                    }
                    const text = parts.join(' ').trim();
                    if (!text || text.length < 2) continue;
                    const key = author + '::' + text;
                    if (seen.has(key)) continue;
                    seen.add(key);
                    results.push({author, dt, text});
                }
                return results;
            }
            """
            try:
                rows = await page.evaluate(js)
            except Exception:
                return []
            extracted: list[RawPost] = []
            max_c = self.config.scraper.max_comments_per_post
            for row in (rows or [])[:max_c]:
                author = str(row.get("author") or "").strip()
                text = str(row.get("text") or "").strip()
                dt_str = str(row.get("dt") or "").strip()
                if not text:
                    continue
                cid = hashlib.sha1(f"{shortcode}:{author}:{text}".encode()).hexdigest()[:16]
                extracted.append(
                    build_raw_post(
                        platform=Platform.INSTAGRAM,
                        native_id=f"ig_dom_c_{cid}",
                        parent_native_id=shortcode,
                        post_type=PostType.COMMENT,
                        source_query=f"post_comments:{shortcode}",
                        author_handle=author,
                        text=text,
                        published_at=parse_timestamp(dt_str),
                        url=f"https://www.instagram.com/p/{shortcode}/",
                        config=self.config,
                        raw_json=row,
                    )
                )
            return extracted

        async def handle_response(response: Any) -> None:
            if not active_query:
                return
            url = response.url
            if "graphql" not in url and "/api/v1/" not in url:
                return
            if any(skip in url for skip in ("/feed/timeline", "/feed/reels_tray", "/stories/", "/direct_v2/")):
                return
            try:
                body = await response.text()
            except Exception:
                return
            for payload in parse_json_payload_variants(body):
                _collect_parsed(
                    parse_instagram_graphql_payload(
                        payload,
                        source_query=active_query,
                        config=self.config,
                        default_parent_native_id=active_parent,
                    )
                )

        page.on("response", handle_response)

        targets: list[tuple[str, str]] = []
        seen_target_keys: set[str] = set()
        for handle in self.config.platforms.official_handles.get("instagram", []):
            clean = handle.lstrip("@").strip()
            key = f"official:{clean}"
            if clean and key not in seen_target_keys:
                seen_target_keys.add(key)
                targets.append((key, f"https://www.instagram.com/{clean}/"))
        for kw in self.config.platforms.search_keywords:
            tag = kw.lstrip("#").replace(" ", "").lower()
            key = f"tag:{tag}"
            if tag and key not in seen_target_keys:
                seen_target_keys.add(key)
                targets.append((key, f"https://www.instagram.com/explore/tags/{quote(tag)}/"))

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

            for scroll_idx in range(self.config.scraper.max_scrolls_per_query):
                if total_inserted >= discovery_cap:
                    break
                # DOM link discovery for post permalinks
                links = await page.locator("a[href*='/p/'], a[href*='/reel/']").all()
                for link in links[:40]:
                    href = await link.get_attribute("href") or ""
                    m = SHORTCODE_RE.search(href)
                    if m:
                        sc = m.group(1) or m.group(2)
                        if sc and sc not in captured_shortcodes:
                            captured_shortcodes.append(sc)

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

        # Visit discovered posts (prioritizing official/most-replied) to harvest comments
        for shortcode in captured_shortcodes:
            if total_inserted >= max_items:
                break
            comment_key = f"post_comments:{shortcode}"
            ckpt = self.load_checkpoint(comment_key) if resume else None
            if ckpt and ckpt.cursor_json.get("completed"):
                continue

            active_query = comment_key
            active_parent = shortcode
            post_url = f"https://www.instagram.com/p/{shortcode}/"
            await page.goto(post_url, wait_until="domcontentloaded")
            await self.human_delay()
            await self.check_for_challenge_or_login(
                page,
                headed=headed,
                source_key=comment_key,
                cursor_json={"url": post_url, "completed": False},
                items_collected=total_inserted,
            )
            await extract_embedded_json()

            for _ in range(5):
                if total_inserted >= max_items:
                    break
                # Gently scroll comment list container to trigger lazy GraphQL comment pagination
                try:
                    await page.evaluate(
                        """() => {
                            for (const ul of document.querySelectorAll('main ul')) {
                                if (ul.scrollHeight > ul.clientHeight) {
                                    ul.scrollTop = ul.scrollHeight;
                                }
                            }
                        }"""
                    )
                except Exception:
                    pass

                # Click "Load more comments" / "View all" controls if visible
                btn = page.locator(
                    "svg[aria-label*='Load more'], svg[aria-label*='Muat komentar'], "
                    "button:has-text('Load more'), button:has-text('Muat komentar'), "
                    "span:has-text('View all'), span:has-text('Lihat semua')"
                ).first
                if await btn.count() > 0:
                    try:
                        await btn.click(timeout=2000)
                        await self.human_delay()
                    except Exception:
                        break
                else:
                    await self.human_delay()
                    break

            has_comments = any(p.post_type == PostType.COMMENT for p in pending_posts)
            if not has_comments:
                dom_comments = await extract_dom_comments(shortcode)
                pending_posts.extend(dom_comments)

            if pending_posts:
                total_inserted += self.flush_posts(pending_posts)
                pending_posts.clear()
            self.save_checkpoint(
                comment_key,
                {"url": post_url, "completed": total_inserted < max_items},
                total_inserted,
            )

        if pending_posts:
            total_inserted += self.flush_posts(pending_posts)
        return total_inserted
