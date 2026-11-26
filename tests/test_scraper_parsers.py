"""Unit tests for IG, Threads, X, and Facebook payload parsers and challenge guard."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tmm_sentiment.config import load_config
from tmm_sentiment.db import Database
from tmm_sentiment.models import Edition, LifecyclePhase, Platform, PostType
from tmm_sentiment.scrapers.base import (
    ChallengeOrLoginRequired,
    parse_json_payload_variants,
)
from tmm_sentiment.scrapers.facebook import parse_facebook_graphql_payload
from tmm_sentiment.scrapers.instagram import parse_instagram_graphql_payload
from tmm_sentiment.scrapers.threads import parse_threads_graphql_payload
from tmm_sentiment.scrapers.x import XScraper, build_x_search_queries, parse_x_graphql_payload


def test_parse_instagram_graphql_posts_and_comments() -> None:
    cfg = load_config()
    payload = {
        "data": {
            "xdt_api__v1__feed__user_timeline_graphql_connection": {
                "edges": [
                    {
                        "node": {
                            "code": "IG_TMM_2025",
                            "pk": "999001",
                            "taken_at": 1744513200,  # 2025-04-13 UTC
                            "user": {"username": "tugumudamarathon"},
                            "caption": {"text": "Selamat finis TMM 2025!"},
                            "like_count": 1200,
                            "comment_count": 45,
                            "edge_media_to_parent_comment": {
                                "edges": [
                                    {
                                        "node": {
                                            "id": "c_1",
                                            "text": "WS mantap banget tahun ini!",
                                            "created_at": 1744516800,
                                            "owner": {"username": "runner_smg"},
                                            "edge_liked_by": {"count": 18},
                                        }
                                    }
                                ]
                            },
                        }
                    }
                ]
            }
        }
    }

    posts = parse_instagram_graphql_payload(payload, source_query="official:tugumudamarathon", config=cfg)
    assert len(posts) == 2

    official = [p for p in posts if p.post_type == PostType.POST][0]
    comment = [p for p in posts if p.post_type == PostType.COMMENT][0]

    assert official.is_official_post is True
    assert official.native_id == "IG_TMM_2025"
    assert official.posted_edition == Edition.Y2025
    assert official.posted_phase == LifecyclePhase.RACE_DAY

    assert comment.is_official_post is False
    assert comment.resolved_parent_post_id() == official.id
    assert comment.likes_count == 18


def test_parse_threads_graphql_thread_and_reply() -> None:
    cfg = load_config()
    cfg.platforms.official_handles["threads"] = ["tugumudamarathon"]
    payload = {
        "data": {
            "thread_items": [
                {
                    "post": {
                        "code": "TH_ROOT_1",
                        "pk": "5001",
                        "taken_at": 1762743600,
                        "user": {"username": "tugumudamarathon"},
                        "caption": {"text": "TMM 2026 buka kategori 42K!"},
                        "like_count": 400,
                        "text_post_app_info": {"direct_reply_count": 12, "repost_count": 30},
                    }
                },
                {
                    "post": {
                        "code": "TH_REP_2",
                        "pk": "5002",
                        "taken_at": 1762747200,
                        "user": {"username": "pelari_jateng"},
                        "caption": {"text": "Akhirnya ada Full Marathon di Semarang!"},
                        "like_count": 55,
                        "text_post_app_info": {"direct_reply_count": 1, "repost_count": 3},
                    }
                },
            ]
        }
    }

    posts = parse_threads_graphql_payload(payload, source_query="official:tugumudamarathon", config=cfg)
    assert len(posts) == 2
    root = [p for p in posts if p.native_id == "TH_ROOT_1"][0]
    reply = [p for p in posts if p.native_id == "TH_REP_2"][0]
    assert root.is_official_post is True
    assert root.post_type == PostType.POST
    assert reply.post_type == PostType.REPLY
    assert reply.resolved_parent_post_id() == root.id


def test_parse_x_graphql_and_multi_year_queries() -> None:
    cfg = load_config()
    queries = build_x_search_queries(cfg)
    # Includes official handle + edition-sliced windows across 2024, 2025, 2026, 2027
    joined = "\n".join(q for _, q in queries)
    assert "from:tugumudamarathon" in joined
    assert "since:2023-11-01 until:2024-08-01" in joined
    assert "since:2025-08-01 until:2026-08-01" in joined
    assert "since:2026-08-01 until:2027-08-01" in joined

    payload = {
        "data": {
            "search_by_raw_query": {
                "search_timeline": {
                    "timeline": {
                        "instructions": [
                            {
                                "entries": [
                                    {
                                        "content": {
                                            "itemContent": {
                                                "tweet_results": {
                                                    "result": {
                                                        "__typename": "TweetWithVisibilityResults",
                                                        "tweet": {
                                                            "rest_id": "179201",
                                                            "core": {
                                                                "user_results": {
                                                                    "result": {
                                                                        "legacy": {"screen_name": "runner_x"}
                                                                    }
                                                                }
                                                            },
                                                            "note_tweet": {
                                                                "note_tweet_results": {
                                                                    "result": {
                                                                        "text": "Review panjang TMM 2024: WS KM 7 habis total."
                                                                    }
                                                                }
                                                            },
                                                            "legacy": {
                                                                "id_str": "179201",
                                                                "full_text": "Review panjang...",
                                                                "created_at": "Sun May 19 03:30:00 +0000 2024",
                                                                "favorite_count": 321,
                                                                "reply_count": 14,
                                                                "retweet_count": 45,
                                                                "quote_count": 5,
                                                            },
                                                        },
                                                    }
                                                }
                                            }
                                        }
                                    }
                                ]
                            }
                        ]
                    }
                }
            }
        }
    }

    tweets = parse_x_graphql_payload(payload, source_query="x_search:2024", config=cfg)
    assert len(tweets) == 1
    tw = tweets[0]
    assert tw.platform == Platform.X
    assert tw.text.startswith("Review panjang TMM 2024")
    assert tw.reposts_count == 50
    assert tw.posted_edition == Edition.Y2024
    assert tw.posted_phase == LifecyclePhase.RACE_DAY


def test_parse_facebook_for_prefix_jsonl_and_comments() -> None:
    cfg = load_config()
    raw_body = (
        'for (;;);\n'
        '{"data":{"node":{"post_id":"fb_777","creation_time":1777176000,"actors":[{"name":"Warga Semarang","url":"https://www.facebook.com/warga.smg"}],"message":{"text":"Pandanaran macet tapi Dishub sigap ngarahin."},"feedback":{"reaction_count":{"count":42},"total_comment_count":5,"share_count":{"count":2}}}}}\n'
        '{"data":{"node":{"legacy_fbid":"888","created_time":1777179600,"author":{"name":"Pelari 42K"},"preferred_body":{"text":"Setuju, petugas kali ini responsif!"},"feedback":{"reactors":{"count":11}}}}}\n'
    )
    payloads = parse_json_payload_variants(raw_body)
    assert len(payloads) == 2

    all_posts = []
    for pl in payloads:
        all_posts.extend(
            parse_facebook_graphql_payload(
                pl,
                source_query="search:Tugu Muda Marathon",
                config=cfg,
                default_parent_native_id="fb_777",
            )
        )
    assert len(all_posts) == 2
    post = [p for p in all_posts if p.post_type == PostType.POST][0]
    comment = [p for p in all_posts if p.post_type == PostType.COMMENT][0]
    assert post.likes_count == 42
    assert post.reposts_count == 2
    assert comment.resolved_parent_post_id() == post.id


def test_challenge_or_login_wall_pauses_and_saves_checkpoint(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.scraper.profiles_dir = str(tmp_path / "profiles")
    db = Database(tmp_path / "challenge.db")
    scraper = XScraper(config=cfg, db=db)

    class FakeLocator:
        def __init__(self, count_val: int = 0, text_val: str = "") -> None:
            self._count = count_val
            self._text = text_val

        async def count(self) -> int:
            return self._count

        async def inner_text(self, timeout: int = 1500) -> str:
            return self._text

    class FakePage:
        url = "https://x.com/i/flow/login"

        def locator(self, selector: str) -> FakeLocator:
            if "iframe" in selector:
                return FakeLocator(count_val=1)
            return FakeLocator(text_val="Please verify you are human")

    with pytest.raises(ChallengeOrLoginRequired):
        asyncio.run(
            scraper.check_for_challenge_or_login(
                FakePage(),
                headed=False,
                source_key="x_search:2024",
                cursor_json={"scroll": 4},
                items_collected=33,
            )
        )

    ckpt = db.load_checkpoint(Platform.X, "x_search:2024")
    assert ckpt is not None
    assert ckpt.items_collected == 33
    assert ckpt.cursor_json["scroll"] == 4


def test_instagram_parser_skips_home_feed_and_suggested_posts() -> None:
    cfg = load_config()
    home_feed_payload = {
        "data": {
            "xdt_api__v1__feed__timeline__connection": {
                "edges": [
                    {
                        "node": {
                            "code": "HOME_LEAK_1",
                            "taken_at": 1763900000,
                            "user": {"username": "nvidianewsroom"},
                            "caption": {"text": "Unrelated home feed post"},
                        }
                    }
                ]
            }
        }
    }
    assert (
        parse_instagram_graphql_payload(
            home_feed_payload,
            source_query="official:tugumudamarathon",
            config=cfg,
        )
        == []
    )

    detail_payload = {
        "data": {
            "items": [
                {
                    "code": "TARGET_POST",
                    "taken_at": 1744513200,
                    "user": {"username": "tugumudamarathon"},
                    "caption": {"text": "TMM 2025 official recap"},
                },
                {
                    "code": "OTHER_POST",
                    "taken_at": 1744513200,
                    "user": {"username": "random_runner"},
                    "caption": {"text": "Suggested unrelated post"},
                },
            ],
            "comments": [
                {
                    "pk": "c_target_1",
                    "text": "WS mantap tahun ini!",
                    "created_at": 1744516800,
                    "user": {"username": "runner_smg"},
                    "comment_like_count": 7,
                }
            ],
        }
    }
    parsed = parse_instagram_graphql_payload(
        detail_payload,
        source_query="post_comments:TARGET_POST",
        config=cfg,
        default_parent_native_id="TARGET_POST",
    )
    native_ids = {p.native_id for p in parsed}
    assert "TARGET_POST" in native_ids
    assert "comment_c_target_1" in native_ids
    assert "OTHER_POST" not in native_ids


def test_parse_facebook_deduplicates_nested_relay_story_and_extracts_wwwurl() -> None:
    cfg = load_config()
    payload = {
        "data": {
            "node": {
                "post_id": "27211903105059830",
                "actors": [{"name": "Sinar", "url": "https://www.facebook.com/sinar.st"}],
                "wwwURL": "https://www.facebook.com/sinar.st/posts/pfbid02W3ME",
                "message": {"text": "Tugu Muda Marathon 2026 mantap jiwa!"},
                "feedback": {"reaction_count": {"count": 15}, "total_comment_count": 3},
                "comet_sections": {
                    "context_layout": {
                        "story": {
                            "comet_sections": {
                                "metadata": [
                                    {"story": {"creation_time": 1777176000}}
                                ]
                            }
                        }
                    },
                    "message": {
                        "story": {
                            "id": "UzpfSTEwMDAwMDAwNTIzNDkyOToyNzIxMTkwMzEwNTA1OTgzMA==",
                            "url": "https://www.facebook.com/sinar.st/posts/pfbid02W3ME",
                            "message": {"text": "Tugu Muda Marathon 2026 mantap jiwa!"},
                        }
                    },
                },
            }
        }
    }

    posts = parse_facebook_graphql_payload(
        payload,
        source_query="search:Tugu Muda Marathon",
        config=cfg,
    )
    assert len(posts) == 1
    p = posts[0]
    assert p.native_id == "27211903105059830"
    assert p.author_handle == "sinar.st"
    assert p.url == "https://www.facebook.com/sinar.st/posts/pfbid02W3ME"
    assert p.posted_edition == Edition.Y2026
    assert p.posted_phase == LifecyclePhase.RACE_DAY


def test_parse_instagram_modern_comments_connection_and_preview_comments() -> None:
    cfg = load_config()
    payload = {
        "data": {
            "xdt_api__v1__media__media_id__comments__connection": {
                "edges": [
                    {
                        "node": {
                            "pk": "18001",
                            "text": "WS KM 15 aman banget tahun ini!",
                            "created_at": 1777177000,
                            "user": {"username": "pelari_smg"},
                        }
                    },
                    {
                        "node": {
                            "pk": "18002",
                            "text": "Medali 2026 cakep pol!",
                            "created_at": 1777177500,
                            "user": {"username": "runner_indo"},
                            "comment_like_count": 12,
                        }
                    },
                ]
            },
            "preview_comments": [
                {
                    "pk": "18003",
                    "text": "Semoga tahun depan makin steril rutenya.",
                    "created_at": 1777178000,
                    "user": {"username": "andi_run"},
                }
            ],
        }
    }

    posts = parse_instagram_graphql_payload(
        payload,
        source_query="post_comments:DXjR5mrkfOU",
        config=cfg,
        default_parent_native_id="DXjR5mrkfOU",
    )
    by_id = {p.native_id: p for p in posts}
    assert set(by_id.keys()) == {"comment_18001", "comment_18002", "comment_18003"}
    assert all(p.post_type == PostType.COMMENT for p in posts)
    assert all(p.parent_native_id == "DXjR5mrkfOU" for p in posts)
    assert by_id["comment_18002"].likes_count == 12
