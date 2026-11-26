"""Gemini Paid-tier concurrent batch analyzer with rate limiting, retries, and SQLite checkpointing."""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from google import genai
from google.genai import types
from rich.progress import Progress

from tmm_sentiment.analyzer.prompts import build_batch_user_prompt, build_system_prompt
from tmm_sentiment.config import AppConfig
from tmm_sentiment.db import Database
from tmm_sentiment.models import BatchAnalysisResponse, PostAnalysis, RawPost


def estimate_cost(num_posts: int, config: AppConfig) -> dict[str, float | int | str]:
    """Estimate Gemini token usage and USD cost before executing live analysis."""
    avg_prompt_tokens_per_post = 280
    avg_output_tokens_per_post = 180
    system_prompt_overhead_per_batch = 1100

    batch_size = max(1, config.gemini.batch_size)
    num_batches = (num_posts + batch_size - 1) // batch_size if num_posts > 0 else 0
    est_prompt_tokens = (num_posts * avg_prompt_tokens_per_post) + (
        num_batches * system_prompt_overhead_per_batch
    )
    est_output_tokens = num_posts * avg_output_tokens_per_post

    input_cost = (est_prompt_tokens / 1_000_000.0) * config.gemini.input_cost_per_1m_usd
    output_cost = (est_output_tokens / 1_000_000.0) * config.gemini.output_cost_per_1m_usd
    return {
        "model": config.gemini.model,
        "posts": num_posts,
        "batches": num_batches,
        "estimated_prompt_tokens": est_prompt_tokens,
        "estimated_output_tokens": est_output_tokens,
        "estimated_cost_usd": round(input_cost + output_cost, 4),
    }


class SlidingWindowRateLimiter:
    """Thread-safe RPM rate limiter for concurrent Gemini worker threads."""

    def __init__(self, requests_per_minute: int) -> None:
        self.rpm = max(1, requests_per_minute)
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            wait_seconds = 0.0
            with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 60.0:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.rpm:
                    self._timestamps.append(now)
                    return
                wait_seconds = 60.0 - (now - self._timestamps[0]) + 0.05
            time.sleep(min(wait_seconds, 2.0))


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if any(tok in msg for tok in ("perday", "per_day", "requestsperday", "daily")):
        return False
    retry_tokens = ("429", "500", "502", "503", "504", "rate limit", "resource_exhausted", "unavailable", "timeout")
    return any(tok in msg for tok in retry_tokens)


class GeminiAnalyzer:
    """Concurrent batch analyzer backed by Google Gemini structured JSON outputs."""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config
        self.db = db
        if client is not None:
            self.client = client
        else:
            resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
            if not resolved_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to .env or pass --api-key before running live analysis."
                )
            self.client = genai.Client(api_key=resolved_key)
        self.system_prompt = build_system_prompt(config)
        self.rate_limiter = SlidingWindowRateLimiter(config.gemini.requests_per_minute)

    def _call_gemini_batch(
        self,
        batch_items: list[dict[str, Any]],
    ) -> tuple[BatchAnalysisResponse, int, int]:
        aliased_items = [
            {**item, "alias": str(idx)} for idx, item in enumerate(batch_items, start=1)
        ]
        alias_to_real = {item["alias"]: item["post_id"] for item in aliased_items}
        user_prompt = build_batch_user_prompt(aliased_items)
        gen_config = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            response_mime_type="application/json",
            response_schema=BatchAnalysisResponse,
            temperature=self.config.gemini.temperature,
            max_output_tokens=65536,
        )

        last_exc: Exception | None = None
        for attempt in range(self.config.gemini.max_retries + 1):
            try:
                self.rate_limiter.acquire()
                response = self.client.models.generate_content(
                    model=self.config.gemini.model,
                    contents=user_prompt,
                    config=gen_config,
                )
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, BatchAnalysisResponse):
                    result = parsed
                elif isinstance(parsed, dict):
                    result = BatchAnalysisResponse.model_validate(parsed)
                else:
                    raw_text = getattr(response, "text", "") or ""
                    result = BatchAnalysisResponse.model_validate_json(raw_text)

                for analysis in result.items:
                    raw_pid = str(analysis.post_id).strip()
                    analysis.post_id = alias_to_real.get(raw_pid, raw_pid)

                usage = getattr(response, "usage_metadata", None)
                prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
                return result, prompt_tokens, output_tokens
            except Exception as exc:
                last_exc = exc
                if attempt >= self.config.gemini.max_retries or not _is_retryable_error(exc):
                    raise
                backoff = min(30.0, (2.0**attempt) + 0.25 * attempt)
                time.sleep(backoff)

        assert last_exc is not None
        raise last_exc

    def _analyze_batch_with_fallback(
        self,
        batch_items: list[dict[str, Any]],
        run_id: str,
        enable_fallback: bool = True,
    ) -> list[PostAnalysis]:
        expected_ids = [item["post_id"] for item in batch_items]
        expected_set = set(expected_ids)
        result, prompt_tok, output_tok = self._call_gemini_batch(batch_items)
        self._log_usage(run_id, len(batch_items), prompt_tok, output_tok)

        by_id: dict[str, PostAnalysis] = {}
        for analysis in result.items:
            if analysis.post_id in expected_set and analysis.post_id not in by_id:
                by_id[analysis.post_id] = analysis

        # Single batched retry for any post_ids omitted by Gemini (preserves strict RPD budgets)
        missing_items = [item for item in batch_items if item["post_id"] not in by_id]
        if enable_fallback and missing_items:
            fb_res, fb_in, fb_out = self._call_gemini_batch(missing_items)
            self._log_usage(run_id, len(missing_items), fb_in, fb_out)
            for analysis in fb_res.items:
                if analysis.post_id in expected_set and analysis.post_id not in by_id:
                    by_id[analysis.post_id] = analysis

        return [by_id[pid] for pid in expected_ids if pid in by_id]

    def _log_usage(
        self,
        run_id: str,
        batch_size: int,
        prompt_tokens: int,
        output_tokens: int,
    ) -> None:
        est_cost = (
            (prompt_tokens / 1_000_000.0) * self.config.gemini.input_cost_per_1m_usd
            + (output_tokens / 1_000_000.0) * self.config.gemini.output_cost_per_1m_usd
        )
        self.db.record_llm_usage(
            run_id=run_id,
            model_name=self.config.gemini.model,
            batch_size=batch_size,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=est_cost,
        )

    def _prepare_batch_payload(
        self,
        posts: list[RawPost],
        parent_map: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for post in posts:
            parent_id = post.resolved_parent_post_id()
            parent_text = (parent_map.get(parent_id) or {}).get("text", "") if parent_id else ""
            items.append(
                {
                    "post_id": post.id,
                    "platform": post.platform.value,
                    "post_type": post.post_type.value,
                    "published_at": post.published_at.isoformat() if post.published_at else None,
                    "posted_edition": post.posted_edition.value,
                    "posted_phase": post.posted_phase.value,
                    "is_official_post": post.is_official_post,
                    "text": post.text,
                    "parent_text": parent_text,
                }
            )
        return items

    def analyze_pending(
        self,
        *,
        limit: int | None = None,
        force: bool = False,
        batch_size: int | None = None,
        concurrency: int | None = None,
        include_official: bool = False,
        enable_fallback: bool = True,
        show_progress: bool = True,
    ) -> dict[str, int]:
        """Analyze all pending (or all when force=True) posts in SQLite and commit per batch."""
        pending = self.db.get_unanalyzed_posts(
            limit=limit,
            force=force,
            include_official=include_official,
        )
        if not pending:
            return {"queued": 0, "analyzed": 0, "batches": 0}

        parent_ids = [
            pid for p in pending if (pid := p.resolved_parent_post_id()) is not None
        ]
        parent_map = self.db.get_parent_context_map(parent_ids)

        bsize = max(1, batch_size or self.config.gemini.batch_size)
        workers = max(1, concurrency or self.config.gemini.max_concurrency)
        batches: list[list[dict[str, Any]]] = [
            self._prepare_batch_payload(pending[i : i + bsize], parent_map)
            for i in range(0, len(pending), bsize)
        ]

        run_id = uuid.uuid4().hex[:12]
        total_saved = 0
        db_write_lock = threading.Lock()

        def process_one(batch_items: list[dict[str, Any]]) -> int:
            analyses = self._analyze_batch_with_fallback(
                batch_items,
                run_id=run_id,
                enable_fallback=enable_fallback,
            )
            with db_write_lock:
                return self.db.save_analyses(
                    analyses,
                    model_name=self.config.gemini.model,
                    prompt_version=self.config.gemini.prompt_version,
                )

        with Progress(disable=not show_progress) as progress:
            task = progress.add_task("Analyzing with Gemini...", total=len(pending))
            if workers == 1:
                for batch in batches:
                    saved_cnt = process_one(batch)
                    total_saved += saved_cnt
                    progress.update(task, advance=saved_cnt)
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(process_one, batch) for batch in batches]
                    for fut in as_completed(futures):
                        saved_cnt = fut.result()
                        total_saved += saved_cnt
                        progress.update(task, advance=saved_cnt)

        return {"queued": len(pending), "analyzed": total_saved, "batches": len(batches)}
