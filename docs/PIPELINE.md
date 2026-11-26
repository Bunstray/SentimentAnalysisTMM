# Tugu Muda Marathon Sentiment Analysis — Technical Pipeline Documentation

This document describes the complete end-to-end engineering design of the `tmm-sentiment` pipeline across configuration, data acquisition, SQLite persistence, hybrid attribution, Gemini Aspect-Based Sentiment Analysis (ABSA), analytics, reporting, and testing.

---

## Table of Contents

1. [End-to-End Architecture & Data Flow](#1-end-to-end-architecture--data-flow)
2. [Configuration & Edition Calendar](#2-configuration--edition-calendar)
3. [Stage 1 — Data Acquisition (Scrapers & Importers)](#3-stage-1--data-acquisition-scrapers--importers)
4. [Stage 2 — SQLite Persistence & Deduplication](#4-stage-2--sqlite-persistence--deduplication)
5. [Stage 3 — Hybrid Edition & Lifecycle Attribution](#5-stage-3--hybrid-edition--lifecycle-attribution)
6. [Stage 4 — Gemini ABSA Engine & Quota Engineering](#6-stage-4--gemini-absa-engine--quota-engineering)
7. [Stage 5 — Analytics, Static Reports & Dashboard](#7-stage-5--analytics-static-reports--dashboard)
8. [Testing, Operational Tuning & Security](#8-testing-operational-tuning--security)

---

## 1. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    CFG["config/tmm_config.yaml + .env<br/>(src/tmm_sentiment/config.py)"]
    SC["Playwright Scrapers<br/>instagram.py · threads.py · facebook.py · x.py"]
    IMP["External File Importer<br/>importers.py (CSV/XLSX/JSON/JSONL)"]
    ATTR1["resolve_posted_attribution()<br/>(UTC -> Asia/Jakarta date windows)"]
    DB[("SQLite WAL Database<br/>data/tmm_sentiment.db<br/>7 tables")]
    GEM["GeminiAnalyzer<br/>(gemini_client.py + prompts.py)"]
    MOCK["MockAnalyzer<br/>(mock_analyzer.py)"]
    ATTR2["resolve_effective_attribution()<br/>(Discussed override + Timestamp fallback)"]
    AN["SentimentAnalytics<br/>(analytics.py)<br/>Strict public-only & relevant filter"]
    REP["Static Report Generator<br/>(charts.py + generator.py)<br/>HTML + Markdown + 6 PNGs"]
    ST["Streamlit Explorer<br/>(dashboard/app.py)"]

    CFG --> SC & IMP & GEM & AN
    SC --> ATTR1 --> DB
    IMP --> ATTR1
    DB --> GEM --> ATTR2 --> DB
    DB --> MOCK --> ATTR2
    DB --> AN
    AN --> REP & ST
```

### Module Inventory

| Module | Responsibility |
| --- | --- |
| `src/tmm_sentiment/models.py` | Core `StrEnum`s (`Platform`, `PostType`, `Edition`, `LifecyclePhase`, `SentimentLabel`, `AspectName`, `StakeholderRole`, `LanguageCode`), `make_post_id`, and Pydantic models (`RawPost`, `AspectScore`, `PostAnalysis`, `BatchAnalysisResponse`, `ScrapeCheckpoint`). |
| `src/tmm_sentiment/config.py` | Loads `config/tmm_config.yaml` and overlays `.env` variables (`TMM_DB_PATH`, `GEMINI_MODEL`, `TMM_GEMINI_CONCURRENCY`, `TMM_GEMINI_BATCH_SIZE`, `TMM_GEMINI_RPM`). |
| `src/tmm_sentiment/attribution.py` | Deterministic timestamp window attribution (`resolve_posted_attribution`) and hybrid semantic override (`resolve_effective_attribution`). |
| `src/tmm_sentiment/db.py` | Thread-safe SQLite WAL persistence for posts, parent-child links, analyses, aspect scores, checkpoints, scrape run logs, and LLM token/cost accounting. |
| `src/tmm_sentiment/scrapers/base.py` | Shared Playwright persistent-profile runner, GraphQL/JSONL parser helpers, human-like jittered delays, login/CAPTCHA detection & pause guard, and batch flushing. |
| `src/tmm_sentiment/scrapers/*.py` | Platform-specific scrapers (`instagram.py`, `threads.py`, `facebook.py`, `x.py`, `registry.py`). |
| `src/tmm_sentiment/importers.py` | Normalizes CSV, XLSX, JSON, and JSONL exports using `FIELD_ALIASES`. |
| `src/tmm_sentiment/analyzer/prompts.py` | Domain-specific system prompt (Indonesian/Javanese slang, sarcasm rules, 9 aspects) and compact batch prompt serializer. |
| `src/tmm_sentiment/analyzer/gemini_client.py` | `GeminiAnalyzer` with integer ID aliasing, `SlidingWindowRateLimiter`, concurrent workers, single batched fallback, cost estimation, and daily-quota fail-fast. |
| `src/tmm_sentiment/analyzer/mock_analyzer.py` | Offline fixture/rule-based analyzer for `tmm-sentiment demo` and CI tests. |
| `src/tmm_sentiment/analytics.py` | Shared Pandas engine computing KPIs, edition trends, phase heatmaps, aspect breakdowns, stakeholder splits, sarcasm rates, and quote selection. |
| `src/tmm_sentiment/reporting/` | Generates 6 Matplotlib PNG charts (`charts.py`) and renders self-contained HTML + Markdown reports via Jinja2 (`generator.py`). |
| `dashboard/app.py` | Multi-filter interactive Streamlit + Plotly web UI. |
| `src/tmm_sentiment/cli.py` | Typer CLI (`tmm-sentiment`) wiring all commands together. |

---

## 2. Configuration & Edition Calendar

Configuration lives in `config/tmm_config.yaml` and is validated at load time by `AppConfig` (`src/tmm_sentiment/config.py`).

### Edition & Phase Date Windows (`Asia/Jakarta`)

| Edition | Race Day | Categories | Registration | Racepack Collection (RPC) | Race Day | Post-Race |
| --- | --- | --- | --- | --- | --- | --- |
| `2024` (Inaugural) | 2024-05-19 | 5K, 10K, 21K | 2023-11-01 – 2024-05-15 | 2024-05-16 – 2024-05-18 | 2024-05-19 | 2024-05-20 – 2024-07-31 |
| `2025` (2nd Edition) | 2025-04-13 | 5K, 10K, 21K | 2024-08-01 – 2025-04-09 | 2025-04-10 – 2025-04-12 | 2025-04-13 | 2025-04-14 – 2025-07-31 |
| `2026` (Full Marathon) | 2026-04-26 | 5K, 10K, 21K, 42K | 2025-08-01 – 2026-04-22 | 2026-04-23 – 2026-04-25 | 2026-04-26 | 2026-04-27 – 2026-07-31 |
| `2027` (Early Buzz) | 2027-04-25 | 5K, 10K, 21K, 42K | 2026-08-01 – 2027-04-21 | 2027-04-22 – 2027-04-24 | 2027-04-25 | 2027-04-26 – 2027-07-31 |

### Safe Scraper & Gemini Defaults

- **Scraper pacing (`tmm_config.yaml`):**
  - `min_delay_seconds: 4.5`, `max_delay_seconds: 9.0`
  - `max_scrolls_per_query: 15`
  - `max_comments_per_post: 40`
  - `checkpoint_every: 10`
  - `headless_default: false`
- **Environment variable overrides (`.env`):**
  - `GEMINI_API_KEY`: Required for live `analyze` calls (not needed for `demo` or `analyze --dry-run`).
  - `GEMINI_MODEL`, `TMM_DB_PATH`, `TMM_GEMINI_CONCURRENCY`, `TMM_GEMINI_BATCH_SIZE`, `TMM_GEMINI_RPM`.

---

## 3. Stage 1 — Data Acquisition (Scrapers & Importers)

### Shared Infrastructure (`scrapers/base.py`)

- **Persistent Browser Contexts:** Each platform uses `.browser_profiles/<platform>/` via Playwright's `launch_persistent_context` (`locale="id-ID"`), preserving login cookies across `login` and `scrape` commands.
- **Challenge & Login Guard (`check_for_challenge_or_login`):** Monitors login redirects (`/accounts/login`, `/login`, `/i/flow/login`, `/checkpoint`, `/challenge`), CAPTCHA iframes (`recaptcha`, `hcaptcha`, `challenges.cloudflare.com`), and security prompt text. Never attempts to bypass or solve bot gates: saves a `ScrapeCheckpoint` and either pauses for manual user completion (`--headed`) or exits cleanly with code `2` (`--headless`).
- **Deterministic IDs:** Every item receives `id = sha256("<platform>:<native_id>")` via `make_post_id`, guaranteeing idempotent deduplication on re-scrapes or imports.
- **Official Account Tagging:** `is_official_author` flags posts whose `author_handle` matches `platforms.official_handles.<platform>` in `tmm_config.yaml`.

### Platform-Specific Mechanics

| Platform | Sources Targeted | Extraction Strategy | Anti-Noise & Hygiene |
| --- | --- | --- | --- |
| **Instagram** (`instagram.py`) | Official profile (`@tugumudamarathon`) + deduplicated `#` tag pages from `search_keywords` | Intercepts `graphql` / `/api/v1/` responses + `<script type="application/json">` SSR payloads + DOM link discovery + DOM comment fallback (`ig_dom_c_*`). Supports legacy `edge_media_to_*comment`, modern `*comment*connection`, `comments`, and `preview_comments`. | Rejects home feed (`xdt_api__v1__feed__timeline__connection`), stories (`reels_tray`), and unrelated suggested posts when scraping `/p/<shortcode>/`. Reserves 50% of `--max-items` for comment harvesting and seeds previously scraped posts from SQLite (official & highest-reply first). |
| **Threads** (`threads.py`) | Public keyword search (`threads.net/search?q=...`) (`official_handles.threads` empty since TMM has no official Threads account) | Intercepts `graphql` / `/api/` responses + `<script type="application/json">` SSR payloads; visits discovered thread URLs (`thread_replies:<id>`) to capture replies. | Prevents `walk_json_dicts` from overwriting `PostType.REPLY` on nested `thread_items`; seeds existing Threads posts from SQLite for resumable reply harvesting. |
| **Facebook** (`facebook.py`) | Public keyword post search (`facebook.com/search/posts/?q=...`) + optional `platforms.facebook_groups` URLs | Intercepts `/api/graphql/` Relay payloads + `<script type="application/json">` SSR payloads + `div[role='article']` DOM fallback (`fb_dom_*`), expanding "View more comments" / "Lihat komentar lainnya" buttons. | Skips minimal `comet_sections.message.story` Relay duplicate shells, reads `wwwURL` & nested `comet_sections` `creation_time`, and deduplicates stories per payload by normalized text keeping the richest record. |
| **X (Twitter)** (`x.py`) | `from:<handle>` + edition-sliced `"<kw>" since:<start> until:<end>` queries across 2024–2027 | Intercepts GraphQL `SearchTimeline` / `UserTweets` / `TweetDetail`, unwrapping `TweetWithVisibilityResults` and `note_tweet` long-form text. | X actively restricts automated Chromium logins; when browser login is denied, X data can be loaded seamlessly through `tmm-sentiment import-data`. |

### Pluggable File Importer (`importers.py`)

`import_file()` loads `.csv`, `.xlsx`/`.xls`, `.json` (list or `{"items": [...]}`), and `.jsonl` files, mapping varied column names via `FIELD_ALIASES`:

- `text`: `text`, `content`, `comment`, `caption`, `body`, `full_text`, `message`
- `native_id`: `native_id`, `post_id`, `id`, `tweet_id`, `shortcode`, `comment_id`
- `parent_native_id`: `parent_native_id`, `parent_id`, `in_reply_to_id`, `parent_post_id`
- `author_handle`: `author_handle`, `author`, `username`, `handle`, `user`, `screen_name`
- `published_at`: `published_at`, `created_at`, `date`, `timestamp`, `posted_at` (handles ISO-8601, epoch s/ms, and legacy Twitter date strings)
- Engagement: `likes_count`/`likes`/`favorite_count`/`reactions`, `replies_count`/`replies`/`comments_count`, `reposts_count`/`reposts`/`retweets_count`/`shares`

---

## 4. Stage 2 — SQLite Persistence & Deduplication

`Database` (`src/tmm_sentiment/db.py`) runs SQLite in **WAL mode** (`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=30000;`) with 7 tables:

1. `posts`: Normalized content, engagement counts (`MAX` preserved on upsert), `parent_post_id`, `is_official_post`, `posted_edition`, `posted_phase`, `raw_json`, keyed on `id` with `UNIQUE(platform, native_id)`.
2. `analyses`: 1-to-1 (`ON DELETE CASCADE`) LLM/mock outputs (`sentiment`, `confidence`, `discussed_edition`, `discussed_phase`, `effective_edition`, `effective_phase`, `stakeholder_role`, `is_sarcastic`, `sarcasm_note`, `language`, `english_translation`, `is_relevant`, `summary_reason`, `model_name`, `prompt_version`).
3. `aspect_sentiments`: Normalized `(post_id, aspect, sentiment, evidence)` rows with `UNIQUE(post_id, aspect)`.
4. `scrape_runs`: Audit log (`platform`, `mode`, `status`, `items_collected`, `started_at`, `finished_at`, `note`).
5. `scrape_checkpoints`: Resumable cursor state keyed on `(platform, source_key)`.
6. `llm_usage`: Per-batch token and estimated USD tracking (`run_id`, `model_name`, `batch_size`, `prompt_tokens`, `output_tokens`, `estimated_cost_usd`).
7. `db_meta`: Key-value metadata (tracks `dataset_kind`: `live` vs `demo`).

---

## 5. Stage 3 — Hybrid Edition & Lifecycle Attribution

1. **Ingest-time (`resolve_posted_attribution`):** Converts `published_at` to `Asia/Jakarta` (WIB) and matches the local date against `editions.<year>.windows.<phase>` in `config/tmm_config.yaml`, populating `posted_edition` and `posted_phase` (defaulting to `unknown` / `general` if missing or out of range).
2. **Analysis-time (`resolve_effective_attribution`):** When saving each `PostAnalysis`, combines deterministic timestamps with Gemini's semantic classification:
   - `effective_edition = discussed_edition` if `discussed_edition != "unknown"`, else `posted_edition` (e.g., a 2026 post reminiscing about *"TMM 2024"* is attributed to `2024`; a post comparing `"2024 vs 2026"` becomes `multi_year`).
   - `effective_phase = discussed_phase` if `discussed_phase` is one of the 4 concrete phases (`registration`, `racepack_collection`, `race_day`, `post_race`), else `posted_phase`.

---

## 6. Stage 4 — Gemini ABSA Engine & Quota Engineering

### Structured Output Schema (`models.py`)

`GeminiAnalyzer` uses `google-genai` structured JSON output (`response_mime_type="application/json"`, `response_schema=BatchAnalysisResponse`):
- **9 Marathon Aspects (`AspectName`):** `registration_website`, `racepack_collection`, `jersey_medal`, `route_sterilization`, `hydration_water_stations`, `marshals_safety_medical`, `semarang_traffic_impact`, `event_management_comms`, `race_atmosphere`.
- **5 Stakeholder Roles (`StakeholderRole`):** `runner_participant`, `local_semarang_resident`, `spectator_general_public`, `organizer_official`, `unknown`.
- **Indonesian / Javanese Slang & Sarcasm Prompting (`prompts.py`):** Explicitly teaches running acronyms (`WS`, `RPC`, `COT`, `EO`, `CFD`, `WTS`), Javanese Semarangan cues (`lur`, `cah`, `piye iki`, `ora jelas`, `panas pol`), negative slang (`zonk`, `ghoib`, `nyasar`, `ampas`), and ironic praise patterns (`mantap banget ... air udah ghoib 👍`).

### Batching, Cost & RPD Quota Protections (`gemini_client.py`)

- **Public-Only Default:** `analyze` defaults to `--public-only` (`include_official=False`) so official organizer posts are not sent to Gemini unless `--include-official` is passed.
- **Short Integer Aliases:** `_call_gemini_batch` replaces 64-char SHA-256 `post_id`s with `"1".."N"` in the prompt JSON and remaps them back after validation, saving prompt/output tokens and preventing ID transcription errors.
- **Compact Prompt Serialization:** `build_batch_user_prompt` emits compact JSON (`separators=(",", ":")`), omits `author_is_official` when false, truncates `parent_post_context` to 240 chars, and instructs concise `summary_reason` / `evidence` strings.
- **Large-Batch Output Ceiling:** Requests set `max_output_tokens=65536` to avoid premature JSON truncation on batches up to ~125 posts.
- **Single Batched Fallback (`--fallback/--no-fallback`):** If any `post_id` is omitted in a batch response, missing items are retried together in at most **one** batched call (instead of N single-post calls), or skipped when `--no-fallback` is set.
- **Rate Limiting & Fast-Fail:** Thread-safe `SlidingWindowRateLimiter` enforces `--rpm`; `_is_retryable_error` retries transient `429`/`5xx`/timeout errors with exponential backoff while immediately failing on daily RPD exhaustion (`perday`, `requestsperday`, `daily`).
- **Incremental Checkpointing:** Each completed batch writes transactionally under a thread lock to SQLite, so any interrupted run resumes cleanly from remaining unanalyzed rows.
- **Offline `MockAnalyzer`:** Reads `raw_json["demo_meta"]` from `fixtures/sample_posts.json` or applies rule-based heuristics for zero-spend `tmm-sentiment demo` and test runs.

---

## 7. Stage 5 — Analytics, Static Reports & Dashboard

`SentimentAnalytics` (`src/tmm_sentiment/analytics.py`) powers both static reports and the Streamlit dashboard from the exact same aggregation methods:

### Data Hygiene & Metric Formulas

- **Official-Post Exclusion:** Filters `is_official_post == 0` for every KPI, chart, breakdown, and quote table.
- **Relevance Filter:** Excludes `is_relevant == 0` noise by default (`include_irrelevant=False`).
- **Metrics:**
  - $\text{Net Sentiment} = \%\text{Positive} - \%\text{Negative}$ (range `-100` to `+100`)
  - $\text{Engagement Weight} = 1 + \text{likes\_count} + \text{replies\_count} + \text{reposts\_count}$
  - $\text{Engagement-Weighted Net Sentiment} = \frac{\sum_{i \in \text{Pos}} w_i - \sum_{i \in \text{Neg}} w_i}{\sum_i w_i} \times 100$
  - $\text{YoY Delta}$ = difference in Net Sentiment across ordered editions (`2024 → 2025 → 2026 → 2027`).
  - $\text{Sarcasm Rate (\%)} = \frac{\text{sarcastic public posts}}{\text{total public posts}} \times 100$.

### Deliverables

- **Static Reports (`reporting/generator.py` & `charts.py`):**
  - `tmm_sentiment_report.html`: Self-contained HTML report with all 6 charts embedded as base64 data URIs.
  - `tmm_sentiment_report.md`: GitHub-flavored Markdown report linking `./charts/*.png`.
  - 6 PNG charts at 180 DPI:
    1. `edition_sentiment_trend.png`
    2. `lifecycle_phase_heatmap.png`
    3. `aspect_net_sentiment_by_edition.png`
    4. `platform_comparison.png`
    5. `stakeholder_sentiment.png`
    6. `sarcasm_by_edition_platform.png`
- **Interactive Dashboard (`dashboard/app.py`):** Supports database switching, `Hybrid` vs `Posted` attribution toggle, English translation toggle, irrelevant-noise toggle, synchronized filtering across Editions / Phases / Platforms / Sentiments / Aspects / Stakeholders / Sarcastic-only / full-text search, interactive Plotly charts, quote cards with parent official-post context, and filtered CSV download.

---

## 8. Testing, Operational Tuning & Security

- **Test Suite (`tests/`):**
  - `test_config_and_attribution.py`: Edition windows, 9 aspects, keyword rules, and hybrid attribution overrides.
  - `test_db_and_importers.py`: WAL persistence, parent-child linking, official-post flagging, and CSV/JSON import normalization.
  - `test_scraper_parsers.py`: Instagram GraphQL + modern comment connections + home-feed/suggested-post filtering, Threads reply parsing, X edition-sliced queries, Facebook Relay deduplication/`wwwURL`/`creation_time`, and challenge/login checkpoint guard.
  - `test_gemini_analyzer.py`: Mocked retries, ID aliasing, batched fallback, public-only default, daily-quota non-retryability, and cost estimation.
  - `test_analytics_and_reporting.py`: Public-only hygiene, report + 6 PNG generation, and Streamlit `AppTest` rendering.
- **Running Under Strict Daily Quotas (e.g., 20 RPD):**
  - Increase `--batch-size` (e.g., `45` to `125`), set `--concurrency 1`, lower `--rpm` (e.g., `5`), and optionally pass `--no-fallback` to cap total requests to $\lceil N / \text{batch\_size} \rceil$.
  - If a Gemini model returns `503 UNAVAILABLE` or stalls, switch `GEMINI_MODEL` in `.env` to another active Flash/Flash-Lite model; previously committed batches remain safely stored in SQLite.
