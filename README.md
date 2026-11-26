# Tugu Muda Marathon — Multi-Year Sentiment Analysis Pipeline

Cross-platform Aspect-Based Sentiment Analysis (ABSA), reporting, and interactive dashboard pipeline for **Tugu Muda Marathon (Semarang, Indonesia)** across **Instagram**, **Threads**, **X (Twitter)**, and **Facebook**, covering editions **2024 – 2027** across all four event lifecycle phases (`Registration → Racepack Collection → Race Day → Post-Race`).

> **Full Technical Documentation:** See [docs/PIPELINE.md](docs/PIPELINE.md) for the complete architecture, SQLite schema, scraper internals, Gemini prompt/quota engineering, hybrid attribution rules, and analytics formulas.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Collect["1. Data Acquisition"]
        PW["Playwright Scrapers<br/>(IG · Threads · FB · X)"]
        IMP["File Importer<br/>(CSV · XLSX · JSON · JSONL)"]
    end

    subgraph Store["2. Persistence & Attribution"]
        DB["SQLite (WAL Mode)<br/>posts · checkpoints · llm_usage"]
        ATTR["Timestamp Attribution<br/>(Asia/Jakarta Windows)"]
    end

    subgraph Analyze["3. Gemini ABSA Engine"]
        GEM["Gemini Batch Analyzer<br/>(9 Aspects · Sarcasm · Stakeholders)"]
        MOCK["Offline MockAnalyzer<br/>(Demo & Tests)"]
    end

    subgraph Outputs["4. Analytics & Deliverables"]
        AGG["SentimentAnalytics<br/>(Excludes Official Posts)"]
        REP["Static Reports<br/>(HTML · Markdown · 6 PNGs)"]
        UI["Streamlit Dashboard<br/>(Interactive Explorer)"]
    end

    PW --> ATTR --> DB
    IMP --> ATTR
    DB --> GEM --> DB
    DB --> MOCK --> DB
    DB --> AGG
    AGG --> REP
    AGG --> UI
```

---

## Key Capabilities

- **Zero-Fee Data Collection & Pluggable Imports**:
  - Persistent **Playwright** Chromium profiles per platform (`.browser_profiles/`) capturing GraphQL/REST payloads, SSR `<script type="application/json">` blocks, and DOM fallbacks with randomized human-like delays (`4.5–9.0s`), SQLite checkpoints, and clean manual pauses if a platform prompts a login or CAPTCHA.
  - Built-in importer (`tmm-sentiment import-data`) for external **CSV, XLSX, JSON, and JSONL** datasets with automatic field-alias mapping.
- **Gemini Structured-JSON ABSA**:
  - Handles **Indonesian**, **Javanese (Semarangan dialect)**, **English**, and code-switched posts with:
    - **3-Class Sentiment** (`positive`, `neutral`, `negative`) + confidence score (`0.0–1.0`)
    - **9 Marathon Aspects**: `registration_website`, `racepack_collection`, `jersey_medal`, `route_sterilization`, `hydration_water_stations`, `marshals_safety_medical`, `semarang_traffic_impact`, `event_management_comms`, `race_atmosphere`
    - **Stakeholder Role Tagging**: `runner_participant`, `local_semarang_resident`, `spectator_general_public`, `organizer_official`, `unknown`
    - **Sarcasm / Irony Detection** (`is_sarcastic` + `sarcasm_note`) for Indonesian/Javanese ironic praise
    - **English Translations** alongside preserved original quotes
    - **Hybrid Edition & Phase Attribution**: Calendar windows set `posted_edition`/`posted_phase`, overridden when Gemini detects explicit cross-year or cross-phase references (`discussed_edition`/`discussed_phase`)
  - **Quota-Efficient Batching**: Short integer ID aliases (`"1".."N"`), compact JSON payloads, `max_output_tokens=65536`, single batched retry fallback, fast-fail on daily RPD limits, and public-only defaulting.
- **Strict Official Post Hygiene**: Official organizer posts (`is_official_post = 1`) are excluded from public sentiment metrics and retained strictly as parent context for child comments/replies.
- **Interactive Dashboard & Static Reports**: Local **Streamlit** explorer + self-contained **HTML**, **Markdown**, and **6 high-res PNG** charts.

---

## Repository Layout

```text
SentimentAnalysisTMM/
├── config/
│   └── tmm_config.yaml              # Edition windows (2024-2027), handles, keywords, 9 aspects, pacing
├── dashboard/
│   └── app.py                       # Interactive Streamlit sentiment explorer
├── docs/
│   └── PIPELINE.md                  # Full technical documentation of every pipeline stage
├── fixtures/
│   └── sample_posts.json            # 124-item multi-year demo dataset (0 API spend)
├── src/tmm_sentiment/
│   ├── analyzer/
│   │   ├── gemini_client.py         # Concurrent Gemini batch analyzer, RPM limiter, cost estimator
│   │   ├── mock_analyzer.py         # Deterministic offline analyzer for demo & tests
│   │   └── prompts.py               # Indonesian/Javanese ABSA system prompt & compact batch serializer
│   ├── reporting/
│   │   ├── templates/               # Jinja2 templates for HTML & Markdown reports
│   │   ├── charts.py                # 6 Matplotlib PNG charts
│   │   └── generator.py             # Static HTML/MD/PNG report generator
│   ├── scrapers/
│   │   ├── base.py                  # BasePlaywrightScraper, checkpoints, login/CAPTCHA pause guard
│   │   ├── instagram.py             # Official + hashtag scraper, comment harvesting, DOM fallback
│   │   ├── threads.py               # Public search + SSR/GraphQL reply harvesting
│   │   ├── facebook.py              # Public search/groups + Relay deduplication & DOM fallback
│   │   ├── x.py                     # Edition-sliced X search queries & GraphQL parser
│   │   └── registry.py              # Platform -> scraper factory
│   ├── analytics.py                 # Shared Pandas analytics engine (public-only, weighted net sentiment)
│   ├── attribution.py               # Hybrid timestamp + LLM discussed edition/phase resolution
│   ├── cli.py                       # Typer CLI entry point (`tmm-sentiment`)
│   ├── config.py                    # Pydantic config models & `.env` overlay loader
│   ├── db.py                        # SQLite WAL-mode persistence layer (7 tables)
│   ├── importers.py                 # CSV/XLSX/JSON/JSONL normalization & import
│   └── models.py                    # Core Pydantic schemas & StrEnums
├── tests/                           # Pytest suite (parsers, DB, attribution, Gemini mock, reporting)
├── .env.example                     # Safe environment template (no secrets)
├── .gitignore                       # Excludes .env, browser cookies, SQLite DBs, and reports
├── pyproject.toml                   # Package metadata, dependencies, pytest & ruff config
└── README.md
```

---

## Quickstart

### 1. Environment Setup

Requires **Python 3.11+** (tested on Python 3.12 / 3.14).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
playwright install chromium
```

Copy `.env.example` to `.env` and add your own Gemini API key:

```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=... and GEMINI_MODEL=...
```

> **Security Note:** `.env` is ignored by `.gitignore` and must never be committed. Use `.env.example` as the template.

### 2. Run the Offline Demo Showcase (Zero API Spend)

Test the entire pipeline immediately using `fixtures/sample_posts.json`:

```powershell
tmm-sentiment demo
tmm-sentiment status --db data/demo_tmm.db
tmm-sentiment dashboard --db data/demo_tmm.db
```

Demo outputs are written to `data/demo_tmm.db` and `reports/demo/` with `DEMO DATA` banners so they stay isolated from live runs.

---

## Live Collection & Analysis Workflow

### Step 1: Authenticate Browser Sessions (Once per Platform)

Opens headed Chromium backed by `.browser_profiles/<platform>/` so login cookies persist across runs:

```powershell
tmm-sentiment login --platform instagram
tmm-sentiment login --platform threads
tmm-sentiment login --platform facebook
```

> **Note on X (Twitter) & Account Safety:** Automated browser scraping carries checkpoint/ban risk on personal accounts—use secondary accounts, keep default slow delays (`4.5–9.0s`), and stop immediately if a platform warns about automated behavior. X frequently blocks automated Chromium logins; if blocked, collect X data via external exports and load it with `tmm-sentiment import-data`.

### Step 2: Scrape Posts & Comments

```powershell
# Run in headed mode (pauses safely with a checkpoint on any security prompt)
tmm-sentiment scrape --platform instagram --max-items 200 --headed --resume
tmm-sentiment scrape --platform threads --max-items 200 --headed --resume
tmm-sentiment scrape --platform facebook --max-items 200 --headed --resume
```

Optionally add public Semarang running Facebook Group URLs under `platforms.facebook_groups` in `config/tmm_config.yaml`.

### Step 3: Optional — Import External CSV/XLSX/JSON Datasets

```powershell
tmm-sentiment import-data path\to\exports.csv --platform x
```

### Step 4: Preview Cost & Run Gemini Analysis

```powershell
# Check database inventory
tmm-sentiment status

# Dry-run cost & batch count estimate (0 API calls)
tmm-sentiment analyze --dry-run

# Paid-tier concurrent analysis (default config)
tmm-sentiment analyze

# Strict RPD / Free-tier friendly run (larger batches, 1 worker, low RPM)
tmm-sentiment analyze --batch-size 45 --concurrency 1 --rpm 5
```

Every batch commits immediately to SQLite, so interrupting and re-running `tmm-sentiment analyze` automatically resumes from unanalyzed posts.

### Step 5: Generate Reports & Launch the Dashboard

```powershell
tmm-sentiment report --out-dir reports/latest --attribution hybrid
tmm-sentiment dashboard
```

---

## CLI Reference

| Command | Purpose | Key Options |
| --- | --- | --- |
| `tmm-sentiment login` | Open interactive Chromium to save login cookies | `-p/--platform` (`instagram\|threads\|x\|facebook\|all`), `--config` |
| `tmm-sentiment scrape` | Run Playwright scrapers with checkpoints | `-p/--platform`, `--max-items`, `--headed/--headless`, `--resume/--no-resume`, `--db`, `--config` |
| `tmm-sentiment import-data FILE` | Import CSV/XLSX/JSON/JSONL exports into SQLite | `-p/--platform`, `--db`, `--config` |
| `tmm-sentiment analyze` | Run Gemini ABSA on unanalyzed posts | `--batch-size`, `--concurrency`, `--rpm`, `--limit`, `--include-official/--public-only`, `--fallback/--no-fallback`, `--dry-run`, `--force`, `--api-key`, `--db` |
| `tmm-sentiment report` | Export HTML report, Markdown report, and 6 PNG charts | `-o/--out-dir`, `--attribution` (`hybrid\|posted`), `--db`, `--config` |
| `tmm-sentiment dashboard` | Launch local Streamlit dashboard (`localhost:8501`) | `--db`, `--port`, `--config` |
| `tmm-sentiment demo` | Run end-to-end offline demo from `fixtures/sample_posts.json` | `--db`, `--out-dir`, `--config` |
| `tmm-sentiment status` | Print DB counts, edition/phase/platform totals, and token cost | `--db`, `--config` |

---

## Privacy, Security & Hygiene

- **No Secrets in Git:** `.gitignore` blocks `.env`, `.env.*` (except `.env.example`), key/credential files, `.browser_profiles/`, `data/*.db*`, raw data exports, and `reports/`.
- **No Anti-Bot Bypassing:** Scrapers never attempt to solve or bypass CAPTCHAs or login walls—they save a checkpoint and pause for the user.
- **Official-Post Exclusion:** Posts authored by configured official handles (`is_official_post = 1`) are stored strictly as parent context for runner replies and excluded from all sentiment aggregations.

---

## Testing & Linting

```powershell
pytest -v
ruff check src tests dashboard
```
