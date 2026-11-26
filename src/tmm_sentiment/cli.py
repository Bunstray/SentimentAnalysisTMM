"""Typer CLI entry point (`tmm-sentiment`) for scraping, analysis, reporting, and dashboard."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from tmm_sentiment.analyzer.gemini_client import GeminiAnalyzer, estimate_cost
from tmm_sentiment.analyzer.mock_analyzer import MockAnalyzer
from tmm_sentiment.config import PROJECT_ROOT, AppConfig, load_config
from tmm_sentiment.db import Database
from tmm_sentiment.importers import import_file
from tmm_sentiment.models import Platform
from tmm_sentiment.reporting.generator import generate_report
from tmm_sentiment.scrapers.base import ChallengeOrLoginRequired
from tmm_sentiment.scrapers.registry import get_scraper

app = typer.Typer(
    name="tmm-sentiment",
    help="Tugu Muda Marathon multi-year sentiment analysis pipeline (IG, Threads, X, Facebook).",
    no_args_is_help=True,
)
console = Console()

ALL_PLATFORMS: tuple[Platform, ...] = (
    Platform.INSTAGRAM,
    Platform.THREADS,
    Platform.X,
    Platform.FACEBOOK,
)


def _resolve_platforms(platform_opt: str) -> list[Platform]:
    val = platform_opt.strip().lower()
    if val == "all":
        return list(ALL_PLATFORMS)
    try:
        return [Platform(val)]
    except ValueError as exc:
        raise typer.BadParameter(
            f"Invalid platform '{platform_opt}'. Choose instagram, threads, x, facebook, or all."
        ) from exc


def _resolve_db(config: AppConfig, db_opt: Path | None) -> Database:
    target = config.resolve_path(db_opt) if db_opt else config.resolve_path(config.db_path)
    return Database(target)


@app.command()
def login(
    platform: str = typer.Option(
        "all",
        "--platform",
        "-p",
        help="Platform to authenticate: instagram, threads, x, facebook, or all.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Open interactive Chromium browser(s) to save persistent platform login cookies."""
    config = load_config(config_path)
    db = _resolve_db(config, None)
    for plat in _resolve_platforms(platform):
        scraper = get_scraper(plat, config=config, db=db)
        asyncio.run(scraper.interactive_login())


@app.command()
def scrape(
    platform: str = typer.Option(
        "all",
        "--platform",
        "-p",
        help="Platform to scrape: instagram, threads, x, facebook, or all.",
    ),
    max_items: int = typer.Option(500, "--max-items", help="Max new items per platform."),
    headed: bool = typer.Option(
        True,
        "--headed/--headless",
        help="Run with visible browser window (recommended so you can handle checkpoints).",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume from saved SQLite checkpoints.",
    ),
    db_path: Path | None = typer.Option(None, "--db", help="Target SQLite DB path."),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Scrape official posts, comments, and public search mentions via Playwright."""
    config = load_config(config_path)
    db = _resolve_db(config, db_path)
    db.set_meta("dataset_kind", "live")

    for plat in _resolve_platforms(platform):
        console.print(f"[bold cyan]Starting {plat.value} scrape (max_items={max_items})...[/bold cyan]")
        scraper = get_scraper(plat, config=config, db=db)
        try:
            count = asyncio.run(scraper.scrape(max_items=max_items, headed=headed, resume=resume))
            console.print(f"[green]{plat.value}: inserted {count} new items.[/green]")
        except ChallengeOrLoginRequired as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            raise typer.Exit(code=2) from exc


@app.command("import-data")
def import_data(
    file: Path = typer.Argument(..., exists=True, readable=True, help="Path to JSON/JSONL/CSV/XLSX export."),
    platform: str | None = typer.Option(
        None,
        "--platform",
        "-p",
        help="Default platform if file lacks a 'platform' column.",
    ),
    db_path: Path | None = typer.Option(None, "--db", help="Target SQLite DB path."),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Import externally exported social posts/comments into SQLite."""
    config = load_config(config_path)
    db = _resolve_db(config, db_path)
    default_plat = Platform(platform.lower()) if platform else None
    inserted, updated = import_file(file, db=db, config=config, default_platform=default_plat)
    console.print(
        f"[green]Imported {file.name}: {inserted} inserted, {updated} updated in {db.db_path}.[/green]"
    )


@app.command()
def analyze(
    db_path: Path | None = typer.Option(None, "--db", help="SQLite DB path."),
    batch_size: int | None = typer.Option(None, "--batch-size", help="Posts per Gemini request."),
    concurrency: int | None = typer.Option(None, "--concurrency", help="Concurrent Gemini workers."),
    rpm: int | None = typer.Option(None, "--rpm", help="Override Gemini requests-per-minute pacing."),
    limit: int | None = typer.Option(None, "--limit", help="Max pending posts to analyze."),
    include_official: bool = typer.Option(
        False,
        "--include-official/--public-only",
        help="Include official organizer posts (skipped by default since public metrics exclude them).",
    ),
    fallback: bool = typer.Option(
        True,
        "--fallback/--no-fallback",
        help="Retry missing batch IDs in a single batched fallback request.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Estimate tokens & USD cost without calling Gemini."),
    force: bool = typer.Option(False, "--force", help="Re-analyze already analyzed posts."),
    api_key: str | None = typer.Option(None, "--api-key", help="Override GEMINI_API_KEY."),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Run Gemini sentiment, 9-aspect, stakeholder & sarcasm analysis."""
    config = load_config(config_path)
    if batch_size:
        config.gemini.batch_size = batch_size
    if concurrency:
        config.gemini.max_concurrency = concurrency
    if rpm:
        config.gemini.requests_per_minute = max(1, rpm)

    db = _resolve_db(config, db_path)
    pending = db.get_unanalyzed_posts(
        limit=limit,
        force=force,
        include_official=include_official,
    )
    est = estimate_cost(len(pending), config)

    console.print(
        f"[cyan]Pending posts:[/cyan] {est['posts']} | "
        f"[cyan]Model:[/cyan] {est['model']} | "
        f"[cyan]Batches:[/cyan] {est['batches']} | "
        f"[cyan]Est. Cost:[/cyan] ~${est['estimated_cost_usd']:.4f} USD"
    )

    if dry_run:
        console.print("[yellow]Dry-run complete. No Gemini API calls were made.[/yellow]")
        return

    if not pending:
        console.print("[green]All posts are already analyzed.[/green]")
        return

    analyzer = GeminiAnalyzer(config=config, db=db, api_key=api_key)
    summary = analyzer.analyze_pending(
        limit=limit,
        force=force,
        batch_size=config.gemini.batch_size,
        concurrency=config.gemini.max_concurrency,
        include_official=include_official,
        enable_fallback=fallback,
    )
    console.print(
        f"[green]Analysis complete: {summary['analyzed']}/{summary['queued']} posts saved across {summary['batches']} batches.[/green]"
    )


@app.command()
def report(
    db_path: Path | None = typer.Option(None, "--db", help="SQLite DB path."),
    out_dir: Path = typer.Option(Path("reports/latest"), "--out-dir", "-o", help="Output directory."),
    attribution: Literal["hybrid", "posted"] = typer.Option(
        "hybrid", "--attribution", help="Attribution mode: hybrid or posted."
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Generate static HTML report, Markdown report, and high-res PNG charts."""
    config = load_config(config_path)
    db = _resolve_db(config, db_path)
    resolved_out = config.resolve_path(out_dir)
    artifacts = generate_report(db=db, config=config, out_dir=resolved_out, attribution_mode=attribution)
    console.print(f"[green]HTML Report:[/green] {artifacts['html']}")
    console.print(f"[green]Markdown Report:[/green] {artifacts['markdown']}")
    console.print(f"[green]Charts Folder:[/green] {artifacts['charts_dir']}")


@app.command()
def dashboard(
    db_path: Path | None = typer.Option(None, "--db", help="SQLite DB path."),
    port: int = typer.Option(8501, "--port", help="Streamlit HTTP port."),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Launch the interactive Streamlit sentiment explorer."""
    config = load_config(config_path)
    target_db = config.resolve_path(db_path) if db_path else config.resolve_path(config.db_path)
    app_file = PROJECT_ROOT / "dashboard" / "app.py"
    env = os.environ.copy()
    env["TMM_DB_PATH"] = str(target_db)
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file),
        "--server.port",
        str(port),
    ]
    console.print(f"[cyan]Launching Streamlit dashboard for {target_db} on port {port}...[/cyan]")
    subprocess.run(cmd, env=env, check=False)


@app.command()
def demo(
    db_path: Path = typer.Option(Path("data/demo_tmm.db"), "--db", help="Demo SQLite DB path."),
    out_dir: Path = typer.Option(Path("reports/demo"), "--out-dir", help="Demo report output dir."),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Load realistic multi-year sample fixtures, run offline analysis, and generate demo reports."""
    config = load_config(config_path)
    fixture_file = PROJECT_ROOT / "fixtures" / "sample_posts.json"
    if not fixture_file.exists():
        raise typer.BadParameter(f"Sample fixture not found at {fixture_file}")

    resolved_db = config.resolve_path(db_path)
    if resolved_db.exists():
        resolved_db.unlink()
    db = Database(resolved_db)
    db.set_meta("dataset_kind", "demo")

    inserted, _ = import_file(fixture_file, db=db, config=config)
    analyzer = MockAnalyzer(config=config, db=db)
    res = analyzer.analyze_pending(force=True)
    artifacts = generate_report(
        db=db,
        config=config,
        out_dir=config.resolve_path(out_dir),
        attribution_mode="hybrid",
    )

    console.print(
        f"[bold green]Demo pipeline complete![/bold green] Imported {inserted} sample items, "
        f"analyzed {res['analyzed']} items."
    )
    console.print(f"[cyan]Demo DB:[/cyan] {resolved_db}")
    console.print(f"[cyan]HTML Report:[/cyan] {artifacts['html']}")
    console.print(f"[cyan]Markdown Report:[/cyan] {artifacts['markdown']}")
    console.print(f"[yellow]Explore interactively:[/yellow] tmm-sentiment dashboard --db {db_path}")


@app.command()
def status(
    db_path: Path | None = typer.Option(None, "--db", help="SQLite DB path."),
    config_path: Path | None = typer.Option(None, "--config", help="Path to YAML config."),
) -> None:
    """Display database inventory, analysis progress, and Gemini token/cost totals."""
    config = load_config(config_path)
    db = _resolve_db(config, db_path)
    stats = db.get_db_stats()

    table = Table(title=f"TMM Sentiment Status ({stats['db_path']}) [{stats['dataset_kind'].upper()}]")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")

    table.add_row("Total Stored Posts", str(stats["total_posts"]))
    table.add_row("Official Organizer Posts (Excluded from public totals)", str(stats["official_posts"]))
    table.add_row("Public Posts & Comments", str(stats["public_posts"]))
    table.add_row("Analyzed Total", str(stats["analyzed_posts"]))
    table.add_row("Relevant Public Analyzed", str(stats["relevant_public_analyzed"]))
    table.add_row("By Platform", str(stats["by_platform"]))
    table.add_row("By Edition", str(stats["by_edition"]))
    table.add_row("By Lifecycle Phase", str(stats["by_phase"]))
    table.add_row(
        "Gemini Usage",
        f"{stats['prompt_tokens']:,} in / {stats['output_tokens']:,} out tokens "
        f"(~${stats['estimated_cost_usd']:.4f} USD)",
    )
    console.print(table)


if __name__ == "__main__":
    app()
