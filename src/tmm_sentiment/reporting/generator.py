"""Static HTML and Markdown report generator."""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from jinja2 import Environment, FileSystemLoader, select_autoescape

from tmm_sentiment.analytics import SentimentAnalytics
from tmm_sentiment.config import AppConfig
from tmm_sentiment.db import Database
from tmm_sentiment.models import StakeholderRole
from tmm_sentiment.reporting.charts import generate_charts

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _encode_png_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_report(
    db: Database,
    config: AppConfig,
    out_dir: Path | str,
    attribution_mode: Literal["hybrid", "posted"] = "hybrid",
) -> dict[str, Path]:
    """Generate PNG charts, self-contained HTML report, and Markdown report."""
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"

    analytics = SentimentAnalytics(db=db, config=config, attribution_mode=attribution_mode)
    chart_paths = generate_charts(analytics, charts_dir)
    charts_b64 = {key: _encode_png_data_uri(path) for key, path in chart_paths.items()}

    quote_sections = [
        ("Top Positive Highlights", analytics.representative_quotes(sentiment="positive", limit=5)),
        ("Top Negative Pain Points", analytics.representative_quotes(sentiment="negative", limit=5)),
        ("Sarcasm & Irony Spotlight", analytics.representative_quotes(sarcastic_only=True, limit=5)),
        (
            "Local Semarang Residents & Traffic Voices",
            analytics.representative_quotes(
                stakeholder_role=StakeholderRole.LOCAL_SEMARANG_RESIDENT.value,
                limit=5,
            ),
        ),
    ]

    context = {
        "dataset_kind": analytics.dataset_kind,
        "db_path": str(db.db_path),
        "attribution_mode": attribution_mode,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "kpis": analytics.overview_kpis(),
        "findings": analytics.key_findings(),
        "edition_rows": analytics.edition_breakdown().to_dict(orient="records"),
        "aspect_rows": analytics.aspect_breakdown().to_dict(orient="records"),
        "platform_rows": analytics.platform_breakdown().to_dict(orient="records"),
        "quote_sections": quote_sections,
        "charts_b64": charts_b64,
    }

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    html_text = env.get_template("report.html.j2").render(**context)
    md_text = env.get_template("report.md.j2").render(**context)

    html_path = output_dir / "tmm_sentiment_report.html"
    md_path = output_dir / "tmm_sentiment_report.md"
    html_path.write_text(html_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    return {
        "html": html_path,
        "markdown": md_path,
        "charts_dir": charts_dir,
        **chart_paths,
    }
