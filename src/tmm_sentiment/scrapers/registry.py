"""Factory registry returning platform scrapers."""

from __future__ import annotations

from tmm_sentiment.config import AppConfig
from tmm_sentiment.db import Database
from tmm_sentiment.models import Platform
from tmm_sentiment.scrapers.base import BasePlaywrightScraper
from tmm_sentiment.scrapers.facebook import FacebookScraper
from tmm_sentiment.scrapers.instagram import InstagramScraper
from tmm_sentiment.scrapers.threads import ThreadsScraper
from tmm_sentiment.scrapers.x import XScraper

SCRAPER_CLASSES: dict[Platform, type[BasePlaywrightScraper]] = {
    Platform.INSTAGRAM: InstagramScraper,
    Platform.THREADS: ThreadsScraper,
    Platform.X: XScraper,
    Platform.FACEBOOK: FacebookScraper,
}


def get_scraper(
    platform: Platform | str,
    config: AppConfig,
    db: Database,
) -> BasePlaywrightScraper:
    """Instantiate the scraper for the requested platform."""
    plat = platform if isinstance(platform, Platform) else Platform(str(platform).lower())
    cls = SCRAPER_CLASSES[plat]
    return cls(config=config, db=db)
