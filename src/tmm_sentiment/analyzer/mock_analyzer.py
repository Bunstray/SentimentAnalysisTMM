"""Deterministic offline analyzer for demo mode and zero-spend pipeline verification."""

from __future__ import annotations

import re

from tmm_sentiment.config import AppConfig
from tmm_sentiment.db import Database
from tmm_sentiment.models import (
    AspectName,
    AspectScore,
    Edition,
    LanguageCode,
    LifecyclePhase,
    PostAnalysis,
    RawPost,
    SentimentLabel,
    StakeholderRole,
)

SARCASM_PATTERNS = (
    "mantap banget",
    "keren banget",
    "juara banget",
    "hebat banget",
    "top banget",
    "terbaik memang",
)

NEGATIVE_CUES = (
    "zonk",
    "parah",
    "ghoib",
    "habis",
    "nyasar",
    "macet",
    "chaos",
    "kacau",
    "antri",
    "antre",
    "kecewa",
    "error",
    "down",
    "buruk",
    "ampas",
    "elek",
    "kapok",
    "minta maaf",
    "klarifikasi",
    "keluhan",
    "telat",
    "panas pol",
    "disappointed",
    "terrible",
    "worst",
    "crowded",
    "traffic jam",
)

POSITIVE_CUES = (
    "gacor",
    "mantul",
    "pecah",
    "seru",
    "apik",
    "jos",
    "lancar",
    "steril",
    "keren",
    "puas",
    "worth it",
    "bagus",
    "rapih",
    "rapi",
    "semangat",
    "awesome",
    "great",
    "smooth",
    "proud",
    "pb",
)

ASPECT_KEYWORDS: dict[AspectName, tuple[str, ...]] = {
    AspectName.REGISTRATION_WEBSITE: ("daftar", "registrasi", "web", "server", "slot", "war tiket", "tiket", "bayar", "early bird"),
    AspectName.RACEPACK_COLLECTION: ("rpc", "racepack", "race pack", "ambil jersey", "antre", "antri", "pengambilan"),
    AspectName.JERSEY_MEDAL: ("jersey", "kaos", "medali", "medal", "finisher", "bahan", "desain", "size"),
    AspectName.ROUTE_STERILIZATION: ("rute", "route", "steril", "nyasar", "marka", "arah", "motor masuk", "mobil", "putaran", "course"),
    AspectName.HYDRATION_WATER_STATIONS: ("ws", "water station", "air", "isotonik", "pisang", "es batu", "spons", "minum", "hydration"),
    AspectName.MARSHALS_SAFETY_MEDICAL: ("marshal", "medis", "ambulans", "polisi", "dishub", "cot", "keamanan", "safety", "kram"),
    AspectName.SEMARANG_TRAFFIC_IMPACT: ("macet", "tutup jalan", "pengalihan", "simpang lima", "pandanaran", "warga semarang", "commuter", "cfd", "traffic"),
    AspectName.EVENT_MANAGEMENT_COMMS: ("panitia", "eo", "admin", "info", "klarifikasi", "minta maaf", "timing", "hasil", "foto", "refund"),
    AspectName.RACE_ATMOSPHERE: ("seru", "pecah", "cheering", "suasana", "vibe", "kota lama", "lawang sewu", "semarang", "atmosphere", "pb"),
}

YEAR_RE = re.compile(r"\b(2024|2025|2026|2027)\b")


class MockAnalyzer:
    """Offline rule/fixture-driven analyzer implementing the same schema as GeminiAnalyzer."""

    model_name = "mock-offline-v1"

    def __init__(self, config: AppConfig, db: Database) -> None:
        self.config = config
        self.db = db

    def analyze_post(self, post: RawPost) -> PostAnalysis:
        # Use curated fixture ground truth if provided under raw_json["demo_meta"]
        meta = post.raw_json.get("demo_meta") if isinstance(post.raw_json, dict) else None
        if isinstance(meta, dict) and "sentiment" in meta:
            aspects = [
                AspectScore(
                    aspect=AspectName(a["aspect"]),
                    sentiment=SentimentLabel(a["sentiment"]),
                    evidence=str(a.get("evidence", "")),
                )
                for a in meta.get("aspects", [])
            ]
            return PostAnalysis(
                post_id=post.id,
                sentiment=SentimentLabel(meta["sentiment"]),
                confidence=float(meta.get("confidence", 0.92)),
                discussed_edition=Edition(meta.get("discussed_edition", "unknown")),
                discussed_phase=LifecyclePhase(meta.get("discussed_phase", "general")),
                stakeholder_role=StakeholderRole(meta.get("stakeholder_role", "unknown")),
                is_sarcastic=bool(meta.get("is_sarcastic", False)),
                sarcasm_note=meta.get("sarcasm_note"),
                language=LanguageCode(meta.get("language", "id")),
                english_translation=str(meta.get("english_translation", "")),
                is_relevant=bool(meta.get("is_relevant", True)),
                summary_reason=str(meta.get("summary_reason", "Demo fixture classification.")),
                aspects=aspects,
            )

        return self._rule_based_analyze(post)

    def _rule_based_analyze(self, post: RawPost) -> PostAnalysis:
        text_l = post.text.lower()
        is_sarcastic = any(p in text_l for p in SARCASM_PATTERNS) and any(
            n in text_l for n in NEGATIVE_CUES
        )
        neg_hits = sum(1 for c in NEGATIVE_CUES if c in text_l)
        pos_hits = sum(1 for c in POSITIVE_CUES if c in text_l)

        if is_sarcastic or neg_hits > pos_hits:
            sentiment = SentimentLabel.NEGATIVE
        elif pos_hits > neg_hits:
            sentiment = SentimentLabel.POSITIVE
        else:
            sentiment = SentimentLabel.NEUTRAL

        years = sorted(set(YEAR_RE.findall(text_l)))
        if len(years) > 1:
            discussed_ed = Edition.MULTI_YEAR
        elif len(years) == 1:
            discussed_ed = Edition(years[0])
        else:
            discussed_ed = Edition.UNKNOWN

        discussed_ph = LifecyclePhase.GENERAL
        if any(k in text_l for k in ("rpc", "racepack", "ambil jersey")):
            discussed_ph = LifecyclePhase.RACEPACK_COLLECTION
        elif any(k in text_l for k in ("daftar", "registrasi", "war tiket", "web down")):
            discussed_ph = LifecyclePhase.REGISTRATION
        elif any(k in text_l for k in ("ws", "water station", "rute", "steril", "race day")):
            discussed_ph = LifecyclePhase.RACE_DAY
        elif any(k in text_l for k in ("medali", "evaluasi", "klarifikasi", "minta maaf", "foto")):
            discussed_ph = LifecyclePhase.POST_RACE

        if post.is_official_post:
            role = StakeholderRole.ORGANIZER_OFFICIAL
        elif any(k in text_l for k in ("warga semarang", "berangkat kerja", "tutup jalan", "macet")):
            role = StakeholderRole.LOCAL_SEMARANG_RESIDENT
        elif any(k in text_l for k in ("lari", "km", "pace", "pb", "rpc", "jersey", "ws")):
            role = StakeholderRole.RUNNER_PARTICIPANT
        else:
            role = StakeholderRole.SPECTATOR_GENERAL_PUBLIC

        aspects: list[AspectScore] = []
        for asp, kws in ASPECT_KEYWORDS.items():
            if any(k in text_l for k in kws):
                aspects.append(AspectScore(aspect=asp, sentiment=sentiment, evidence=post.text[:80]))

        lang = LanguageCode.EN if all(ord(c) < 128 for c in post.text) and "lari" not in text_l else LanguageCode.ID
        if any(w in text_l for w in ("lur", "cah", "wong", "ora", "piye", "apik", "elek")):
            lang = LanguageCode.JV

        return PostAnalysis(
            post_id=post.id,
            sentiment=sentiment,
            confidence=0.82,
            discussed_edition=discussed_ed,
            discussed_phase=discussed_ph,
            stakeholder_role=role,
            is_sarcastic=is_sarcastic,
            sarcasm_note="Ironic praise paired with complaint cue." if is_sarcastic else None,
            language=lang,
            english_translation="" if lang == LanguageCode.EN else f"[Offline Translation] {post.text[:160]}",
            is_relevant=True,
            summary_reason="Rule-based offline classification.",
            aspects=aspects,
        )

    def analyze_pending(self, *, limit: int | None = None, force: bool = False) -> dict[str, int]:
        pending = self.db.get_unanalyzed_posts(limit=limit, force=force, include_official=True)
        if not pending:
            return {"queued": 0, "analyzed": 0, "batches": 0}
        analyses = [self.analyze_post(p) for p in pending]
        saved = self.db.save_analyses(
            analyses,
            model_name=self.model_name,
            prompt_version=self.config.gemini.prompt_version,
        )
        return {"queued": len(pending), "analyzed": saved, "batches": 1}
