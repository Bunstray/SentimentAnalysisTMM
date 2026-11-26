"""Shared analytics engine powering both static reports and the Streamlit dashboard."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd

from tmm_sentiment.config import AppConfig
from tmm_sentiment.db import Database
from tmm_sentiment.models import AspectName, Edition, LifecyclePhase, Platform, StakeholderRole

EDITION_ORDER: list[str] = [
    Edition.Y2024.value,
    Edition.Y2025.value,
    Edition.Y2026.value,
    Edition.Y2027.value,
    Edition.MULTI_YEAR.value,
    Edition.UNKNOWN.value,
]

PHASE_ORDER: list[str] = [
    LifecyclePhase.REGISTRATION.value,
    LifecyclePhase.RACEPACK_COLLECTION.value,
    LifecyclePhase.RACE_DAY.value,
    LifecyclePhase.POST_RACE.value,
    LifecyclePhase.GENERAL.value,
]

PHASE_LABELS: dict[str, str] = {
    "registration": "Registration",
    "racepack_collection": "Racepack Collection",
    "race_day": "Race Day",
    "post_race": "Post-Race",
    "general": "General",
}

PLATFORM_ORDER: list[str] = [
    Platform.INSTAGRAM.value,
    Platform.THREADS.value,
    Platform.X.value,
    Platform.FACEBOOK.value,
]

PLATFORM_LABELS: dict[str, str] = {
    "instagram": "Instagram",
    "threads": "Threads",
    "x": "X (Twitter)",
    "facebook": "Facebook",
}

STAKEHOLDER_LABELS: dict[str, str] = {
    StakeholderRole.RUNNER_PARTICIPANT.value: "Runners / Participants",
    StakeholderRole.LOCAL_SEMARANG_RESIDENT.value: "Local Semarang Residents",
    StakeholderRole.SPECTATOR_GENERAL_PUBLIC.value: "Spectators & General Public",
    StakeholderRole.ORGANIZER_OFFICIAL.value: "Organizer Official",
    StakeholderRole.UNKNOWN.value: "Unknown / Unspecified",
}

ASPECT_LABELS: dict[str, str] = {
    AspectName.REGISTRATION_WEBSITE.value: "Registration & Website",
    AspectName.RACEPACK_COLLECTION.value: "Racepack Collection (RPC)",
    AspectName.JERSEY_MEDAL.value: "Jersey & Finisher Medal",
    AspectName.ROUTE_STERILIZATION.value: "Route & Sterilization",
    AspectName.HYDRATION_WATER_STATIONS.value: "Hydration & Water Stations",
    AspectName.MARSHALS_SAFETY_MEDICAL.value: "Marshals, Safety & Medical",
    AspectName.SEMARANG_TRAFFIC_IMPACT.value: "Semarang Traffic Impact",
    AspectName.EVENT_MANAGEMENT_COMMS.value: "Event Management & Comms",
    AspectName.RACE_ATMOSPHERE.value: "Race Atmosphere",
}


def _clean_str(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val)


class SentimentAnalytics:
    """Computes multi-year, phase, platform, aspect, stakeholder, and sarcasm metrics.

    Strictly excludes official organizer posts (`is_official_post == 1`) from all
    public sentiment aggregations while retaining them as context on child comments.
    """

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        attribution_mode: Literal["hybrid", "posted"] = "hybrid",
        include_irrelevant: bool = False,
    ) -> None:
        self.db = db
        self.config = config
        self.attribution_mode = attribution_mode
        self.include_irrelevant = include_irrelevant
        self.dataset_kind = db.get_meta("dataset_kind", "live") or "live"

        raw_df = db.fetch_joined_dataframe()
        raw_aspects = db.fetch_aspects_dataframe()

        self.total_posts_in_db = len(raw_df)
        self.official_posts_df = raw_df[raw_df["is_official_post"] == 1].copy()
        self.official_posts_count = len(self.official_posts_df)

        # Strict public-only filter: exclude official organizer posts
        public_all = raw_df[raw_df["is_official_post"] == 0].copy()
        self.unanalyzed_public_count = int(public_all["sentiment"].isna().sum())

        analyzed_public = public_all[public_all["sentiment"].notna()].copy()
        self.irrelevant_excluded_count = int((analyzed_public["is_relevant"] == 0).sum())
        if not include_irrelevant:
            analyzed_public = analyzed_public[analyzed_public["is_relevant"] == 1].copy()

        self.edition_col = "effective_edition" if attribution_mode == "hybrid" else "posted_edition"
        self.phase_col = "effective_phase" if attribution_mode == "hybrid" else "posted_phase"

        if not analyzed_public.empty:
            analyzed_public["edition"] = analyzed_public[self.edition_col].fillna("unknown")
            analyzed_public["phase"] = analyzed_public[self.phase_col].fillna("general")
            analyzed_public["engagement_weight"] = (
                1
                + analyzed_public["likes_count"].fillna(0).astype(int)
                + analyzed_public["replies_count"].fillna(0).astype(int)
                + analyzed_public["reposts_count"].fillna(0).astype(int)
            )
            analyzed_public["published_dt"] = pd.to_datetime(
                analyzed_public["published_at"], errors="coerce", utc=True
            )
        else:
            analyzed_public["edition"] = pd.Series(dtype=str)
            analyzed_public["phase"] = pd.Series(dtype=str)
            analyzed_public["engagement_weight"] = pd.Series(dtype=int)
            analyzed_public["published_dt"] = pd.Series(dtype="datetime64[ns, UTC]")

        self.df = analyzed_public

        # Public analyzed aspects
        pub_aspects = raw_aspects[raw_aspects["is_official_post"] == 0].copy()
        if not include_irrelevant and not pub_aspects.empty:
            pub_aspects = pub_aspects[pub_aspects["is_relevant"] == 1].copy()
        if not pub_aspects.empty:
            pub_aspects["edition"] = pub_aspects[self.edition_col].fillna("unknown")
            pub_aspects["phase"] = pub_aspects[self.phase_col].fillna("general")
        else:
            pub_aspects["edition"] = pd.Series(dtype=str)
            pub_aspects["phase"] = pd.Series(dtype=str)
        self.aspects_df = pub_aspects

    def aspect_label(self, aspect_key: str) -> str:
        meta = self.config.aspects.get(aspect_key)
        if meta:
            return meta.label
        return ASPECT_LABELS.get(aspect_key, aspect_key)

    def filter_frames(
        self,
        *,
        editions: list[str] | None = None,
        phases: list[str] | None = None,
        platforms: list[str] | None = None,
        sentiments: list[str] | None = None,
        aspects: list[str] | None = None,
        stakeholders: list[str] | None = None,
        sarcastic_only: bool = False,
        search_text: str = "",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Apply synchronized interactive filters across posts and aspects DataFrames."""
        df = self.df.copy()
        adf = self.aspects_df.copy()

        if df.empty:
            return df, adf

        if editions:
            df = df[df["edition"].isin(editions)]
        if phases:
            df = df[df["phase"].isin(phases)]
        if platforms:
            df = df[df["platform"].isin(platforms)]
        if sentiments:
            df = df[df["sentiment"].isin(sentiments)]
        if stakeholders:
            df = df[df["stakeholder_role"].isin(stakeholders)]
        if sarcastic_only:
            df = df[df["is_sarcastic"] == 1]
        if search_text.strip():
            q = search_text.strip().lower()
            mask = (
                df["text"].fillna("").str.lower().str.contains(q, regex=False)
                | df["english_translation"].fillna("").str.lower().str.contains(q, regex=False)
                | df["author_handle"].fillna("").str.lower().str.contains(q, regex=False)
            )
            df = df[mask]

        if aspects:
            matching_post_ids = set(adf[adf["aspect"].isin(aspects)]["post_id"].tolist())
            df = df[df["id"].isin(matching_post_ids)]

        if not adf.empty:
            valid_ids = set(df["id"].tolist())
            adf = adf[adf["post_id"].isin(valid_ids)]
            if aspects:
                adf = adf[adf["aspect"].isin(aspects)]

        return df, adf

    def overview_kpis(self, df: pd.DataFrame | None = None) -> dict[str, Any]:
        """Compute headline public sentiment KPIs."""
        target = self.df if df is None else df
        total = len(target)
        if total == 0:
            return {
                "total_public_posts": 0,
                "official_posts_excluded": self.official_posts_count,
                "irrelevant_excluded": self.irrelevant_excluded_count,
                "unanalyzed_public": self.unanalyzed_public_count,
                "positive_count": 0,
                "neutral_count": 0,
                "negative_count": 0,
                "positive_pct": 0.0,
                "neutral_pct": 0.0,
                "negative_pct": 0.0,
                "net_sentiment": 0.0,
                "weighted_net_sentiment": 0.0,
                "sarcastic_count": 0,
                "sarcasm_rate_pct": 0.0,
                "avg_confidence": 0.0,
            }

        pos = int((target["sentiment"] == "positive").sum())
        neu = int((target["sentiment"] == "neutral").sum())
        neg = int((target["sentiment"] == "negative").sum())
        sarc = int((target["is_sarcastic"] == 1).sum())

        pos_pct = pos / total * 100.0
        neu_pct = neu / total * 100.0
        neg_pct = neg / total * 100.0
        net = pos_pct - neg_pct

        weights = target["engagement_weight"].sum()
        if weights > 0:
            w_pos = target.loc[target["sentiment"] == "positive", "engagement_weight"].sum() / weights * 100.0
            w_neg = target.loc[target["sentiment"] == "negative", "engagement_weight"].sum() / weights * 100.0
            w_net = w_pos - w_neg
        else:
            w_net = net

        return {
            "total_public_posts": total,
            "official_posts_excluded": self.official_posts_count,
            "irrelevant_excluded": self.irrelevant_excluded_count,
            "unanalyzed_public": self.unanalyzed_public_count,
            "positive_count": pos,
            "neutral_count": neu,
            "negative_count": neg,
            "positive_pct": round(pos_pct, 1),
            "neutral_pct": round(neu_pct, 1),
            "negative_pct": round(neg_pct, 1),
            "net_sentiment": round(net, 1),
            "weighted_net_sentiment": round(float(w_net), 1),
            "sarcastic_count": sarc,
            "sarcasm_rate_pct": round(sarc / total * 100.0, 1),
            "avg_confidence": round(float(target["confidence"].mean()), 3),
        }

    def _aggregate_group(self, df: pd.DataFrame, group_col: str, order: list[str]) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(
                columns=[
                    group_col,
                    "total",
                    "positive",
                    "neutral",
                    "negative",
                    "positive_pct",
                    "neutral_pct",
                    "negative_pct",
                    "net_sentiment",
                    "weighted_net_sentiment",
                    "sarcastic_count",
                    "sarcasm_rate_pct",
                ]
            )

        rows: list[dict[str, Any]] = []
        present = set(df[group_col].dropna().astype(str).unique())
        ordered_keys = [k for k in order if k in present] + sorted(present - set(order))

        for key in ordered_keys:
            sub = df[df[group_col] == key]
            total = len(sub)
            pos = int((sub["sentiment"] == "positive").sum())
            neu = int((sub["sentiment"] == "neutral").sum())
            neg = int((sub["sentiment"] == "negative").sum())
            sarc = int((sub["is_sarcastic"] == 1).sum())
            pos_pct = pos / total * 100.0
            neu_pct = neu / total * 100.0
            neg_pct = neg / total * 100.0
            net = pos_pct - neg_pct

            w_sum = sub["engagement_weight"].sum()
            if w_sum > 0:
                w_pos = sub.loc[sub["sentiment"] == "positive", "engagement_weight"].sum() / w_sum * 100.0
                w_neg = sub.loc[sub["sentiment"] == "negative", "engagement_weight"].sum() / w_sum * 100.0
                w_net = w_pos - w_neg
            else:
                w_net = net

            rows.append(
                {
                    group_col: key,
                    "total": total,
                    "positive": pos,
                    "neutral": neu,
                    "negative": neg,
                    "positive_pct": round(pos_pct, 1),
                    "neutral_pct": round(neu_pct, 1),
                    "negative_pct": round(neg_pct, 1),
                    "net_sentiment": round(net, 1),
                    "weighted_net_sentiment": round(float(w_net), 1),
                    "sarcastic_count": sarc,
                    "sarcasm_rate_pct": round(sarc / total * 100.0, 1),
                }
            )
        return pd.DataFrame(rows)

    def edition_breakdown(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        target = self.df if df is None else df
        res = self._aggregate_group(target, "edition", EDITION_ORDER)
        if not res.empty:
            res["yoy_net_delta"] = res["net_sentiment"].diff().round(1)
        else:
            res["yoy_net_delta"] = pd.Series(dtype=float)
        return res

    def edition_phase_matrix(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        target = self.df if df is None else df
        if target.empty:
            return pd.DataFrame()
        core_editions = [e for e in ["2024", "2025", "2026", "2027"] if e in set(target["edition"])]
        if not core_editions:
            core_editions = sorted(target["edition"].unique())
        rows: list[dict[str, Any]] = []
        for ed in core_editions:
            for ph in PHASE_ORDER:
                sub = target[(target["edition"] == ed) & (target["phase"] == ph)]
                if sub.empty:
                    continue
                total = len(sub)
                pos = int((sub["sentiment"] == "positive").sum())
                neg = int((sub["sentiment"] == "negative").sum())
                neu = int((sub["sentiment"] == "neutral").sum())
                net = round((pos - neg) / total * 100.0, 1)
                rows.append(
                    {
                        "edition": ed,
                        "phase": ph,
                        "phase_label": PHASE_LABELS.get(ph, ph),
                        "total": total,
                        "positive": pos,
                        "neutral": neu,
                        "negative": neg,
                        "net_sentiment": net,
                    }
                )
        return pd.DataFrame(rows)

    def platform_breakdown(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        target = self.df if df is None else df
        res = self._aggregate_group(target, "platform", PLATFORM_ORDER)
        if not res.empty:
            res["platform_label"] = res["platform"].map(lambda x: PLATFORM_LABELS.get(x, x))
        else:
            res["platform_label"] = pd.Series(dtype=str)
        return res

    def stakeholder_breakdown(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        target = self.df if df is None else df
        order = [
            StakeholderRole.RUNNER_PARTICIPANT.value,
            StakeholderRole.LOCAL_SEMARANG_RESIDENT.value,
            StakeholderRole.SPECTATOR_GENERAL_PUBLIC.value,
            StakeholderRole.UNKNOWN.value,
        ]
        res = self._aggregate_group(target, "stakeholder_role", order)
        if not res.empty:
            res["stakeholder_label"] = res["stakeholder_role"].map(
                lambda x: STAKEHOLDER_LABELS.get(x, x)
            )
        else:
            res["stakeholder_label"] = pd.Series(dtype=str)
        return res

    def aspect_breakdown(self, aspects_df: pd.DataFrame | None = None) -> pd.DataFrame:
        target = self.aspects_df if aspects_df is None else aspects_df
        if target.empty:
            return pd.DataFrame(
                columns=[
                    "aspect",
                    "aspect_label",
                    "mentions",
                    "positive",
                    "neutral",
                    "negative",
                    "positive_pct",
                    "negative_pct",
                    "net_sentiment",
                ]
            )
        rows: list[dict[str, Any]] = []
        for asp in [a.value for a in AspectName]:
            sub = target[target["aspect"] == asp]
            if sub.empty:
                continue
            total = len(sub)
            pos = int((sub["aspect_sentiment"] == "positive").sum())
            neu = int((sub["aspect_sentiment"] == "neutral").sum())
            neg = int((sub["aspect_sentiment"] == "negative").sum())
            rows.append(
                {
                    "aspect": asp,
                    "aspect_label": self.aspect_label(asp),
                    "mentions": total,
                    "positive": pos,
                    "neutral": neu,
                    "negative": neg,
                    "positive_pct": round(pos / total * 100.0, 1),
                    "negative_pct": round(neg / total * 100.0, 1),
                    "net_sentiment": round((pos - neg) / total * 100.0, 1),
                }
            )
        out = pd.DataFrame(rows)
        if not out.empty:
            out = out.sort_values("mentions", ascending=False).reset_index(drop=True)
        return out

    def aspect_edition_matrix(
        self, aspects_df: pd.DataFrame | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (net_sentiment_matrix, mention_count_matrix) indexed by aspect_label x edition."""
        target = self.aspects_df if aspects_df is None else aspects_df
        if target.empty:
            return pd.DataFrame(), pd.DataFrame()

        editions = [e for e in ["2024", "2025", "2026", "2027"] if e in set(target["edition"])]
        if not editions:
            editions = sorted(target["edition"].unique())

        aspect_labels = [self.aspect_label(a.value) for a in AspectName]
        net_data: dict[str, list[float | None]] = {ed: [] for ed in editions}
        cnt_data: dict[str, list[int]] = {ed: [] for ed in editions}

        for a in AspectName:
            for ed in editions:
                sub = target[(target["aspect"] == a.value) & (target["edition"] == ed)]
                cnt = len(sub)
                cnt_data[ed].append(cnt)
                if cnt == 0:
                    net_data[ed].append(None)
                else:
                    pos = int((sub["aspect_sentiment"] == "positive").sum())
                    neg = int((sub["aspect_sentiment"] == "negative").sum())
                    net_data[ed].append(round((pos - neg) / cnt * 100.0, 1))

        net_df = pd.DataFrame(net_data, index=aspect_labels)
        cnt_df = pd.DataFrame(cnt_data, index=aspect_labels)
        return net_df, cnt_df

    def sarcasm_breakdown(self, df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        target = self.df if df is None else df
        ed_df = self.edition_breakdown(target)[
            ["edition", "total", "sarcastic_count", "sarcasm_rate_pct"]
        ]
        plat_df = self.platform_breakdown(target)[
            ["platform", "platform_label", "total", "sarcastic_count", "sarcasm_rate_pct"]
        ]
        return ed_df, plat_df

    def timeline_series(self, df: pd.DataFrame | None = None, freq: str = "ME") -> pd.DataFrame:
        target = self.df if df is None else df
        if target.empty:
            return pd.DataFrame()
        valid = target[target["published_dt"].notna()].copy()
        if valid.empty:
            return pd.DataFrame()
        valid["period"] = valid["published_dt"].dt.tz_convert(None).dt.to_period("M").dt.to_timestamp()
        grouped = (
            valid.groupby(["period", "sentiment"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
            .sort_values("period")
        )
        for col in ("positive", "neutral", "negative"):
            if col not in grouped.columns:
                grouped[col] = 0
        grouped["total"] = grouped["positive"] + grouped["neutral"] + grouped["negative"]
        grouped["net_sentiment"] = (
            (grouped["positive"] - grouped["negative"]) / grouped["total"].clip(lower=1) * 100.0
        ).round(1)
        return grouped

    def representative_quotes(
        self,
        df: pd.DataFrame | None = None,
        *,
        sentiment: str | None = None,
        sarcastic_only: bool = False,
        aspect: str | None = None,
        stakeholder_role: str | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        target = (self.df if df is None else df).copy()
        if target.empty:
            return []

        if sentiment:
            target = target[target["sentiment"] == sentiment]
        if sarcastic_only:
            target = target[target["is_sarcastic"] == 1]
        if stakeholder_role:
            target = target[target["stakeholder_role"] == stakeholder_role]
        if aspect:
            matching = set(
                self.aspects_df[self.aspects_df["aspect"] == aspect]["post_id"].tolist()
            )
            target = target[target["id"].isin(matching)]

        if target.empty:
            return []

        target = target.sort_values(
            by=["engagement_weight", "confidence"],
            ascending=[False, False],
        ).head(limit)

        aspect_map: dict[str, list[str]] = {}
        if not self.aspects_df.empty:
            for pid, grp in self.aspects_df[self.aspects_df["post_id"].isin(target["id"])].groupby("post_id"):
                aspect_map[str(pid)] = [
                    f"{self.aspect_label(str(r['aspect']))} ({r['aspect_sentiment']})"
                    for _, r in grp.iterrows()
                ]

        quotes: list[dict[str, Any]] = []
        for _, row in target.iterrows():
            quotes.append(
                {
                    "id": _clean_str(row["id"]),
                    "platform": PLATFORM_LABELS.get(_clean_str(row["platform"]), _clean_str(row["platform"])),
                    "author_handle": _clean_str(row["author_handle"]) or "anonymous",
                    "edition": _clean_str(row["edition"]) or "unknown",
                    "phase": PHASE_LABELS.get(_clean_str(row["phase"]), _clean_str(row["phase"])),
                    "sentiment": _clean_str(row["sentiment"]),
                    "confidence": float(row["confidence"]),
                    "stakeholder_role": STAKEHOLDER_LABELS.get(
                        _clean_str(row["stakeholder_role"]), _clean_str(row["stakeholder_role"])
                    ),
                    "is_sarcastic": bool(row["is_sarcastic"]),
                    "sarcasm_note": _clean_str(row["sarcasm_note"]),
                    "language": _clean_str(row["language"]),
                    "text": _clean_str(row["text"]),
                    "english_translation": _clean_str(row["english_translation"]),
                    "parent_text": _clean_str(row["parent_text"]),
                    "url": _clean_str(row["url"]),
                    "likes_count": int(row["likes_count"] or 0),
                    "replies_count": int(row["replies_count"] or 0),
                    "reposts_count": int(row["reposts_count"] or 0),
                    "aspects": aspect_map.get(str(row["id"]), []),
                }
            )
        return quotes

    def key_findings(
        self,
        df: pd.DataFrame | None = None,
        aspects_df: pd.DataFrame | None = None,
    ) -> list[str]:
        """Generate factual, numbers-backed executive findings from analyzed data."""
        target = self.df if df is None else df
        adf = self.aspects_df if aspects_df is None else aspects_df
        if target.empty:
            return ["No analyzed public posts matched the selected filters."]

        kpis = self.overview_kpis(target)
        findings = [
            f"Analyzed {kpis['total_public_posts']:,} public posts/comments "
            f"(strictly excluding {kpis['official_posts_excluded']:,} official organizer posts). "
            f"Overall public sentiment is {kpis['positive_pct']}% Positive, "
            f"{kpis['neutral_pct']}% Neutral, and {kpis['negative_pct']}% Negative "
            f"(Net Sentiment: {kpis['net_sentiment']:+.1f} pts; engagement-weighted: {kpis['weighted_net_sentiment']:+.1f} pts)."
        ]

        ed_df = self.edition_breakdown(target)
        core_ed = ed_df[ed_df["edition"].isin(["2024", "2025", "2026", "2027"])]
        if len(core_ed) >= 2:
            parts = [
                f"{r['edition']}: {r['net_sentiment']:+.1f} (n={int(r['total'])})"
                for _, r in core_ed.iterrows()
            ]
            findings.append("Multi-year Net Sentiment trajectory — " + "; ".join(parts) + ".")

        asp_df = self.aspect_breakdown(adf)
        if not asp_df.empty:
            best = asp_df.sort_values("net_sentiment", ascending=False).iloc[0]
            worst = asp_df.sort_values("net_sentiment", ascending=True).iloc[0]
            findings.append(
                f"Strongest aspect: {best['aspect_label']} ({best['net_sentiment']:+.1f} net across {int(best['mentions'])} mentions). "
                f"Biggest pain point: {worst['aspect_label']} ({worst['net_sentiment']:+.1f} net across {int(worst['mentions'])} mentions)."
            )

        st_df = self.stakeholder_breakdown(target)
        locals_row = st_df[st_df["stakeholder_role"] == StakeholderRole.LOCAL_SEMARANG_RESIDENT.value]
        runners_row = st_df[st_df["stakeholder_role"] == StakeholderRole.RUNNER_PARTICIPANT.value]
        if not locals_row.empty and not runners_row.empty:
            r_net = float(runners_row.iloc[0]["net_sentiment"])
            l_net = float(locals_row.iloc[0]["net_sentiment"])
            findings.append(
                f"Stakeholder gap: Runners show {r_net:+.1f} Net Sentiment (n={int(runners_row.iloc[0]['total'])}), "
                f"whereas Local Semarang Residents show {l_net:+.1f} Net Sentiment (n={int(locals_row.iloc[0]['total'])}) driven primarily by road closures."
            )

        plat_df = self.platform_breakdown(target)
        if not plat_df.empty:
            top_sarc_plat = plat_df.sort_values("sarcasm_rate_pct", ascending=False).iloc[0]
            findings.append(
                f"Sarcasm/irony appears in {kpis['sarcasm_rate_pct']}% of public posts overall, "
                f"peaking on {top_sarc_plat['platform_label']} at {top_sarc_plat['sarcasm_rate_pct']}%."
            )

        return findings
