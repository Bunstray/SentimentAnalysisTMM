"""Interactive Streamlit dashboard for Tugu Muda Marathon sentiment analysis."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tmm_sentiment.analytics import (
    ASPECT_LABELS,
    EDITION_ORDER,
    PHASE_LABELS,
    PHASE_ORDER,
    PLATFORM_LABELS,
    PLATFORM_ORDER,
    STAKEHOLDER_LABELS,
    SentimentAnalytics,
)
from tmm_sentiment.config import PROJECT_ROOT, load_config
from tmm_sentiment.db import Database
from tmm_sentiment.models import AspectName, StakeholderRole

st.set_page_config(
    page_title="Tugu Muda Marathon Sentiment Dashboard",
    page_icon="🏃",
    layout="wide",
)

POS_COLOR = "#16A34A"
NEU_COLOR = "#64748B"
NEG_COLOR = "#DC2626"
ACCENT_COLOR = "#1D4ED8"
WARN_COLOR = "#D97706"


def _discover_databases(default_db_str: str) -> list[str]:
    candidates: list[str] = []
    if default_db_str:
        candidates.append(default_db_str)
    data_dir = PROJECT_ROOT / "data"
    if data_dir.exists():
        for db_file in sorted(data_dir.glob("*.db")):
            rel = str(db_file.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if rel not in candidates and str(db_file) not in candidates:
                candidates.append(rel)
    if "data/tmm_sentiment.db" not in candidates:
        candidates.append("data/tmm_sentiment.db")
    if "data/demo_tmm.db" not in candidates:
        candidates.append("data/demo_tmm.db")
    return candidates


def _render_quote_cards(quotes: list[dict[str, Any]], show_translation: bool) -> None:
    if not quotes:
        st.info("No matching quotes found for the current filters.")
        return
    for q in quotes:
        badge_icon = {"positive": "🟢", "neutral": "⚪", "negative": "🔴"}.get(
            str(q["sentiment"]), "⚪"
        )
        sarc_tag = " · ⚠️ SARCASTIC/IRONIC" if q["is_sarcastic"] else ""
        header = (
            f"{badge_icon} **{str(q['sentiment']).upper()}**{sarc_tag} | "
            f"**{q['platform']}** (`@{q['author_handle']}`) | "
            f"Edition **{q['edition']}** ({q['phase']}) | {q['stakeholder_role']} | "
            f"♥ {q['likes_count']} · 💬 {q['replies_count']}"
        )
        with st.container(border=True):
            st.markdown(header)
            st.markdown(f"> {q['text']}")
            if show_translation and q["english_translation"]:
                st.caption(f"**English Translation:** {q['english_translation']}")
            if q["sarcasm_note"]:
                st.caption(f"**Sarcasm Note:** {q['sarcasm_note']}")
            if q["aspects"]:
                st.caption("**Aspects:** " + " · ".join(q["aspects"]))
            if q["parent_text"]:
                st.caption(f"**Replying to parent/official post:** \"{q['parent_text'][:220]}\"")


def main() -> None:
    config = load_config()
    env_db = os.getenv("TMM_DB_PATH", config.db_path)

    st.title("Tugu Muda Marathon — Multi-Year Sentiment Analysis")
    st.caption(
        "Cross-platform runner, spectator & Semarang community intelligence across "
        "Instagram, Threads, X, and Facebook (2024–2027)."
    )

    with st.sidebar:
        st.header("Data & Filters")
        db_options = _discover_databases(env_db)
        selected_db = st.selectbox("Database", options=db_options, index=0)
        custom_db = st.text_input("Or custom DB path", value="")
        chosen_db_raw = custom_db.strip() or selected_db
        chosen_db_path = config.resolve_path(chosen_db_raw)

        attribution_label = st.radio(
            "Edition & Phase Attribution",
            options=["Hybrid (Discussed + Timestamp)", "Posted Timestamp Only"],
            index=0,
        )
        attribution_mode = "hybrid" if attribution_label.startswith("Hybrid") else "posted"

        show_translation = st.toggle("Show English Translation", value=True)
        include_irrelevant = st.toggle("Include Irrelevant Noise", value=False)

    if not chosen_db_path.exists():
        st.warning(
            f"Database file not found at `{chosen_db_path}`. "
            "Run `tmm-sentiment demo` to generate a sample database or `tmm-sentiment scrape` + `analyze` for live data."
        )
        return

    db = Database(chosen_db_path)
    analytics = SentimentAnalytics(
        db=db,
        config=config,
        attribution_mode=attribution_mode,
        include_irrelevant=include_irrelevant,
    )

    if analytics.dataset_kind == "demo":
        st.warning(
            f"**DEMO DATA:** Currently viewing sample demonstration fixtures (`{chosen_db_path}`), "
            "not live scraped social media posts."
        )

    if analytics.df.empty:
        st.info(
            f"Database `{chosen_db_path}` has {analytics.total_posts_in_db} posts "
            f"({analytics.official_posts_count} official, {analytics.unanalyzed_public_count} unanalyzed public). "
            "Run `tmm-sentiment analyze` (or `tmm-sentiment demo`) to populate sentiment results."
        )
        return

    with st.sidebar:
        st.divider()
        present_editions = [
            e for e in EDITION_ORDER if e in set(analytics.df["edition"].unique())
        ]
        sel_editions = st.multiselect("Editions", options=present_editions, default=present_editions)

        present_phases = [p for p in PHASE_ORDER if p in set(analytics.df["phase"].unique())]
        sel_phases = st.multiselect(
            "Lifecycle Phases",
            options=present_phases,
            default=present_phases,
            format_func=lambda p: PHASE_LABELS.get(p, p),
        )

        present_platforms = [
            p for p in PLATFORM_ORDER if p in set(analytics.df["platform"].unique())
        ]
        sel_platforms = st.multiselect(
            "Platforms",
            options=present_platforms,
            default=present_platforms,
            format_func=lambda p: PLATFORM_LABELS.get(p, p),
        )

        sel_sentiments = st.multiselect(
            "Sentiments",
            options=["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
        )

        all_aspects = [a.value for a in AspectName]
        sel_aspects = st.multiselect(
            "Filter by Aspect (optional)",
            options=all_aspects,
            default=[],
            format_func=lambda a: ASPECT_LABELS.get(a, a),
        )

        present_stakeholders = [
            s
            for s in [
                StakeholderRole.RUNNER_PARTICIPANT.value,
                StakeholderRole.LOCAL_SEMARANG_RESIDENT.value,
                StakeholderRole.SPECTATOR_GENERAL_PUBLIC.value,
                StakeholderRole.UNKNOWN.value,
            ]
            if s in set(analytics.df["stakeholder_role"].unique())
        ]
        sel_stakeholders = st.multiselect(
            "Stakeholder Roles",
            options=present_stakeholders,
            default=present_stakeholders,
            format_func=lambda s: STAKEHOLDER_LABELS.get(s, s),
        )

        sarcastic_only = st.checkbox("Sarcastic / Ironic posts only", value=False)

    fdf, fadf = analytics.filter_frames(
        editions=sel_editions,
        phases=sel_phases,
        platforms=sel_platforms,
        sentiments=sel_sentiments,
        aspects=sel_aspects or None,
        stakeholders=sel_stakeholders,
        sarcastic_only=sarcastic_only,
    )

    kpis = analytics.overview_kpis(fdf)
    st.info(
        f"**Official Post Hygiene:** Strictly excluded **{kpis['official_posts_excluded']}** official organizer "
        f"posts from public sentiment totals (retained only as comment parent context). "
        f"Irrelevant items filtered: **{kpis['irrelevant_excluded']}**."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Public Posts Analyzed", f"{kpis['total_public_posts']:,}")
    c2.metric("Positive Share", f"{kpis['positive_pct']}%", f"{kpis['positive_count']} posts")
    c3.metric("Negative Share", f"{kpis['negative_pct']}%", f"{kpis['negative_count']} posts")
    c4.metric(
        "Net Sentiment",
        f"{kpis['net_sentiment']:+.1f}",
        f"Weighted: {kpis['weighted_net_sentiment']:+.1f}",
    )
    c5.metric("Sarcasm Rate", f"{kpis['sarcasm_rate_pct']}%", f"{kpis['sarcastic_count']} ironic")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Overview & Multi-Year Arc",
            "Aspect Deep-Dive (9 Aspects)",
            "Platform Comparison",
            "Stakeholders & Sarcasm",
            "Quote Explorer & Official Context",
        ]
    )

    with tab1:
        st.subheader("Key Executive Findings")
        for finding in analytics.key_findings(fdf, fadf):
            st.markdown(f"- {finding}")

        ed_df = analytics.edition_breakdown(fdf)
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Sentiment Split & Net Score by Edition")
            if not ed_df.empty:
                fig_ed = go.Figure()
                fig_ed.add_bar(name="Positive %", x=ed_df["edition"], y=ed_df["positive_pct"], marker_color=POS_COLOR)
                fig_ed.add_bar(name="Neutral %", x=ed_df["edition"], y=ed_df["neutral_pct"], marker_color=NEU_COLOR)
                fig_ed.add_bar(name="Negative %", x=ed_df["edition"], y=ed_df["negative_pct"], marker_color=NEG_COLOR)
                fig_ed.add_scatter(
                    name="Net Sentiment",
                    x=ed_df["edition"],
                    y=ed_df["net_sentiment"],
                    yaxis="y2",
                    mode="lines+markers+text",
                    text=[f"{v:+.1f}" for v in ed_df["net_sentiment"]],
                    textposition="top center",
                    line={"color": ACCENT_COLOR, "width": 3},
                )
                fig_ed.update_layout(
                    barmode="stack",
                    height=420,
                    yaxis={"title": "Share (%)", "range": [0, 108]},
                    yaxis2={"title": "Net Sentiment", "overlaying": "y", "side": "right", "range": [-105, 105]},
                    legend={"orientation": "h", "y": 1.12},
                )
                st.plotly_chart(fig_ed, width="stretch")
                st.dataframe(ed_df, width="stretch", hide_index=True)

        with col_right:
            st.subheader("Edition × Lifecycle Phase Net Sentiment")
            ep_df = analytics.edition_phase_matrix(fdf)
            if not ep_df.empty:
                piv_net = ep_df.pivot(index="phase_label", columns="edition", values="net_sentiment")
                piv_cnt = ep_df.pivot(index="phase_label", columns="edition", values="total")
                ordered_idx = [
                    PHASE_LABELS[p] for p in PHASE_ORDER if PHASE_LABELS.get(p) in piv_net.index
                ]
                piv_net = piv_net.reindex(ordered_idx)
                piv_cnt = piv_cnt.reindex(ordered_idx)
                text_grid = [
                    [
                        f"{val:+.1f}<br>(n={int(cnt)})" if pd.notna(val) and pd.notna(cnt) else "—"
                        for val, cnt in zip(row_v, row_c, strict=True)
                    ]
                    for row_v, row_c in zip(piv_net.to_numpy(), piv_cnt.to_numpy(), strict=True)
                ]
                fig_ep = go.Figure(
                    data=go.Heatmap(
                        z=piv_net.to_numpy(),
                        x=piv_net.columns.tolist(),
                        y=piv_net.index.tolist(),
                        text=text_grid,
                        texttemplate="%{text}",
                        colorscale="RdYlGn",
                        zmin=-100,
                        zmax=100,
                    )
                )
                fig_ep.update_layout(height=420)
                st.plotly_chart(fig_ep, width="stretch")

        tl_df = analytics.timeline_series(fdf)
        if not tl_df.empty:
            st.subheader("Monthly Public Discussion Volume & Net Sentiment")
            fig_tl = go.Figure()
            fig_tl.add_bar(name="Positive", x=tl_df["period"], y=tl_df["positive"], marker_color=POS_COLOR)
            fig_tl.add_bar(name="Neutral", x=tl_df["period"], y=tl_df["neutral"], marker_color=NEU_COLOR)
            fig_tl.add_bar(name="Negative", x=tl_df["period"], y=tl_df["negative"], marker_color=NEG_COLOR)
            fig_tl.update_layout(barmode="stack", height=320, yaxis_title="Post Count")
            st.plotly_chart(fig_tl, width="stretch")

    with tab2:
        st.subheader("9 Marathon Aspects Performance")
        asp_df = analytics.aspect_breakdown(fadf)
        if asp_df.empty:
            st.info("No aspect scores matched the current filters.")
        else:
            c_left, c_right = st.columns(2)
            with c_left:
                sorted_asp = asp_df.sort_values("net_sentiment", ascending=True)
                fig_asp = go.Figure(
                    go.Bar(
                        x=sorted_asp["net_sentiment"],
                        y=sorted_asp["aspect_label"],
                        orientation="h",
                        marker_color=[POS_COLOR if v >= 0 else NEG_COLOR for v in sorted_asp["net_sentiment"]],
                        text=[
                            f"{v:+.1f} (n={int(n)})"
                            for v, n in zip(sorted_asp["net_sentiment"], sorted_asp["mentions"], strict=True)
                        ],
                        textposition="outside",
                    )
                )
                fig_asp.update_layout(
                    title="Aspect Net Sentiment Ranking",
                    xaxis={"title": "Net Sentiment", "range": [-120, 120]},
                    height=440,
                )
                st.plotly_chart(fig_asp, width="stretch")

            with c_right:
                net_mat, cnt_mat = analytics.aspect_edition_matrix(fadf)
                if not net_mat.empty:
                    text_mat = [
                        [
                            f"{v:+.0f} ({int(c)})" if pd.notna(v) and c > 0 else "—"
                            for v, c in zip(rv, rc, strict=True)
                        ]
                        for rv, rc in zip(net_mat.to_numpy(), cnt_mat.to_numpy(), strict=True)
                    ]
                    fig_hm = go.Figure(
                        data=go.Heatmap(
                            z=net_mat.to_numpy(),
                            x=net_mat.columns.tolist(),
                            y=net_mat.index.tolist(),
                            text=text_mat,
                            texttemplate="%{text}",
                            colorscale="RdYlGn",
                            zmin=-100,
                            zmax=100,
                        )
                    )
                    fig_hm.update_layout(title="Aspect × Edition Net Sentiment", height=440)
                    st.plotly_chart(fig_hm, width="stretch")

            st.dataframe(asp_df, width="stretch", hide_index=True)

            drill_aspect = st.selectbox(
                "Drill down into quotes for a specific aspect:",
                options=asp_df["aspect"].tolist(),
                format_func=lambda a: ASPECT_LABELS.get(a, a),
            )
            _render_quote_cards(
                analytics.representative_quotes(fdf, aspect=drill_aspect, limit=6),
                show_translation=show_translation,
            )

    with tab3:
        st.subheader("Instagram vs Threads vs X vs Facebook")
        plat_df = analytics.platform_breakdown(fdf)
        if not plat_df.empty:
            fig_plat = go.Figure()
            fig_plat.add_bar(name="Positive %", y=plat_df["platform_label"], x=plat_df["positive_pct"], orientation="h", marker_color=POS_COLOR)
            fig_plat.add_bar(name="Neutral %", y=plat_df["platform_label"], x=plat_df["neutral_pct"], orientation="h", marker_color=NEU_COLOR)
            fig_plat.add_bar(name="Negative %", y=plat_df["platform_label"], x=plat_df["negative_pct"], orientation="h", marker_color=NEG_COLOR)
            fig_plat.update_layout(barmode="stack", height=360, xaxis_title="Share (%)", yaxis={"autorange": "reversed"})
            st.plotly_chart(fig_plat, width="stretch")
            st.dataframe(plat_df, width="stretch", hide_index=True)

    with tab4:
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.subheader("Stakeholder Role Sentiment")
            st_df = analytics.stakeholder_breakdown(fdf)
            if not st_df.empty:
                fig_st = go.Figure(
                    go.Bar(
                        x=st_df["net_sentiment"],
                        y=st_df["stakeholder_label"],
                        orientation="h",
                        marker_color=[POS_COLOR if v >= 0 else NEG_COLOR for v in st_df["net_sentiment"]],
                        text=[
                            f"{v:+.1f} (n={int(n)})"
                            for v, n in zip(st_df["net_sentiment"], st_df["total"], strict=True)
                        ],
                        textposition="outside",
                    )
                )
                fig_st.update_layout(xaxis={"range": [-125, 125]}, yaxis={"autorange": "reversed"}, height=360)
                st.plotly_chart(fig_st, width="stretch")
                st.dataframe(st_df, width="stretch", hide_index=True)

        with col_s2:
            st.subheader("Sarcasm & Irony Prevalence")
            ed_sarc, plat_sarc = analytics.sarcasm_breakdown(fdf)
            if not plat_sarc.empty:
                fig_sc = go.Figure(
                    go.Bar(
                        x=plat_sarc["platform_label"],
                        y=plat_sarc["sarcasm_rate_pct"],
                        marker_color=WARN_COLOR,
                        text=[
                            f"{v}% ({int(c)})"
                            for v, c in zip(plat_sarc["sarcasm_rate_pct"], plat_sarc["sarcastic_count"], strict=True)
                        ],
                        textposition="outside",
                    )
                )
                fig_sc.update_layout(yaxis_title="Sarcasm Rate (%)", height=360)
                st.plotly_chart(fig_sc, width="stretch")
            if not ed_sarc.empty:
                st.dataframe(ed_sarc, width="stretch", hide_index=True)

        st.subheader("Sarcasm & Irony Spotlight")
        _render_quote_cards(
            analytics.representative_quotes(fdf, sarcastic_only=True, limit=8),
            show_translation=show_translation,
        )

    with tab5:
        st.subheader("Search & Export Public Posts + Parent Official Context")
        q_search = st.text_input("Search original text, English translation, or handle", value="")
        searched_df, _ = analytics.filter_frames(
            editions=sel_editions,
            phases=sel_phases,
            platforms=sel_platforms,
            sentiments=sel_sentiments,
            aspects=sel_aspects or None,
            stakeholders=sel_stakeholders,
            sarcastic_only=sarcastic_only,
            search_text=q_search,
        )
        st.caption(f"Showing {min(len(searched_df), 25)} top-engaged posts out of {len(searched_df)} matching rows.")

        if not searched_df.empty:
            export_cols = [
                "platform",
                "author_handle",
                "edition",
                "phase",
                "sentiment",
                "confidence",
                "stakeholder_role",
                "is_sarcastic",
                "sarcasm_note",
                "language",
                "text",
                "english_translation",
                "parent_text",
                "likes_count",
                "replies_count",
                "reposts_count",
                "url",
            ]
            csv_bytes = searched_df[export_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Filtered Dataset (CSV)",
                data=csv_bytes,
                file_name="tmm_sentiment_filtered.csv",
                mime="text/csv",
            )

        _render_quote_cards(
            analytics.representative_quotes(searched_df, limit=25),
            show_translation=show_translation,
        )


if __name__ == "__main__":
    main()
