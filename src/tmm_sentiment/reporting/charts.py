"""Publication-grade matplotlib chart generation for static TMM reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tmm_sentiment.analytics import PHASE_LABELS, PHASE_ORDER, SentimentAnalytics

COLOR_POS = "#16A34A"
COLOR_NEU = "#64748B"
COLOR_NEG = "#DC2626"
COLOR_ACCENT = "#1D4ED8"
COLOR_WARN = "#D97706"


def _save_empty_chart(path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4), dpi=180)
    ax.text(
        0.5,
        0.5,
        "No analyzed public data available for this chart.",
        ha="center",
        va="center",
        fontsize=11,
        color="#475569",
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_edition_trend(analytics: SentimentAnalytics, out_path: Path) -> Path:
    ed_df = analytics.edition_breakdown()
    if ed_df.empty:
        return _save_empty_chart(out_path, "Multi-Year Sentiment Trajectory (2024–2027)")

    fig, ax1 = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    x = np.arange(len(ed_df))
    width = 0.55

    pos = ed_df["positive_pct"].to_numpy()
    neu = ed_df["neutral_pct"].to_numpy()
    neg = ed_df["negative_pct"].to_numpy()

    ax1.bar(x, pos, width, label="Positive %", color=COLOR_POS, alpha=0.88)
    ax1.bar(x, neu, width, bottom=pos, label="Neutral %", color=COLOR_NEU, alpha=0.82)
    ax1.bar(x, neg, width, bottom=pos + neu, label="Negative %", color=COLOR_NEG, alpha=0.88)

    for idx, row in ed_df.iterrows():
        ax1.text(
            idx,
            102.5,
            f"n={int(row['total'])}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#334155",
            fontweight="bold",
        )

    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Share of Public Posts (%)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ed_df["edition"].tolist(), fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    net = ed_df["net_sentiment"].to_numpy()
    ax2.plot(x, net, color=COLOR_ACCENT, marker="o", linewidth=2.4, markersize=7, label="Net Sentiment")
    ax2.axhline(0, color="#0F172A", linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.set_ylim(-105, 105)
    ax2.set_ylabel("Net Sentiment (%Pos - %Neg)", fontsize=10, color=COLOR_ACCENT)
    for idx, val in enumerate(net):
        ax2.annotate(
            f"{val:+.1f}",
            (idx, val),
            textcoords="offset points",
            xytext=(0, 8 if val >= 0 else -14),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=COLOR_ACCENT,
        )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, ncol=4, fontsize=8.5)
    ax1.set_title(
        "Tugu Muda Marathon Public Sentiment by Edition (Excl. Official Posts)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_lifecycle_heatmap(analytics: SentimentAnalytics, out_path: Path) -> Path:
    mat = analytics.edition_phase_matrix()
    if mat.empty:
        return _save_empty_chart(out_path, "Net Sentiment by Edition × Lifecycle Phase")

    editions = [e for e in ["2024", "2025", "2026", "2027"] if e in set(mat["edition"])]
    if not editions:
        editions = sorted(mat["edition"].unique())
    phases = [p for p in PHASE_ORDER if p in set(mat["phase"])]

    net_grid = np.full((len(phases), len(editions)), np.nan)
    cnt_grid = np.zeros((len(phases), len(editions)), dtype=int)

    for r_i, ph in enumerate(phases):
        for c_i, ed in enumerate(editions):
            sub = mat[(mat["edition"] == ed) & (mat["phase"] == ph)]
            if not sub.empty:
                net_grid[r_i, c_i] = float(sub.iloc[0]["net_sentiment"])
                cnt_grid[r_i, c_i] = int(sub.iloc[0]["total"])

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=180)
    cmap = matplotlib.colormaps.get_cmap("RdYlGn").with_extremes(bad="#E2E8F0")
    im = ax.imshow(net_grid, cmap=cmap, vmin=-100, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(editions)))
    ax.set_xticklabels(editions, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(phases)))
    ax.set_yticklabels([PHASE_LABELS.get(p, p) for p in phases], fontsize=10)

    for r_i in range(len(phases)):
        for c_i in range(len(editions)):
            val = net_grid[r_i, c_i]
            cnt = cnt_grid[r_i, c_i]
            if np.isnan(val):
                ax.text(c_i, r_i, "—", ha="center", va="center", color="#64748B", fontsize=10)
            else:
                text_color = "#FFFFFF" if abs(val) > 58 else "#0F172A"
                ax.text(
                    c_i,
                    r_i,
                    f"{val:+.1f}\n(n={cnt})",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Net Sentiment (%Pos - %Neg)", fontsize=9.5)
    ax.set_title("Net Sentiment Across Edition × Lifecycle Phase", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_aspect_heatmap(analytics: SentimentAnalytics, out_path: Path) -> Path:
    net_df, cnt_df = analytics.aspect_edition_matrix()
    if net_df.empty:
        return _save_empty_chart(out_path, "9 Marathon Aspects × Edition Net Sentiment")

    data = net_df.to_numpy(dtype=float)
    counts = cnt_df.to_numpy(dtype=int)

    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=180)
    cmap = matplotlib.colormaps.get_cmap("RdYlGn").with_extremes(bad="#E2E8F0")
    im = ax.imshow(data, cmap=cmap, vmin=-100, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(net_df.columns)))
    ax.set_xticklabels(net_df.columns.tolist(), fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(net_df.index)))
    ax.set_yticklabels(net_df.index.tolist(), fontsize=9.5)

    for r_i in range(data.shape[0]):
        for c_i in range(data.shape[1]):
            val = data[r_i, c_i]
            cnt = counts[r_i, c_i]
            if np.isnan(val) or cnt == 0:
                ax.text(c_i, r_i, "—", ha="center", va="center", color="#64748B", fontsize=9.5)
            else:
                text_color = "#FFFFFF" if abs(val) > 58 else "#0F172A"
                ax.text(
                    c_i,
                    r_i,
                    f"{val:+.1f} (n={cnt})",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.5,
                    fontweight="bold",
                )

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Aspect Net Sentiment (%Pos - %Neg)", fontsize=9.5)
    ax.set_title("9 Marathon Aspects: Net Sentiment Evolution by Edition", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_platform_comparison(analytics: SentimentAnalytics, out_path: Path) -> Path:
    plat_df = analytics.platform_breakdown()
    if plat_df.empty:
        return _save_empty_chart(out_path, "Sentiment Comparison Across Platforms")

    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=180)
    y = np.arange(len(plat_df))
    pos = plat_df["positive_pct"].to_numpy()
    neu = plat_df["neutral_pct"].to_numpy()
    neg = plat_df["negative_pct"].to_numpy()

    ax.barh(y, pos, height=0.55, color=COLOR_POS, label="Positive %")
    ax.barh(y, neu, height=0.55, left=pos, color=COLOR_NEU, label="Neutral %")
    ax.barh(y, neg, height=0.55, left=pos + neu, color=COLOR_NEG, label="Negative %")

    for idx, row in plat_df.iterrows():
        ax.text(
            101.5,
            idx,
            f"Net: {row['net_sentiment']:+.1f} | n={int(row['total'])}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plat_df["platform_label"].tolist(), fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 128)
    ax.set_xlabel("Share of Public Posts (%)", fontsize=10)
    ax.legend(loc="lower right", frameon=True, ncol=3, fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_title("Cross-Platform Public Sentiment (IG, Threads, X, Facebook)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_stakeholder_sentiment(analytics: SentimentAnalytics, out_path: Path) -> Path:
    st_df = analytics.stakeholder_breakdown()
    if st_df.empty:
        return _save_empty_chart(out_path, "Sentiment by Stakeholder Role")

    fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=180)
    y = np.arange(len(st_df))
    nets = st_df["net_sentiment"].to_numpy()
    colors = [COLOR_POS if v >= 0 else COLOR_NEG for v in nets]

    ax.barh(y, nets, height=0.55, color=colors, alpha=0.88)
    ax.axvline(0, color="#0F172A", linewidth=1.1)

    for idx, row in st_df.iterrows():
        val = float(row["net_sentiment"])
        offset = 3 if val >= 0 else -3
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            idx,
            f"{val:+.1f} (n={int(row['total'])})",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(st_df["stakeholder_label"].tolist(), fontsize=9.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-120, 120)
    ax.set_xlabel("Net Sentiment (%Pos - %Neg)", fontsize=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_title("Stakeholder Sentiment: Runners vs Semarang Locals vs Spectators", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_sarcasm_chart(analytics: SentimentAnalytics, out_path: Path) -> Path:
    ed_df, plat_df = analytics.sarcasm_breakdown()
    if ed_df.empty and plat_df.empty:
        return _save_empty_chart(out_path, "Sarcasm & Irony Prevalence")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=180)

    if not ed_df.empty:
        x1 = np.arange(len(ed_df))
        vals1 = ed_df["sarcasm_rate_pct"].to_numpy()
        ax1.bar(x1, vals1, width=0.55, color=COLOR_WARN, alpha=0.9)
        ax1.set_xticks(x1)
        ax1.set_xticklabels(ed_df["edition"].tolist(), fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Sarcastic Posts (%)", fontsize=9.5)
        ax1.set_ylim(0, max(25.0, float(vals1.max()) * 1.28 if len(vals1) else 25.0))
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        for idx, row in ed_df.iterrows():
            ax1.text(
                idx,
                float(row["sarcasm_rate_pct"]) + 0.6,
                f"{row['sarcasm_rate_pct']}%\n({int(row['sarcastic_count'])})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
    ax1.set_title("Sarcasm Rate by Edition", fontsize=11, fontweight="bold")

    if not plat_df.empty:
        x2 = np.arange(len(plat_df))
        vals2 = plat_df["sarcasm_rate_pct"].to_numpy()
        ax2.bar(x2, vals2, width=0.55, color=COLOR_ACCENT, alpha=0.88)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(plat_df["platform_label"].tolist(), fontsize=9, fontweight="bold")
        ax2.set_ylabel("Sarcastic Posts (%)", fontsize=9.5)
        ax2.set_ylim(0, max(25.0, float(vals2.max()) * 1.28 if len(vals2) else 25.0))
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        for idx, row in plat_df.iterrows():
            ax2.text(
                idx,
                float(row["sarcasm_rate_pct"]) + 0.6,
                f"{row['sarcasm_rate_pct']}%\n({int(row['sarcastic_count'])})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )
    ax2.set_title("Sarcasm Rate by Platform", fontsize=11, fontweight="bold")

    fig.suptitle("Sarcasm & Irony Detection Across Editions and Platforms", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_charts(analytics: SentimentAnalytics, charts_dir: Path) -> dict[str, Path]:
    """Generate all 6 PNG charts in `charts_dir` and return mapping of key -> Path."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    return {
        "edition_sentiment_trend": _plot_edition_trend(
            analytics, charts_dir / "edition_sentiment_trend.png"
        ),
        "lifecycle_phase_heatmap": _plot_lifecycle_heatmap(
            analytics, charts_dir / "lifecycle_phase_heatmap.png"
        ),
        "aspect_net_sentiment_by_edition": _plot_aspect_heatmap(
            analytics, charts_dir / "aspect_net_sentiment_by_edition.png"
        ),
        "platform_comparison": _plot_platform_comparison(
            analytics, charts_dir / "platform_comparison.png"
        ),
        "stakeholder_sentiment": _plot_stakeholder_sentiment(
            analytics, charts_dir / "stakeholder_sentiment.png"
        ),
        "sarcasm_by_edition_platform": _plot_sarcasm_chart(
            analytics, charts_dir / "sarcasm_by_edition_platform.png"
        ),
    }
