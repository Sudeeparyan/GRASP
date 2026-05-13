"""
GRASP Demo — Publication-Quality Visualizations
Generates all 5 figures from the paper using matplotlib with a dark theme.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from config import (
    MODELS, RT_DISTRIBUTION, COMPLEXITY_LEVELS, ACCURACY_BY_COMPLEXITY,
    INTENTION_SHARING, RAG_ABLATION, STATISTICS, PLOT_STYLE, OUTPUT_DIR,
)


def _setup_style():
    """Configure matplotlib dark theme matching the paper."""
    plt.rcParams.update({
        "figure.facecolor": PLOT_STYLE["bg_color"],
        "axes.facecolor": PLOT_STYLE["bg_color"],
        "axes.edgecolor": PLOT_STYLE["grid_color"],
        "axes.labelcolor": PLOT_STYLE["text_color"],
        "text.color": PLOT_STYLE["text_color"],
        "xtick.color": PLOT_STYLE["text_color"],
        "ytick.color": PLOT_STYLE["text_color"],
        "grid.color": PLOT_STYLE["grid_color"],
        "grid.alpha": 0.3,
        "font.family": PLOT_STYLE["font_family"],
        "font.size": 10,
        "axes.grid": True,
        "grid.linestyle": "--",
    })


def generate_all_figures():
    """Generate all paper figures and save to outputs/."""
    _setup_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("  📊 Generating Figure 1: Model Performance Overview...")
    fig1_overview()
    print("  📊 Generating Figure 2: Accuracy by Complexity...")
    fig2_complexity()
    print("  📊 Generating Figure 3: Intention Sharing...")
    fig3_intention_sharing()
    print("  📊 Generating Figure 4: Response Time Distribution...")
    fig4_response_time()
    print("  📊 Generating Figure 5: Cost vs Performance...")
    fig5_cost_performance()
    print("  📊 Generating RAG Ablation chart...")
    fig_rag_ablation()
    print("  📊 Generating Statistical Significance chart...")
    fig_statistics()
    print(f"  ✅ All figures saved to {OUTPUT_DIR}")


# ── Figure 1: 4-Panel Overview ────────────────────────────────

def fig1_overview():
    """AI Model Performance: (A) RT, (B) Accuracy, (C) CAR, (D) WS."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Figure 1: AI Model Performance Overview", fontsize=14,
                 fontweight="bold", color=PLOT_STYLE["accent_blue"], y=0.98)

    names = [m["name"].replace(" + RAG", "\n+RAG") for m in MODELS]
    colors = [m["color"] for m in MODELS]
    x = np.arange(len(MODELS))

    panels = [
        ("(A) Response Time (ms)", [m["rt"] for m in MODELS], [m["rt_ci"] for m in MODELS], "ms"),
        ("(B) Decision Accuracy (%)", [m["acc"] for m in MODELS], [m["acc_ci"] for m in MODELS], "%"),
        ("(C) Collision Avoidance Rate (%)", [m["car"] for m in MODELS], [m["car_ci"] for m in MODELS], "%"),
        ("(D) Weighted Score", [m["ws"] for m in MODELS], [m["ws_ci"] for m in MODELS], ""),
    ]

    for ax, (title, vals, ci, suffix) in zip(axes.flat, panels):
        bars = ax.bar(x, vals, color=colors, width=0.7, alpha=0.85, edgecolor="none")
        ax.errorbar(x, vals, yerr=ci, fmt="none", ecolor="white", elinewidth=0.8, capsize=3, alpha=0.6)

        ax.set_title(title, fontsize=11, fontweight="bold", color=PLOT_STYLE["accent_blue"], pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=6, rotation=45, ha="right")

        # Value labels on bars
        for bar, val in zip(bars, vals):
            label = f"{val}{suffix}" if suffix != "" else f"{val:.3f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals) * 0.01,
                    label, ha="center", va="bottom", fontsize=6, color="white")

        # 200ms threshold line for RT
        if "Response" in title:
            ax.axhline(y=200, color=PLOT_STYLE["accent_red"], linestyle="--", linewidth=1, alpha=0.7)
            ax.text(len(MODELS) - 1, 210, "200ms threshold", fontsize=7,
                    color=PLOT_STYLE["accent_red"], ha="right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, "figure_1_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ── Figure 2: Accuracy by Complexity ──────────────────────────

def fig2_complexity():
    """Model accuracy degradation across scenario complexity levels."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Figure 2: Model Accuracy Degradation Across Complexity",
                 fontsize=13, fontweight="bold", color=PLOT_STYLE["accent_blue"])

    x = np.arange(len(COMPLEXITY_LEVELS))

    for m in MODELS:
        vals = ACCURACY_BY_COMPLEXITY[m["id"]]
        ax.plot(x, vals, marker="o", markersize=6, linewidth=2, color=m["color"],
                label=m["name"], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(COMPLEXITY_LEVELS, fontsize=11)
    ax.set_ylabel("Decision Accuracy (%)", fontsize=11)
    ax.set_ylim(84, 100)
    ax.legend(loc="lower left", fontsize=7, framealpha=0.3, edgecolor=PLOT_STYLE["grid_color"])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figure_2_complexity.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ── Figure 3: Intention Sharing ───────────────────────────────

def fig3_intention_sharing():
    """Collision rate with vs without A2A intention sharing."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Figure 3: Collision Rate — With vs Without Intention Sharing (A2A)",
                 fontsize=13, fontweight="bold", color=PLOT_STYLE["accent_blue"])

    data = INTENTION_SHARING
    scenarios = data["scenarios"]
    n = len(scenarios)
    x = np.arange(n)
    w = 0.35

    bars1 = ax.bar(x - w / 2, data["without_a2a"], w, color=PLOT_STYLE["accent_red"],
                   alpha=0.85, label="Without A2A")
    bars2 = ax.bar(x + w / 2, data["with_a2a"], w, color=PLOT_STYLE["accent_green"],
                   alpha=0.85, label="With A2A")

    # Value labels
    for bar, val in zip(bars1, data["without_a2a"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{val}%", ha="center", va="bottom", fontsize=7, color="white")
    for bar, val in zip(bars2, data["with_a2a"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                f"{val}%", ha="center", va="bottom", fontsize=7, color="white")

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("\n", " ") for s in scenarios], fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Collision Rate (%)", fontsize=11)
    ax.set_ylim(0, 10)
    ax.legend(fontsize=10, framealpha=0.3)

    ax.text(n - 1, 9, f"Average Reduction: {data['avg_reduction']}%",
            fontsize=11, fontweight="bold", color=PLOT_STYLE["accent_blue"], ha="right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figure_3_intention_sharing.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ── Figure 4: Response Time Distribution ──────────────────────

def fig4_response_time():
    """Response time distribution (min, mean, P95, P99) box plot."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Figure 4: Response Time Distribution (Min, Mean, P95, P99)",
                 fontsize=13, fontweight="bold", color=PLOT_STYLE["accent_blue"])

    n = len(RT_DISTRIBUTION)
    x = np.arange(n)

    for i, d in enumerate(RT_DISTRIBUTION):
        m = next(mod for mod in MODELS if mod["id"] == d["id"])
        color = m["color"]

        # Whisker: min to p99
        ax.plot([i, i], [d["min"], d["p99"]], color=color, linewidth=2, alpha=0.8)

        # Box: mean to p95
        box_h = d["p95"] - d["mean"]
        ax.bar(i, box_h, bottom=d["mean"], width=0.5, color=color, alpha=0.3, edgecolor=color)

        # Mean line
        ax.plot([i - 0.25, i + 0.25], [d["mean"], d["mean"]], color=color, linewidth=2.5)

        # Caps
        ax.plot([i - 0.15, i + 0.15], [d["min"], d["min"]], color=color, linewidth=1.5)
        ax.plot([i - 0.15, i + 0.15], [d["p99"], d["p99"]], color=color, linewidth=1.5)

        # Label
        short = m["name"].replace(" + RAG", "").replace("Gemini 3 ", "G3 ").replace("Claude ", "C.").replace("GPT-5 ", "G5 ")
        ax.text(i, -40, short, ha="center", va="top", fontsize=7, color=PLOT_STYLE["text_color"], rotation=30)
        ax.text(i, d["mean"] - 15, f"{d['mean']}ms", ha="center", fontsize=7, color="white")

    # 200ms threshold
    ax.axhline(y=200, color=PLOT_STYLE["accent_red"], linestyle="--", linewidth=1.5, alpha=0.7)
    ax.text(0.5, 210, "200ms Real-Time Threshold", fontsize=9, color=PLOT_STYLE["accent_red"])

    ax.set_xticks(x)
    ax.set_xticklabels([""] * n)
    ax.set_ylabel("Response Time (ms)", fontsize=11)
    ax.set_ylim(-50, 850)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figure_4_response_time.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ── Figure 5: Cost vs Performance Bubble Chart ───────────────

def fig5_cost_performance():
    """Cost vs accuracy bubble chart (bubble size = CAR)."""
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle("Figure 5: Cost vs Performance Trade-off",
                 fontsize=13, fontweight="bold", color=PLOT_STYLE["accent_blue"])

    for m in MODELS:
        size = ((m["car"] - 88) / 12) * 600 + 100
        ax.scatter(m["cost"], m["acc"], s=size, c=m["color"], alpha=0.6, edgecolors=m["color"], linewidths=1.5)

        short = m["name"].replace(" + RAG", "").split(" ")[-1]
        ax.annotate(short, (m["cost"], m["acc"]), textcoords="offset points",
                    xytext=(0, 15), ha="center", fontsize=8, color="white")

    ax.set_xlabel("Cost per 1000 Decisions ($)", fontsize=11)
    ax.set_ylabel("Decision Accuracy (%)", fontsize=11)
    ax.set_xlim(-0.2, 4.2)
    ax.set_ylim(88, 98)

    ax.text(0.3, 97, "Bubble size = Collision Avoidance Rate", fontsize=9,
            color=PLOT_STYLE["text_color"], alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figure_5_cost_performance.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ── RAG Ablation ─────────────────────────────────────────────

def fig_rag_ablation():
    """RAG component ablation study grouped bar chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("RAG Component Ablation — Incremental Impact",
                 fontsize=13, fontweight="bold", color=PLOT_STYLE["accent_blue"])

    data = RAG_ABLATION
    n = len(data)
    x = np.arange(n)
    w = 0.35
    colors = ["#4a5270", "#3b82f6", "#8b5cf6", "#f59e0b", "#00ff88"]

    for i, d in enumerate(data):
        ax.bar(i - w / 2, d["accuracy"], w, color=colors[i], alpha=0.85, label="Accuracy" if i == 0 else "")
        ax.bar(i + w / 2, d["compliance"], w, color=colors[i], alpha=0.5, label="Compliance" if i == 0 else "")

        # Value labels
        ax.text(i - w / 2, d["accuracy"] + 0.5, f'{d["accuracy"]}%', ha="center", fontsize=7, color="white")
        ax.text(i + w / 2, d["compliance"] + 0.5, f'{d["compliance"]}%', ha="center", fontsize=7, color="white")

        # Collision annotation
        ax.text(i, d["accuracy"] - 3, f'⚠ {d["collision"]}%', ha="center", fontsize=8,
                color=PLOT_STYLE["accent_red"])

    ax.set_xticks(x)
    ax.set_xticklabels([d["config"] for d in data], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(85, 102)

    # Custom legend
    handles = [
        mpatches.Patch(color=PLOT_STYLE["accent_blue"], alpha=0.85, label="Accuracy"),
        mpatches.Patch(color=PLOT_STYLE["accent_blue"], alpha=0.5, label="Compliance"),
    ]
    ax.legend(handles=handles, fontsize=9, framealpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "rag_ablation.png"), dpi=150, bbox_inches="tight")
    plt.close()


# ── Statistical Significance ─────────────────────────────────

def fig_statistics():
    """ANOVA and Tukey HSD statistical significance display."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Statistical Significance Analysis (ANOVA + Tukey HSD)",
                 fontsize=13, fontweight="bold", color=PLOT_STYLE["accent_blue"])
    ax.axis("off")

    stats = STATISTICS
    y = 0.92

    # ANOVA box
    ax.text(0.05, y, "ANOVA Analysis", fontsize=12, fontweight="bold",
            color=PLOT_STYLE["accent_blue"], transform=ax.transAxes)
    y -= 0.08
    ax.text(0.05, y,
            f"F = {stats['anova']['f_statistic']}    p < {stats['anova']['p_value']}    "
            f"η² = {stats['anova']['effect_size']} ({stats['anova']['effect_label']} Effect)",
            fontsize=11, fontfamily="monospace", transform=ax.transAxes)

    y -= 0.12
    ax.text(0.05, y, "Tukey HSD Pairwise Comparisons", fontsize=12, fontweight="bold",
            color=PLOT_STYLE["accent_blue"], transform=ax.transAxes)
    y -= 0.06

    for t in stats["tukey_hsd"]:
        sig = t["significant"]
        color = PLOT_STYLE["accent_green"] if sig else PLOT_STYLE["accent_amber"]
        label = "✓ Significant" if sig else "○ Not Significant"

        bg_color = "#00ff8810" if sig else "#ffaa0010"
        ax.axhspan(y - 0.01, y + 0.05, xmin=0.03, xmax=0.97, color=color, alpha=0.05,
                    transform=ax.transAxes)

        ax.text(0.05, y, t["pair"], fontsize=10, transform=ax.transAxes)
        ax.text(0.75, y, f"p = {t['p_value']}", fontsize=10, fontfamily="monospace",
                transform=ax.transAxes)
        ax.text(0.88, y, label, fontsize=9, color=color, fontweight="bold",
                transform=ax.transAxes)
        y -= 0.08

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "statistical_significance.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    generate_all_figures()
