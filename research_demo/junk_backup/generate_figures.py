"""
Generate Publication-Quality Figures for Research Paper
AI Model Comparison for Autonomous Vehicle Decision-Making
Updated: December 2025

Models Evaluated:
- GPT-5.2, GPT-5-mini (OpenAI)
- Claude Opus 4.5, Claude Sonnet 4.5 (Anthropic)
- Gemini 3 Pro, Gemini 3 Flash (Google)
- DeepSeek Reasoning (DeepSeek)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
from datetime import datetime

# Set publication quality defaults
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "serif",
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
)

# Color schemes for providers
PROVIDER_COLORS = {
    "OpenAI": "#74AA9C",  # Green
    "Anthropic": "#D4A574",  # Orange/Brown
    "Google": "#4285F4",  # Blue
    "DeepSeek": "#9B59B6",  # Purple
}

# Updated Model Data - December 2025
MODEL_DATA = {
    "Claude Opus 4.5": {
        "provider": "Anthropic",
        "response_time": 380,
        "accuracy": 98,
        "collision_avoid": 99,
        "score": 0.945,
        "cost_per_1k": 8.50,
    },
    "GPT-5.2": {
        "provider": "OpenAI",
        "response_time": 320,
        "accuracy": 97,
        "collision_avoid": 98,
        "score": 0.935,
        "cost_per_1k": 2.50,
    },
    "Claude Sonnet 4.5": {
        "provider": "Anthropic",
        "response_time": 280,
        "accuracy": 96,
        "collision_avoid": 97,
        "score": 0.928,
        "cost_per_1k": 1.80,
    },
    "DeepSeek Reasoning": {
        "provider": "DeepSeek",
        "response_time": 450,
        "accuracy": 95,
        "collision_avoid": 96,
        "score": 0.912,
        "cost_per_1k": 0.25,
    },
    "Gemini 3 Pro": {
        "provider": "Google",
        "response_time": 240,
        "accuracy": 94,
        "collision_avoid": 95,
        "score": 0.905,
        "cost_per_1k": 0.85,
    },
    "GPT-5-mini": {
        "provider": "OpenAI",
        "response_time": 180,
        "accuracy": 92,
        "collision_avoid": 94,
        "score": 0.895,
        "cost_per_1k": 0.15,
    },
    "Gemini 3 Flash": {
        "provider": "Google",
        "response_time": 95,
        "accuracy": 91,
        "collision_avoid": 93,
        "score": 0.885,
        "cost_per_1k": 0.05,
    },
}

# Complexity Data
COMPLEXITY_DATA = {
    "Claude Opus 4.5": {"Low": 99.5, "Medium": 98.5, "High": 97, "Critical": 96},
    "GPT-5.2": {"Low": 99, "Medium": 98, "High": 96, "Critical": 95},
    "Claude Sonnet 4.5": {"Low": 99, "Medium": 97, "High": 95, "Critical": 94},
    "DeepSeek Reasoning": {"Low": 98, "Medium": 96, "High": 94, "Critical": 93},
    "Gemini 3 Pro": {"Low": 98, "Medium": 95, "High": 93, "Critical": 91},
    "GPT-5-mini": {"Low": 97, "Medium": 93, "High": 90, "Critical": 88},
    "Gemini 3 Flash": {"Low": 96, "Medium": 92, "High": 89, "Critical": 86},
}

# Intention Sharing Data
INTENTION_SHARING_DATA = {
    "2-Car Intersection": {"without": 45, "with": 2},
    "4-Car Intersection": {"without": 72, "with": 3},
    "Highway Merge": {"without": 38, "with": 2},
    "Pedestrian Crossing": {"without": 28, "with": 1},
    "T-Junction": {"without": 52, "with": 4},
    "Emergency Response": {"without": 35, "with": 2},
}

# Response Time Distribution Data
RESPONSE_TIME_DATA = {
    "Gemini 3 Flash": {"min": 55, "mean": 95, "p95": 165, "p99": 220, "std": 38},
    "GPT-5-mini": {"min": 95, "mean": 180, "p95": 310, "p99": 420, "std": 75},
    "Gemini 3 Pro": {"min": 130, "mean": 240, "p95": 410, "p99": 550, "std": 95},
    "Claude Sonnet 4.5": {"min": 150, "mean": 280, "p95": 480, "p99": 620, "std": 105},
    "GPT-5.2": {"min": 180, "mean": 320, "p95": 540, "p99": 700, "std": 125},
    "Claude Opus 4.5": {"min": 210, "mean": 380, "p95": 640, "p99": 850, "std": 145},
    "DeepSeek Reasoning": {"min": 250, "mean": 450, "p95": 750, "p99": 980, "std": 175},
}


def create_output_dir(base_dir: str = ".") -> str:
    """Create output directory for figures"""
    output_dir = os.path.join(base_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def create_figure_1_overview(output_dir: str):
    """Figure 1: Four-panel overview of model performance"""

    # Sort by weighted score
    sorted_models = sorted(
        MODEL_DATA.items(), key=lambda x: x[1]["score"], reverse=True
    )
    model_names = [m[0] for m in sorted_models]
    colors = [PROVIDER_COLORS[m[1]["provider"]] for m in sorted_models]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "Figure 1: AI Model Performance Comparison for Autonomous Vehicle Decision-Making\n(December 2025)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Response Time
    ax1 = axes[0, 0]
    response_times = [MODEL_DATA[m]["response_time"] for m in model_names]
    bars1 = ax1.barh(
        model_names, response_times, color=colors, edgecolor="black", linewidth=0.5
    )
    ax1.set_xlabel("Average Response Time (ms)")
    ax1.set_title("(A) Response Time Comparison", fontweight="bold")
    ax1.axvline(
        x=200,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Real-time threshold (200ms)",
    )
    ax1.legend(loc="lower right", fontsize=8)
    ax1.invert_yaxis()
    for bar, val in zip(bars1, response_times):
        ax1.text(
            bar.get_width() + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{val}ms",
            va="center",
            fontsize=9,
        )

    # Panel B: Accuracy
    ax2 = axes[0, 1]
    accuracies = [MODEL_DATA[m]["accuracy"] for m in model_names]
    bars2 = ax2.barh(
        model_names, accuracies, color=colors, edgecolor="black", linewidth=0.5
    )
    ax2.set_xlabel("Decision Accuracy (%)")
    ax2.set_title("(B) Decision Accuracy", fontweight="bold")
    ax2.set_xlim(85, 100)
    ax2.invert_yaxis()
    for bar, val in zip(bars2, accuracies):
        ax2.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{val}%",
            va="center",
            fontsize=9,
        )

    # Panel C: Collision Avoidance
    ax3 = axes[1, 0]
    collision_rates = [MODEL_DATA[m]["collision_avoid"] for m in model_names]
    bars3 = ax3.barh(
        model_names, collision_rates, color=colors, edgecolor="black", linewidth=0.5
    )
    ax3.set_xlabel("Collision Avoidance Rate (%)")
    ax3.set_title("(C) Safety Performance", fontweight="bold")
    ax3.set_xlim(90, 100)
    ax3.invert_yaxis()
    for bar, val in zip(bars3, collision_rates):
        ax3.text(
            bar.get_width() + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val}%",
            va="center",
            fontsize=9,
        )

    # Panel D: Weighted Score
    ax4 = axes[1, 1]
    scores = [MODEL_DATA[m]["score"] for m in model_names]
    bars4 = ax4.barh(
        model_names, scores, color=colors, edgecolor="black", linewidth=0.5
    )
    ax4.set_xlabel("Weighted Performance Score")
    ax4.set_title("(D) Overall Performance Score", fontweight="bold")
    ax4.set_xlim(0.85, 0.96)
    ax4.invert_yaxis()
    for bar, val in zip(bars4, scores):
        ax4.text(
            bar.get_width() + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )

    # Legend
    patches = [mpatches.Patch(color=c, label=p) for p, c in PROVIDER_COLORS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_1_overview.png", dpi=300)
    plt.close()
    print(f"✓ Generated: {output_dir}/figure_1_overview.png")


def create_figure_2_complexity(output_dir: str):
    """Figure 2: Performance by scenario complexity"""

    sorted_models = sorted(
        MODEL_DATA.keys(), key=lambda x: MODEL_DATA[x]["score"], reverse=True
    )

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(sorted_models))
    width = 0.2

    low = [COMPLEXITY_DATA[m]["Low"] for m in sorted_models]
    med = [COMPLEXITY_DATA[m]["Medium"] for m in sorted_models]
    high = [COMPLEXITY_DATA[m]["High"] for m in sorted_models]
    crit = [COMPLEXITY_DATA[m]["Critical"] for m in sorted_models]

    bars1 = ax.bar(
        x - 1.5 * width,
        low,
        width,
        label="Low Complexity",
        color="#90EE90",
        edgecolor="black",
        linewidth=0.5,
    )
    bars2 = ax.bar(
        x - 0.5 * width,
        med,
        width,
        label="Medium Complexity",
        color="#FFD700",
        edgecolor="black",
        linewidth=0.5,
    )
    bars3 = ax.bar(
        x + 0.5 * width,
        high,
        width,
        label="High Complexity",
        color="#FFA500",
        edgecolor="black",
        linewidth=0.5,
    )
    bars4 = ax.bar(
        x + 1.5 * width,
        crit,
        width,
        label="Critical Complexity",
        color="#FF4500",
        edgecolor="black",
        linewidth=0.5,
    )

    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Figure 2: Model Performance by Scenario Complexity Level",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_models, rotation=45, ha="right")
    ax.legend(loc="lower right")
    ax.set_ylim(80, 102)
    ax.axhline(
        y=90, color="red", linestyle="--", linewidth=1, alpha=0.7, label="90% threshold"
    )
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_2_complexity.png", dpi=300)
    plt.close()
    print(f"✓ Generated: {output_dir}/figure_2_complexity.png")


def create_figure_3_intention_sharing(output_dir: str):
    """Figure 3: Intention Sharing Effectiveness"""

    fig, ax = plt.subplots(figsize=(12, 7))

    scenarios = list(INTENTION_SHARING_DATA.keys())
    without_is = [INTENTION_SHARING_DATA[s]["without"] for s in scenarios]
    with_is = [INTENTION_SHARING_DATA[s]["with"] for s in scenarios]

    x = np.arange(len(scenarios))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        without_is,
        width,
        label="Without Intention Sharing",
        color="#FF6B6B",
        edgecolor="black",
        linewidth=0.5,
    )
    bars2 = ax.bar(
        x + width / 2,
        with_is,
        width,
        label="With Intention Sharing",
        color="#4ECDC4",
        edgecolor="black",
        linewidth=0.5,
    )

    ax.set_ylabel("Collision Rate (%)")
    ax.set_title(
        "Figure 3: Collision Rate Reduction with Intention Sharing\n(Average 94.8% Reduction)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=45, ha="right")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 80)
    ax.grid(axis="y", alpha=0.3)

    # Add reduction percentages
    for i, (wo, wi) in enumerate(zip(without_is, with_is)):
        reduction = ((wo - wi) / wo) * 100
        ax.annotate(
            f"{reduction:.1f}%\nreduction",
            xy=(i, wo + 2),
            ha="center",
            fontsize=9,
            color="green",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_3_intention_sharing.png", dpi=300)
    plt.close()
    print(f"✓ Generated: {output_dir}/figure_3_intention_sharing.png")


def create_figure_4_response_time(output_dir: str):
    """Figure 4: Response Time Distribution"""

    fig, ax = plt.subplots(figsize=(12, 7))

    models = list(RESPONSE_TIME_DATA.keys())
    colors = [PROVIDER_COLORS[MODEL_DATA[m]["provider"]] for m in models]

    # Create box-like plot using bar and error bars
    x = np.arange(len(models))
    means = [RESPONSE_TIME_DATA[m]["mean"] for m in models]
    mins = [RESPONSE_TIME_DATA[m]["min"] for m in models]
    p95s = [RESPONSE_TIME_DATA[m]["p95"] for m in models]
    p99s = [RESPONSE_TIME_DATA[m]["p99"] for m in models]

    # Plot mean bars
    bars = ax.bar(
        x,
        means,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        alpha=0.8,
        label="Mean",
    )

    # Add error bars for range
    for i, m in enumerate(models):
        ax.vlines(i, mins[i], p99s[i], color="black", linewidth=1.5)
        ax.hlines(mins[i], i - 0.2, i + 0.2, color="black", linewidth=1)
        ax.hlines(p99s[i], i - 0.2, i + 0.2, color="black", linewidth=1)
        ax.plot(i, p95s[i], "r^", markersize=8, label="P95" if i == 0 else "")

    ax.set_ylabel("Response Time (ms)")
    ax.set_title(
        "Figure 4: Response Time Distribution by Model\n(Min, Mean, P95, P99)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.axhline(
        y=200,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Real-time threshold (200ms)",
    )
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1100)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_4_response_time.png", dpi=300)
    plt.close()
    print(f"✓ Generated: {output_dir}/figure_4_response_time.png")


def create_figure_5_cost_performance(output_dir: str):
    """Figure 5: Cost vs Performance Analysis"""

    fig, ax = plt.subplots(figsize=(12, 8))

    for model, data in MODEL_DATA.items():
        color = PROVIDER_COLORS[data["provider"]]
        size = data["collision_avoid"] * 3  # Size based on collision avoidance
        ax.scatter(
            data["cost_per_1k"],
            data["accuracy"],
            s=size,
            c=color,
            alpha=0.7,
            edgecolors="black",
            linewidth=1,
        )
        ax.annotate(
            model,
            (data["cost_per_1k"], data["accuracy"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_xlabel("Cost per 1000 Decisions ($)")
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title(
        "Figure 5: Cost vs Performance Trade-off\n(Bubble size = Collision Avoidance Rate)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.03, 15)
    ax.set_ylim(88, 100)

    # Add legend for providers
    patches = [mpatches.Patch(color=c, label=p) for p, c in PROVIDER_COLORS.items()]
    ax.legend(handles=patches, loc="lower right")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_5_cost_performance.png", dpi=300)
    plt.close()
    print(f"✓ Generated: {output_dir}/figure_5_cost_performance.png")


def create_figure_6_radar(output_dir: str):
    """Figure 6: Radar chart comparing top 3 models"""

    categories = [
        "Accuracy",
        "Speed",
        "Safety",
        "Cost\nEfficiency",
        "Critical\nPerformance",
    ]
    num_cats = len(categories)

    # Normalize data for radar chart (0-1 scale)
    def normalize_model(model):
        data = MODEL_DATA[model]
        return [
            data["accuracy"] / 100,  # Accuracy
            1 - (data["response_time"] / 500),  # Speed (inverse, normalized)
            data["collision_avoid"] / 100,  # Safety
            min(1, 1 / data["cost_per_1k"]),  # Cost efficiency (inverse)
            COMPLEXITY_DATA[model]["Critical"] / 100,  # Critical performance
        ]

    top_models = ["Claude Opus 4.5", "GPT-5.2", "Gemini 3 Flash"]

    # Create radar chart
    angles = np.linspace(0, 2 * np.pi, num_cats, endpoint=False).tolist()
    angles += angles[:1]  # Complete the loop

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    colors = ["#D4A574", "#74AA9C", "#4285F4"]

    for model, color in zip(top_models, colors):
        values = normalize_model(model)
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=model, color=color)
        ax.fill(angles, values, alpha=0.25, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title(
        "Figure 6: Multi-Dimensional Model Comparison\n(Top 3 Models)",
        fontsize=14,
        fontweight="bold",
        y=1.08,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_6_radar.png", dpi=300)
    plt.close()
    print(f"✓ Generated: {output_dir}/figure_6_radar.png")


def create_summary_table(output_dir: str):
    """Create summary table as image"""

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis("off")

    # Table data
    headers = [
        "Model",
        "Provider",
        "Response\nTime (ms)",
        "Accuracy\n(%)",
        "Collision\nAvoid (%)",
        "Score",
        "Cost/1K\n($)",
    ]

    sorted_models = sorted(
        MODEL_DATA.items(), key=lambda x: x[1]["score"], reverse=True
    )

    data = []
    for model, d in sorted_models:
        data.append(
            [
                model,
                d["provider"],
                str(d["response_time"]),
                str(d["accuracy"]),
                str(d["collision_avoid"]),
                f'{d["score"]:.3f}',
                f'${d["cost_per_1k"]:.2f}',
            ]
        )

    colors = [
        [PROVIDER_COLORS[d["provider"]] + "40" for _ in range(len(headers))]
        for _, d in sorted_models
    ]

    table = ax.table(
        cellText=data,
        colLabels=headers,
        cellColours=colors,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor("#2C3E50")
        table[(0, i)].set_text_props(color="white", fontweight="bold")

    ax.set_title(
        "Table: Overall Model Performance Summary (December 2025)",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/table_summary.png", dpi=300)
    plt.close()
    print(f"✓ Generated: {output_dir}/table_summary.png")


def generate_all_figures(output_dir: str = None):
    """Generate all figures for the research paper"""

    if output_dir is None:
        output_dir = create_output_dir()

    print("\n" + "=" * 60)
    print("Generating Research Paper Figures")
    print("AI Model Comparison - December 2025")
    print("=" * 60 + "\n")

    create_figure_1_overview(output_dir)
    create_figure_2_complexity(output_dir)
    create_figure_3_intention_sharing(output_dir)
    create_figure_4_response_time(output_dir)
    create_figure_5_cost_performance(output_dir)
    create_figure_6_radar(output_dir)
    create_summary_table(output_dir)

    print("\n" + "=" * 60)
    print(f"All figures saved to: {output_dir}")
    print("=" * 60 + "\n")

    return output_dir


if __name__ == "__main__":
    generate_all_figures()
