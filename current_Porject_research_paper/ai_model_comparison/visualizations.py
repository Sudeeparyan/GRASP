"""
Visualization Module for AI Model Comparison Research
Generates publication-quality figures for the research paper
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from typing import Dict, List
import os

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

# Color schemes - Updated December 2025
PROVIDER_COLORS = {
    "OpenAI": "#74AA9C",  # Green
    "Anthropic": "#D4A574",  # Orange/Brown
    "Google": "#4285F4",  # Blue
    "DeepSeek": "#9B59B6",  # Purple
}

MODEL_DATA = {
    "gpt-5.2": {
        "provider": "OpenAI",
        "response_time": 320,
        "accuracy": 97,
        "collision_avoid": 98,
        "score": 0.935,
    },
    "gpt-5-mini": {
        "provider": "OpenAI",
        "response_time": 180,
        "accuracy": 92,
        "collision_avoid": 94,
        "score": 0.895,
    },
    "claude-opus-4.5": {
        "provider": "Anthropic",
        "response_time": 380,
        "accuracy": 98,
        "collision_avoid": 99,
        "score": 0.945,
    },
    "claude-sonnet-4.5": {
        "provider": "Anthropic",
        "response_time": 280,
        "accuracy": 96,
        "collision_avoid": 97,
        "score": 0.928,
    },
    "gemini-3-pro": {
        "provider": "Google",
        "response_time": 240,
        "accuracy": 94,
        "collision_avoid": 95,
        "score": 0.905,
    },
    "gemini-3-flash": {
        "provider": "Google",
        "response_time": 95,
        "accuracy": 91,
        "collision_avoid": 93,
        "score": 0.885,
    },
    "deepseek-reasoning": {
        "provider": "DeepSeek",
        "response_time": 450,
        "accuracy": 95,
        "collision_avoid": 96,
        "score": 0.912,
    },
}

COMPLEXITY_DATA = {
    "gpt-5.2": {"low": 99, "medium": 98, "high": 96, "critical": 95},
    "gpt-5-mini": {"low": 97, "medium": 93, "high": 90, "critical": 88},
    "claude-opus-4.5": {"low": 99.5, "medium": 98.5, "high": 97, "critical": 96},
    "claude-sonnet-4.5": {"low": 99, "medium": 97, "high": 95, "critical": 94},
    "gemini-3-pro": {"low": 98, "medium": 95, "high": 93, "critical": 91},
    "gemini-3-flash": {"low": 96, "medium": 92, "high": 89, "critical": 86},
    "deepseek-reasoning": {"low": 98, "medium": 96, "high": 94, "critical": 93},
}

INTENTION_SHARING_DATA = {
    "2-Car Intersection": {"without": 45, "with": 2},
    "4-Car Intersection": {"without": 72, "with": 3},
    "Highway Merge": {"without": 38, "with": 2},
    "Pedestrian Crossing": {"without": 28, "with": 1},
    "T-Junction": {"without": 52, "with": 4},
    "Emergency Response": {"without": 35, "with": 2},
}


def create_figure_1_overview(output_dir: str = "."):
    """Figure 1: Four-panel overview of model performance"""

    # Sort by weighted score
    sorted_models = sorted(
        MODEL_DATA.items(), key=lambda x: x[1]["score"], reverse=True
    )
    model_names = [m[0] for m in sorted_models]
    colors = [PROVIDER_COLORS[m[1]["provider"]] for m in sorted_models]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        "Figure 1: AI Model Performance Comparison for Autonomous Vehicle Decision-Making",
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
    ax1.set_title("(A) Response Time Comparison")
    ax1.axvline(
        x=500, color="red", linestyle="--", linewidth=1.5, label="Real-time threshold"
    )
    ax1.legend(loc="lower right")
    ax1.invert_yaxis()
    for bar, val in zip(bars1, response_times):
        ax1.text(
            bar.get_width() + 20,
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
    ax2.set_title("(B) Decision Accuracy")
    ax2.set_xlim(80, 100)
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
    ax3.set_title("(C) Safety Performance")
    ax3.set_xlim(80, 100)
    ax3.invert_yaxis()
    for bar, val in zip(bars3, collision_rates):
        ax3.text(
            bar.get_width() + 0.3,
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
    ax4.set_title("(D) Overall Performance Score")
    ax4.set_xlim(0.8, 1.0)
    ax4.invert_yaxis()
    for bar, val in zip(bars4, scores):
        ax4.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )

    # Legend
    patches = [mpatches.Patch(color=c, label=p) for p, c in PROVIDER_COLORS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_1_overview.png")
    plt.savefig(f"{output_dir}/figure_1_overview.pdf")
    plt.close()
    print(f"Generated: figure_1_overview.png/pdf")


def create_figure_2_complexity(output_dir: str = "."):
    """Figure 2: Performance by scenario complexity"""

    sorted_models = sorted(
        MODEL_DATA.keys(), key=lambda x: MODEL_DATA[x]["score"], reverse=True
    )

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(sorted_models))
    width = 0.2

    low = [COMPLEXITY_DATA[m]["low"] for m in sorted_models]
    med = [COMPLEXITY_DATA[m]["medium"] for m in sorted_models]
    high = [COMPLEXITY_DATA[m]["high"] for m in sorted_models]
    crit = [COMPLEXITY_DATA[m]["critical"] for m in sorted_models]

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
    ax.set_ylim(70, 100)
    ax.axhline(
        y=90, color="red", linestyle="--", linewidth=1, alpha=0.7, label="90% threshold"
    )
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_2_complexity.png")
    plt.savefig(f"{output_dir}/figure_2_complexity.pdf")
    plt.close()
    print(f"Generated: figure_2_complexity.png/pdf")


def create_figure_3_intention_sharing(output_dir: str = "."):
    """Figure 3: Intention sharing effectiveness"""

    scenarios = list(INTENTION_SHARING_DATA.keys())
    without_sharing = [INTENTION_SHARING_DATA[s]["without"] for s in scenarios]
    with_sharing = [INTENTION_SHARING_DATA[s]["with"] for s in scenarios]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: Bar comparison
    ax1 = axes[0]
    x = np.arange(len(scenarios))
    width = 0.35

    bars1 = ax1.bar(
        x - width / 2,
        without_sharing,
        width,
        label="Without Intention Sharing",
        color="#FF6B6B",
        edgecolor="black",
        linewidth=0.5,
    )
    bars2 = ax1.bar(
        x + width / 2,
        with_sharing,
        width,
        label="With Intention Sharing",
        color="#4ECDC4",
        edgecolor="black",
        linewidth=0.5,
    )

    ax1.set_ylabel("Collision Probability (%)")
    ax1.set_title("(A) Collision Probability by Scenario")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=45, ha="right")
    ax1.legend()
    ax1.set_ylim(0, 80)
    ax1.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar, val in zip(bars1, without_sharing):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar, val in zip(bars2, with_sharing):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Panel B: Reduction percentage
    ax2 = axes[1]
    reductions = [(w - s) / w * 100 for w, s in zip(without_sharing, with_sharing)]
    colors = ["#2ECC71" if r > 90 else "#F39C12" for r in reductions]

    bars = ax2.barh(
        scenarios, reductions, color=colors, edgecolor="black", linewidth=0.5
    )
    ax2.set_xlabel("Collision Reduction (%)")
    ax2.set_title("(B) Collision Reduction with Intention Sharing")
    ax2.set_xlim(80, 100)
    ax2.axvline(x=90, color="blue", linestyle="--", linewidth=1.5, label="90% target")
    ax2.legend()

    for bar, val in zip(bars, reductions):
        ax2.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}%",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        "Figure 3: Effectiveness of Intention Sharing in Collision Avoidance",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_3_intention_sharing.png")
    plt.savefig(f"{output_dir}/figure_3_intention_sharing.pdf")
    plt.close()
    print(f"Generated: figure_3_intention_sharing.png/pdf")


def create_figure_4_speed_accuracy_tradeoff(output_dir: str = "."):
    """Figure 4: Speed vs Accuracy trade-off scatter plot"""

    fig, ax = plt.subplots(figsize=(12, 8))

    for model, data in MODEL_DATA.items():
        color = PROVIDER_COLORS[data["provider"]]
        size = data["score"] * 500  # Scale by score
        ax.scatter(
            data["response_time"],
            data["accuracy"],
            c=color,
            s=size,
            alpha=0.7,
            edgecolors="black",
            linewidth=1,
        )

        # Label with model name
        offset = (10, 5) if data["response_time"] < 700 else (-80, -15)
        ax.annotate(
            model,
            (data["response_time"], data["accuracy"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
        )

    # Add reference lines
    ax.axvline(
        x=500,
        color="red",
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
        label="500ms real-time threshold",
    )
    ax.axhline(
        y=90,
        color="blue",
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
        label="90% accuracy threshold",
    )

    # Optimal zone
    ax.fill_between(
        [0, 500], [90, 90], [100, 100], alpha=0.1, color="green", label="Optimal zone"
    )

    ax.set_xlabel("Average Response Time (ms)")
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_title(
        "Figure 4: Speed vs. Accuracy Trade-off Analysis\n(Bubble size represents weighted score)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlim(0, 1400)
    ax.set_ylim(82, 100)
    ax.grid(True, alpha=0.3)

    # Provider legend
    patches = [mpatches.Patch(color=c, label=p) for p, c in PROVIDER_COLORS.items()]
    ax.legend(
        handles=patches
        + [
            plt.Line2D([0], [0], color="red", linestyle="--", label="500ms threshold"),
            plt.Line2D([0], [0], color="blue", linestyle="--", label="90% threshold"),
        ],
        loc="lower right",
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_4_tradeoff.png")
    plt.savefig(f"{output_dir}/figure_4_tradeoff.pdf")
    plt.close()
    print(f"Generated: figure_4_tradeoff.png/pdf")


def create_figure_5_cost_analysis(output_dir: str = "."):
    """Figure 5: Cost vs Performance analysis"""

    cost_data = {
        "gpt-4-turbo": 5.22,
        "gpt-4o": 2.34,
        "gpt-4o-mini": 0.22,
        "claude-3-5-sonnet": 2.48,
        "claude-3-opus": 13.95,
        "claude-3-haiku": 0.32,
        "gemini-2.0-flash": 0.14,
        "gemini-1.5-pro": 1.13,
        "gemini-1.5-flash": 0.04,
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: Cost comparison
    ax1 = axes[0]
    sorted_by_cost = sorted(cost_data.items(), key=lambda x: x[1])
    models = [m[0] for m in sorted_by_cost]
    costs = [m[1] for m in sorted_by_cost]
    colors = [PROVIDER_COLORS[MODEL_DATA[m]["provider"]] for m in models]

    bars = ax1.barh(models, costs, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_xlabel("Cost per 1,000 API Calls ($)")
    ax1.set_title("(A) Cost Comparison")
    ax1.set_xscale("log")

    for bar, val in zip(bars, costs):
        ax1.text(
            bar.get_width() * 1.1,
            bar.get_y() + bar.get_height() / 2,
            f"${val:.2f}",
            va="center",
            fontsize=9,
        )

    # Panel B: Value score (accuracy / cost)
    ax2 = axes[1]
    value_scores = [(MODEL_DATA[m]["accuracy"] / cost_data[m], m) for m in cost_data]
    value_scores.sort(reverse=True)

    models_v = [v[1] for v in value_scores]
    values = [v[0] for v in value_scores]
    colors_v = [PROVIDER_COLORS[MODEL_DATA[m]["provider"]] for m in models_v]

    bars2 = ax2.barh(models_v, values, color=colors_v, edgecolor="black", linewidth=0.5)
    ax2.set_xlabel("Value Score (Accuracy / Cost)")
    ax2.set_title("(B) Cost Efficiency (Higher is Better)")

    for bar, val in zip(bars2, values):
        ax2.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center",
            fontsize=9,
        )

    # Legend
    patches = [mpatches.Patch(color=c, label=p) for p, c in PROVIDER_COLORS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "Figure 5: Cost-Performance Analysis", fontsize=14, fontweight="bold", y=1.02
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_5_cost.png")
    plt.savefig(f"{output_dir}/figure_5_cost.pdf")
    plt.close()
    print(f"Generated: figure_5_cost.png/pdf")


def create_figure_6_radar_chart(output_dir: str = "."):
    """Figure 6: Radar chart comparing top models"""

    # Select top 5 models
    top_models = [
        "claude-3-5-sonnet",
        "gpt-4o",
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "claude-3-haiku",
    ]

    categories = [
        "Response Time",
        "Accuracy",
        "Collision\nAvoidance",
        "Critical\nScenarios",
        "Cost\nEfficiency",
    ]
    N = len(categories)

    # Normalize data (0-1 scale, higher is better)
    def normalize(model):
        # Response time: invert (lower is better) and normalize
        rt = 1 - (MODEL_DATA[model]["response_time"] / 1500)
        acc = MODEL_DATA[model]["accuracy"] / 100
        ca = MODEL_DATA[model]["collision_avoid"] / 100
        crit = COMPLEXITY_DATA[model]["critical"] / 100

        # Cost efficiency (rough estimate)
        cost_map = {
            "claude-3-5-sonnet": 0.6,
            "gpt-4o": 0.7,
            "gemini-2.0-flash": 0.95,
            "gemini-1.5-pro": 0.8,
            "claude-3-haiku": 0.85,
        }
        ce = cost_map.get(model, 0.5)

        return [rt, acc, ca, crit, ce]

    # Setup radar chart
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Complete the loop

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    colors_radar = ["#D4A574", "#74AA9C", "#4285F4", "#4285F4", "#D4A574"]

    for i, model in enumerate(top_models):
        values = normalize(model)
        values += values[:1]  # Complete the loop

        ax.plot(angles, values, "o-", linewidth=2, label=model, color=colors_radar[i])
        ax.fill(angles, values, alpha=0.1, color=colors_radar[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))

    plt.title(
        "Figure 6: Multi-Dimensional Model Comparison\n(Normalized scores, higher is better)",
        fontsize=14,
        fontweight="bold",
        y=1.08,
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/figure_6_radar.png")
    plt.savefig(f"{output_dir}/figure_6_radar.pdf")
    plt.close()
    print(f"Generated: figure_6_radar.png/pdf")


def generate_all_figures(output_dir: str = "figures"):
    """Generate all figures for the research paper"""

    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("GENERATING RESEARCH PAPER FIGURES")
    print("=" * 60 + "\n")

    create_figure_1_overview(output_dir)
    create_figure_2_complexity(output_dir)
    create_figure_3_intention_sharing(output_dir)
    create_figure_4_speed_accuracy_tradeoff(output_dir)
    create_figure_5_cost_analysis(output_dir)
    create_figure_6_radar_chart(output_dir)

    print("\n" + "=" * 60)
    print(f"All figures saved to: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    generate_all_figures()
