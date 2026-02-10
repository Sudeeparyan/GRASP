"""
Visualization Utilities
Visualize training progress, trajectories, and cooperative behavior.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Optional
import seaborn as sns


def plot_training_curves(
    returns: np.ndarray,
    losses: Optional[np.ndarray] = None,
    fairness_scores: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
):
    """
    Plot training curves.

    Args:
        returns: Episode returns over time
        losses: Training losses over time
        fairness_scores: Fairness scores over time
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Episode returns
    ax = axes[0, 0]
    ax.plot(returns, alpha=0.3, label="Raw")
    window = min(100, len(returns) // 10)
    if window > 0:
        smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
        ax.plot(smoothed, label=f"Smoothed ({window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title("Episode Returns")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Losses
    if losses is not None:
        ax = axes[0, 1]
        ax.plot(losses, alpha=0.5)
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.grid(True, alpha=0.3)

    # Fairness scores
    if fairness_scores is not None:
        ax = axes[1, 0]
        ax.plot(fairness_scores, alpha=0.5)
        ax.set_xlabel("Training Step")
        ax.set_ylabel("JS Divergence")
        ax.set_title("Fairness Score (Lower is Better)")
        ax.grid(True, alpha=0.3)

    # Return distribution
    ax = axes[1, 1]
    ax.hist(returns, bins=50, alpha=0.7)
    ax.axvline(
        np.mean(returns),
        color="r",
        linestyle="--",
        label=f"Mean: {np.mean(returns):.2f}",
    )
    ax.set_xlabel("Return")
    ax.set_ylabel("Frequency")
    ax.set_title("Return Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_cooperative_metrics(
    cooperative_rates: np.ndarray,
    lane_change_counts: np.ndarray,
    collision_rates: np.ndarray,
    save_path: Optional[str] = None,
):
    """
    Plot cooperative behavior metrics.

    Args:
        cooperative_rates: Cooperation rates over episodes
        lane_change_counts: Lane changes per episode
        collision_rates: Collision rates over episodes
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Cooperative rate
    ax = axes[0]
    ax.plot(cooperative_rates, alpha=0.5)
    window = min(50, len(cooperative_rates) // 10)
    if window > 0:
        smoothed = np.convolve(
            cooperative_rates, np.ones(window) / window, mode="valid"
        )
        ax.plot(smoothed, label=f"Smoothed ({window})", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cooperative Rate")
    ax.set_title("Cooperation Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Lane changes
    ax = axes[1]
    ax.plot(lane_change_counts, alpha=0.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Lane Changes")
    ax.set_title("Lane Change Frequency")
    ax.grid(True, alpha=0.3)

    # Collision rate
    ax = axes[2]
    ax.plot(collision_rates, alpha=0.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Collision Rate")
    ax.set_title("Collision Rate Over Time")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_trajectory(
    trajectory: np.ndarray,
    obstacles: Optional[List[np.ndarray]] = None,
    control_points: Optional[np.ndarray] = None,
    lane_y_positions: Optional[List[float]] = None,
    save_path: Optional[str] = None,
):
    """
    Plot vehicle trajectory.

    Args:
        trajectory: Array of positions [N, 2]
        obstacles: List of obstacle positions
        control_points: Bézier control points
        lane_y_positions: Y-coordinates of lane centers
        save_path: Path to save figure
    """
    plt.figure(figsize=(12, 6))

    # Plot trajectory
    plt.plot(trajectory[:, 0], trajectory[:, 1], "b-", linewidth=2, label="Trajectory")
    plt.plot(trajectory[0, 0], trajectory[0, 1], "go", markersize=10, label="Start")
    plt.plot(trajectory[-1, 0], trajectory[-1, 1], "ro", markersize=10, label="End")

    # Plot control points if provided
    if control_points is not None:
        plt.plot(
            control_points[:, 0],
            control_points[:, 1],
            "r--",
            alpha=0.5,
            label="Control Points",
        )
        plt.plot(control_points[:, 0], control_points[:, 1], "r*", markersize=12)

    # Plot obstacles
    if obstacles is not None:
        for obs in obstacles:
            circle = plt.Circle(obs, radius=2.0, color="red", alpha=0.3)
            plt.gca().add_patch(circle)

    # Plot lane markings
    if lane_y_positions is not None:
        for y in lane_y_positions:
            plt.axhline(y, color="gray", linestyle="--", alpha=0.5)

    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title("Vehicle Trajectory")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis("equal")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_occupancy_grid(
    grid: np.ndarray, title: str = "Occupancy Grid", save_path: Optional[str] = None
):
    """
    Visualize occupancy grid.

    Args:
        grid: Occupancy grid [H, W]
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 8))

    plt.imshow(grid, cmap="hot", interpolation="nearest", origin="lower")
    plt.colorbar(label="Collision Time / Occupancy")
    plt.title(title)
    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_comparison(
    methods: Dict[str, np.ndarray],
    metric_name: str = "Return",
    save_path: Optional[str] = None,
):
    """
    Compare multiple methods.

    Args:
        methods: Dict mapping method name to metric array
        metric_name: Name of metric being compared
        save_path: Path to save figure
    """
    plt.figure(figsize=(12, 6))

    for method_name, values in methods.items():
        # Smooth values
        window = min(100, len(values) // 10)
        if window > 0:
            smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
            plt.plot(smoothed, label=method_name, linewidth=2)
        else:
            plt.plot(values, label=method_name, linewidth=2)

    plt.xlabel("Episode")
    plt.ylabel(metric_name)
    plt.title(f"{metric_name} Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
