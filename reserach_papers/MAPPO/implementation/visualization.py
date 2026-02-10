"""
Visualization Module for MAPPO CAV Longitudinal Control
Based on Figures 2-5 from the research paper

Figures:
1. Figure 2: Velocity results of the mixed vehicle platoon
2. Figure 3: Acceleration results of the mixed vehicle platoon
3. Figure 4: Spacing results of the mixed vehicle platoon
4. Figure 5: Reward results (convergence curves)
5. Table 2: RCI comparison table

All visualizations support comparison between:
- Distribution-based MAPPO
- Distribution-based PPO
- Value-based PPO
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
from dataclasses import dataclass

# Set style for publication-quality plots
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "figure.figsize": (10, 6),
        "lines.linewidth": 1.5,
    }
)

# Color scheme for algorithms
ALGORITHM_COLORS = {
    "mappo": "#2ecc71",  # Green
    "dist_ppo": "#3498db",  # Blue
    "value_ppo": "#e74c3c",  # Red
}

ALGORITHM_NAMES = {
    "mappo": "Distribution-based MAPPO",
    "dist_ppo": "Distribution-based PPO",
    "value_ppo": "Value-based PPO",
}

# Color scheme for vehicles
VEHICLE_COLORS = {
    "vehx": "#e74c3c",  # Red for HDV leader
    "veh0": "#f1c40f",  # Yellow shades for CAVs
    "veh1": "#f39c12",
    "veh2": "#e67e22",
    "veh3": "#d35400",
    "veh4": "#c0392b",
}


def plot_velocity_results(
    velocity_histories: Dict[str, List[Dict[str, float]]],
    step_size: float = 0.1,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot velocity results (Figure 2)

    Shows velocity vs time for each vehicle under each algorithm

    Args:
        velocity_histories: Dict mapping algorithm name to velocity history
        step_size: Simulation step size in seconds
        save_path: Path to save figure
        show: Whether to display figure
    """
    n_algorithms = len(velocity_histories)
    fig, axes = plt.subplots(
        1, n_algorithms, figsize=(4 * n_algorithms, 4), squeeze=False
    )

    for idx, (algorithm, history) in enumerate(velocity_histories.items()):
        ax = axes[0, idx]

        # Extract time axis
        n_steps = len(history)
        time = np.arange(n_steps) * step_size

        # Plot each vehicle
        vehicle_ids = list(history[0].keys())
        for veh_id in vehicle_ids:
            velocities = [h[veh_id] for h in history]
            color = VEHICLE_COLORS.get(veh_id, "#333333")
            label = "HDV (vehx)" if veh_id == "vehx" else f"CAV ({veh_id})"
            linestyle = "--" if veh_id == "vehx" else "-"
            ax.plot(time, velocities, color=color, label=label, linestyle=linestyle)

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Velocity (m/s)")
        ax.set_title(f"({chr(97+idx)}) {ALGORITHM_NAMES.get(algorithm, algorithm)}")
        ax.set_ylim([0, 35])
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Figure 2: Velocity Results of the Mixed Vehicle Platoon", fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_acceleration_results(
    acceleration_histories: Dict[str, List[Dict[str, float]]],
    step_size: float = 0.1,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot acceleration results (Figure 3)

    Shows acceleration vs time for each CAV under each algorithm

    Args:
        acceleration_histories: Dict mapping algorithm name to acceleration history
        step_size: Simulation step size
        save_path: Path to save figure
        show: Whether to display figure
    """
    n_algorithms = len(acceleration_histories)
    fig, axes = plt.subplots(
        1, n_algorithms, figsize=(4 * n_algorithms, 4), squeeze=False
    )

    for idx, (algorithm, history) in enumerate(acceleration_histories.items()):
        ax = axes[0, idx]

        if not history:
            continue

        n_steps = len(history)
        time = np.arange(n_steps) * step_size

        # Plot each CAV's acceleration
        vehicle_ids = list(history[0].keys())
        for veh_id in vehicle_ids:
            accelerations = [h.get(veh_id, 0) for h in history]
            color = VEHICLE_COLORS.get(veh_id, "#333333")
            ax.plot(time, accelerations, color=color, label=f"CAV ({veh_id})")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Acceleration (m/s²)")
        ax.set_title(f"({chr(97+idx)}) {ALGORITHM_NAMES.get(algorithm, algorithm)}")
        ax.set_ylim([-4, 4])
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        "Figure 3: Acceleration Results of the Mixed Vehicle Platoon", fontsize=14
    )
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_spacing_results(
    spacing_histories: Dict[str, List[Dict[str, float]]],
    desired_gap: float = 20.0,
    safe_gap: float = 5.0,
    step_size: float = 0.1,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot spacing results (Figure 4)

    Shows inter-vehicle spacing vs time for each CAV under each algorithm

    Args:
        spacing_histories: Dict mapping algorithm name to spacing history
        desired_gap: Desired gap (meters)
        safe_gap: Safe gap (meters)
        step_size: Simulation step size
        save_path: Path to save figure
        show: Whether to display figure
    """
    n_algorithms = len(spacing_histories)
    fig, axes = plt.subplots(
        1, n_algorithms, figsize=(4 * n_algorithms, 4), squeeze=False
    )

    for idx, (algorithm, history) in enumerate(spacing_histories.items()):
        ax = axes[0, idx]

        if not history:
            continue

        n_steps = len(history)
        time = np.arange(n_steps) * step_size

        # Plot each CAV's spacing
        vehicle_ids = list(history[0].keys())
        for veh_id in vehicle_ids:
            spacings = [h.get(veh_id, desired_gap) for h in history]
            color = VEHICLE_COLORS.get(veh_id, "#333333")
            ax.plot(time, spacings, color=color, label=f"CAV ({veh_id})")

        # Add reference lines
        ax.axhline(
            y=desired_gap,
            color="green",
            linestyle="--",
            linewidth=1,
            label="Desired Gap",
        )
        ax.axhline(
            y=safe_gap, color="red", linestyle="--", linewidth=1, label="Safe Gap"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Spacing (m)")
        ax.set_title(f"({chr(97+idx)}) {ALGORITHM_NAMES.get(algorithm, algorithm)}")
        ax.set_ylim([0, 40])
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Figure 4: Spacing Results of the Mixed Vehicle Platoon", fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_reward_convergence(
    reward_histories: Dict[str, List[float]],
    window_size: int = 10,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot reward convergence curves (Figure 5)

    Shows cumulative reward per episode for each algorithm

    Based on paper: "After around 200-time steps, the reward values reach a plateau,
    with a final value close to 20,000"

    Args:
        reward_histories: Dict mapping algorithm name to list of episode rewards
        window_size: Smoothing window size
        save_path: Path to save figure
        show: Whether to display figure
    """
    n_algorithms = len(reward_histories)
    fig, axes = plt.subplots(
        1, n_algorithms, figsize=(4 * n_algorithms, 4), squeeze=False
    )

    for idx, (algorithm, rewards) in enumerate(reward_histories.items()):
        ax = axes[0, idx]

        if not rewards:
            continue

        episodes = np.arange(len(rewards))

        # Smooth with moving average
        smoothed = np.convolve(
            rewards, np.ones(window_size) / window_size, mode="valid"
        )
        smooth_episodes = np.arange(len(smoothed)) + window_size // 2

        # Plot raw and smoothed
        ax.plot(
            episodes,
            rewards,
            alpha=0.3,
            color=ALGORITHM_COLORS.get(algorithm, "#333333"),
        )
        ax.plot(
            smooth_episodes,
            smoothed,
            color=ALGORITHM_COLORS.get(algorithm, "#333333"),
            label=f"{ALGORITHM_NAMES.get(algorithm, algorithm)}",
        )

        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.set_title(f"({chr(97+idx)}) {ALGORITHM_NAMES.get(algorithm, algorithm)}")
        ax.grid(True, alpha=0.3)

        # Add convergence reference line (based on paper: ~20,000)
        if algorithm in ["mappo", "dist_ppo"]:
            ax.axhline(y=20000, color="gray", linestyle="--", linewidth=1, alpha=0.5)
        else:
            ax.axhline(y=14000, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    plt.suptitle("Figure 5: Reward Results of the Mixed Vehicle Platoon", fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_reward_comparison(
    reward_histories: Dict[str, List[float]],
    window_size: int = 10,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot all reward curves on single plot for comparison

    Args:
        reward_histories: Dict mapping algorithm name to list of episode rewards
        window_size: Smoothing window size
        save_path: Path to save figure
        show: Whether to display figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    for algorithm, rewards in reward_histories.items():
        if not rewards:
            continue

        episodes = np.arange(len(rewards))

        # Smooth with moving average
        smoothed = np.convolve(
            rewards, np.ones(window_size) / window_size, mode="valid"
        )
        smooth_episodes = np.arange(len(smoothed)) + window_size // 2

        color = ALGORITHM_COLORS.get(algorithm, "#333333")
        ax.plot(episodes, rewards, alpha=0.2, color=color)
        ax.plot(
            smooth_episodes,
            smoothed,
            color=color,
            label=ALGORITHM_NAMES.get(algorithm, algorithm),
            linewidth=2,
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Reward Convergence Comparison")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_rci_comparison(
    rci_data: Dict[str, Dict[float, float]],
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot RCI comparison as bar chart (Table 2 visualization)

    Args:
        rci_data: Dict mapping algorithm name to {packet_loss_rate: RCI}
        save_path: Path to save figure
        show: Whether to display figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Prepare data
    algorithms = list(rci_data.keys())
    packet_loss_rates = sorted(list(list(rci_data.values())[0].keys()))

    x = np.arange(len(packet_loss_rates))
    width = 0.25

    # Plot bars for each algorithm
    for i, algorithm in enumerate(algorithms):
        rci_values = [rci_data[algorithm][rate] for rate in packet_loss_rates]
        color = ALGORITHM_COLORS.get(algorithm, f"C{i}")
        bars = ax.bar(
            x + i * width,
            rci_values,
            width,
            label=ALGORITHM_NAMES.get(algorithm, algorithm),
            color=color,
        )

        # Add value labels on bars
        for bar, val in zip(bars, rci_values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xlabel("Packet Loss Rate")
    ax.set_ylabel("RCI (Relative Congestion Index)")
    ax.set_title(
        "Table 2: RCI Values for Different Algorithms Under Various Packet Loss Rates"
    )
    ax.set_xticks(x + width)
    ax.set_xticklabels([f"{int(r*100)}%" for r in packet_loss_rates])
    ax.legend()
    ax.set_ylim([1.0, 2.0])  # Based on paper values 1.2-1.7
    ax.axhline(
        y=2.0, color="red", linestyle="--", linewidth=1, label="Congestion Threshold"
    )
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_training_losses(
    loss_histories: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot training losses (actor loss, critic loss, entropy)

    Args:
        loss_histories: Dict mapping algorithm to {loss_type: list of losses}
        save_path: Path to save figure
        show: Whether to display figure
    """
    n_algorithms = len(loss_histories)
    fig, axes = plt.subplots(3, n_algorithms, figsize=(4 * n_algorithms, 10))

    loss_types = ["actor_loss", "critic_loss", "entropy"]
    loss_names = ["Actor Loss", "Critic Loss", "Entropy"]

    for col_idx, (algorithm, losses) in enumerate(loss_histories.items()):
        for row_idx, (loss_type, loss_name) in enumerate(zip(loss_types, loss_names)):
            ax = axes[row_idx, col_idx] if n_algorithms > 1 else axes[row_idx]

            if loss_type in losses and losses[loss_type]:
                values = losses[loss_type]
                updates = np.arange(len(values))
                ax.plot(
                    updates, values, color=ALGORITHM_COLORS.get(algorithm, "#333333")
                )

            ax.set_xlabel("Update")
            ax.set_ylabel(loss_name)
            if row_idx == 0:
                ax.set_title(f"{ALGORITHM_NAMES.get(algorithm, algorithm)}")
            ax.grid(True, alpha=0.3)

    plt.suptitle("Training Loss Curves", fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_platoon_state(
    positions: Dict[str, float],
    velocities: Dict[str, float],
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot current state of platoon (bird's eye view)

    Args:
        positions: Dict mapping vehicle ID to position
        velocities: Dict mapping vehicle ID to velocity
        save_path: Path to save figure
        show: Whether to display figure
    """
    fig, ax = plt.subplots(figsize=(12, 3))

    # Sort vehicles by position
    sorted_vehicles = sorted(positions.items(), key=lambda x: x[1], reverse=True)

    # Draw road
    min_pos = min(positions.values()) - 50
    max_pos = max(positions.values()) + 50
    ax.axhline(y=0, color="gray", linewidth=20, alpha=0.3)

    # Draw vehicles
    for veh_id, pos in sorted_vehicles:
        color = VEHICLE_COLORS.get(veh_id, "#333333")
        vel = velocities.get(veh_id, 0)

        # Vehicle rectangle
        vehicle_length = 5
        rect = plt.Rectangle(
            (pos - vehicle_length / 2, -1), vehicle_length, 2, color=color, alpha=0.8
        )
        ax.add_patch(rect)

        # Velocity arrow
        ax.arrow(
            pos, 2, vel / 5, 0, head_width=0.5, head_length=0.3, fc=color, ec=color
        )

        # Label
        label = "HDV" if veh_id == "vehx" else veh_id
        ax.text(pos, -2.5, f"{label}\n{vel:.1f} m/s", ha="center", fontsize=8)

    ax.set_xlim([min_pos, max_pos])
    ax.set_ylim([-5, 5])
    ax.set_xlabel("Position (m)")
    ax.set_title("Platoon State (Bird's Eye View)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # Legend
    hdv_patch = mpatches.Patch(color=VEHICLE_COLORS["vehx"], label="HDV (Leader)")
    cav_patch = mpatches.Patch(color=VEHICLE_COLORS["veh0"], label="CAV (Follower)")
    ax.legend(handles=[hdv_patch, cav_patch], loc="upper right")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def create_all_figures(
    results: Dict[str, Dict], output_dir: str = "figures", show: bool = False
):
    """
    Create all figures from the paper

    Args:
        results: Dictionary containing all experiment results
        output_dir: Directory to save figures
        show: Whether to display figures
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Creating Figure 2: Velocity Results...")
    if "velocity_histories" in results:
        plot_velocity_results(
            results["velocity_histories"],
            save_path=os.path.join(output_dir, "figure2_velocity.png"),
            show=show,
        )

    print("Creating Figure 3: Acceleration Results...")
    if "acceleration_histories" in results:
        plot_acceleration_results(
            results["acceleration_histories"],
            save_path=os.path.join(output_dir, "figure3_acceleration.png"),
            show=show,
        )

    print("Creating Figure 4: Spacing Results...")
    if "spacing_histories" in results:
        plot_spacing_results(
            results["spacing_histories"],
            save_path=os.path.join(output_dir, "figure4_spacing.png"),
            show=show,
        )

    print("Creating Figure 5: Reward Results...")
    if "reward_histories" in results:
        plot_reward_convergence(
            results["reward_histories"],
            save_path=os.path.join(output_dir, "figure5_reward.png"),
            show=show,
        )
        plot_reward_comparison(
            results["reward_histories"],
            save_path=os.path.join(output_dir, "reward_comparison.png"),
            show=show,
        )

    print("Creating Table 2: RCI Comparison...")
    if "rci_data" in results:
        plot_rci_comparison(
            results["rci_data"],
            save_path=os.path.join(output_dir, "table2_rci.png"),
            show=show,
        )

    print(f"All figures saved to {output_dir}/")


if __name__ == "__main__":
    # Test visualization with mock data
    print("Testing Visualization Module...")

    # Generate mock data
    n_steps = 100
    algorithms = ["mappo", "dist_ppo", "value_ppo"]
    vehicles = ["vehx", "veh0", "veh1", "veh2", "veh3", "veh4"]
    cavs = ["veh0", "veh1", "veh2", "veh3", "veh4"]

    # Mock velocity histories
    velocity_histories = {}
    for algo in algorithms:
        history = []
        base_vel = 10.0
        for t in range(n_steps):
            velocities = {}
            for v in vehicles:
                noise = np.random.normal(0, 0.5 if algo == "mappo" else 1.0)
                velocities[v] = base_vel + noise + t * 0.1
            history.append(velocities)
        velocity_histories[algo] = history

    # Mock acceleration histories
    acceleration_histories = {}
    for algo in algorithms:
        history = []
        for t in range(n_steps):
            accels = {}
            for v in cavs:
                noise = np.random.normal(0, 0.3 if algo == "mappo" else 0.6)
                accels[v] = noise
            history.append(accels)
        acceleration_histories[algo] = history

    # Mock spacing histories
    spacing_histories = {}
    for algo in algorithms:
        history = []
        for t in range(n_steps):
            spacings = {}
            for v in cavs:
                noise = np.random.normal(0, 1.0 if algo == "mappo" else 2.0)
                spacings[v] = 20.0 + noise
            history.append(spacings)
        spacing_histories[algo] = history

    # Mock reward histories
    reward_histories = {}
    for algo in algorithms:
        rewards = []
        final_reward = 20000 if algo in ["mappo", "dist_ppo"] else 14000
        for ep in range(200):
            reward = final_reward * (1 - np.exp(-ep / 50)) + np.random.normal(0, 500)
            rewards.append(reward)
        reward_histories[algo] = rewards

    # Mock RCI data
    rci_data = {
        "mappo": {0.1: 1.247, 0.3: 1.326, 0.5: 1.449},
        "dist_ppo": {0.1: 1.253, 0.3: 1.387, 0.5: 1.597},
        "value_ppo": {0.1: 1.392, 0.3: 1.517, 0.5: 1.684},
    }

    # Create all figures
    results = {
        "velocity_histories": velocity_histories,
        "acceleration_histories": acceleration_histories,
        "spacing_histories": spacing_histories,
        "reward_histories": reward_histories,
        "rci_data": rci_data,
    }

    create_all_figures(results, output_dir="test_figures", show=False)

    print("\nAll visualization tests passed!")
