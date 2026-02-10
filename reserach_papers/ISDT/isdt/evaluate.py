"""
Evaluation Script for ISDT

Comprehensive evaluation of trained ISDT models as described in Section 4.

This script:
1. Evaluates across different merging levels (1, 2, 3)
2. Computes metrics: collision rate, average velocity, merge success rate
3. Generates visualizations and statistics
4. Compares with baseline methods (if available)

Metrics from Paper (Section 4):
- Collision Rate: Percentage of episodes with collisions
- Average Velocity: Mean velocity achieved by CAVs
- Merge Success Rate: Percentage of successful merges
"""

import os
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
from datetime import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from .config import ISDTConfig
from .models import ISDTModel, create_isdt_model
from .agent import ISDTAgent
from .envs import HighwayMergingEnv, make_highway_merging_env


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate ISDT model")

    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes per level",
    )
    parser.add_argument(
        "--merging-levels",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Merging levels to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./eval_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Device (cpu/cuda/auto)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--render", action="store_true", help="Render episodes")
    parser.add_argument(
        "--save-trajectories", action="store_true", help="Save trajectory data"
    )

    return parser.parse_args()


def load_model(
    checkpoint_path: str, device: torch.device
) -> Tuple[ISDTModel, ISDTConfig]:
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = create_isdt_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, config


@torch.no_grad()
def evaluate_episode(
    env: HighwayMergingEnv,
    agent: ISDTAgent,
    device: torch.device,
    render: bool = False,
    save_trajectory: bool = False,
) -> Dict:
    """
    Evaluate a single episode.

    Returns:
        Dictionary with episode statistics
    """
    obs, info = env.reset()

    episode_reward = 0
    episode_length = 0
    collision_occurred = False
    merges = 0
    velocities = []
    headways = []
    trajectory = [] if save_trajectory else None

    done = False

    while not done:
        # Get actions (deterministic) - agent.act expects numpy arrays
        result = agent.act(obs["global_state"], obs["observations"], deterministic=True)

        # Combine steering and acceleration into action array
        actions = np.stack([result.steering, result.acceleration], axis=-1)
        actions = actions.reshape(-1)

        # Save trajectory state
        if save_trajectory:
            trajectory.append(
                {
                    "step": episode_length,
                    "observations": obs["observations"].tolist(),
                    "actions": actions.tolist(),
                    "roles": result.roles.tolist(),
                    "c_steer": result.c_steer.tolist(),
                    "c_accel": result.c_accel.tolist(),
                }
            )

        # Step environment
        obs, rewards, terminated, truncated, info = env.step(actions)

        # Update statistics
        episode_reward += rewards.sum()
        episode_length += 1

        if info.get("collisions", 0) > 0:
            collision_occurred = True

        merges = info.get("merges", 0)

        # Track velocities
        if "avg_speed" in info:
            velocities.append(info["avg_speed"])

        done = terminated or truncated

        if render:
            env.render()

    return {
        "episode_reward": episode_reward,
        "episode_length": episode_length,
        "collision": collision_occurred,
        "merges": merges,
        "avg_velocity": np.mean(velocities) if velocities else 0,
        "trajectory": trajectory,
    }


def evaluate_level(
    agent: ISDTAgent,
    config: ISDTConfig,
    device: torch.device,
    merging_level: int,
    num_episodes: int,
    render: bool = False,
    save_trajectories: bool = False,
    seed: int = 42,
) -> Dict:
    """
    Evaluate model on a specific merging level.

    Returns:
        Dictionary with aggregated statistics
    """
    print(f"\nEvaluating Merging Level {merging_level}...")

    env = make_highway_merging_env(
        num_cavs=config.num_agents,
        num_hdvs=config.max_hdvs,
        merging_level=merging_level,
        seed=seed,
    )

    results = {
        "rewards": [],
        "lengths": [],
        "collisions": [],
        "merges": [],
        "velocities": [],
        "trajectories": [],
    }

    for ep in tqdm(range(num_episodes), desc=f"Level {merging_level}"):
        ep_result = evaluate_episode(env, agent, device, render, save_trajectories)

        results["rewards"].append(ep_result["episode_reward"])
        results["lengths"].append(ep_result["episode_length"])
        results["collisions"].append(ep_result["collision"])
        results["merges"].append(ep_result["merges"])
        results["velocities"].append(ep_result["avg_velocity"])

        if ep_result["trajectory"]:
            results["trajectories"].append(ep_result["trajectory"])

    env.close()

    # Compute aggregate statistics
    stats = {
        "merging_level": merging_level,
        "num_episodes": num_episodes,
        "avg_reward": float(np.mean(results["rewards"])),
        "std_reward": float(np.std(results["rewards"])),
        "collision_rate": float(np.mean(results["collisions"])) * 100,
        "avg_velocity": float(np.mean(results["velocities"])),
        "std_velocity": float(np.std(results["velocities"])),
        "avg_merges": float(np.mean(results["merges"])),
        "avg_length": float(np.mean(results["lengths"])),
    }

    return stats, results


def compare_baselines(
    agent: ISDTAgent,
    config: ISDTConfig,
    device: torch.device,
    merging_level: int,
    num_episodes: int = 50,
) -> Dict:
    """
    Compare ISDT with baseline methods.

    Baselines (simulated):
    - Random: Random actions
    - IDM-only: Use IDM controller for all vehicles
    - Greedy: Maximize immediate reward
    """
    print(f"\nComparing with baselines on Level {merging_level}...")

    results = {
        "ISDT": {},
        "Random": {},
        "IDM": {},
    }

    # Evaluate ISDT
    isdt_stats, _ = evaluate_level(agent, config, device, merging_level, num_episodes)
    results["ISDT"] = isdt_stats

    # Evaluate Random baseline
    env = make_highway_merging_env(
        num_cavs=config.num_agents,
        num_hdvs=config.max_hdvs,
        merging_level=merging_level,
    )

    random_rewards = []
    random_collisions = []
    random_velocities = []

    for _ in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        collision = False
        velocities = []
        done = False

        while not done:
            actions = env.action_space.sample()
            obs, rewards, terminated, truncated, info = env.step(actions)
            episode_reward += rewards.sum()
            if info.get("collisions", 0) > 0:
                collision = True
            if "avg_speed" in info:
                velocities.append(info["avg_speed"])
            done = terminated or truncated

        random_rewards.append(episode_reward)
        random_collisions.append(collision)
        random_velocities.append(np.mean(velocities) if velocities else 0)

    results["Random"] = {
        "avg_reward": float(np.mean(random_rewards)),
        "collision_rate": float(np.mean(random_collisions)) * 100,
        "avg_velocity": float(np.mean(random_velocities)),
    }

    env.close()

    return results


def plot_results(all_stats: List[Dict], output_dir: Path):
    """Generate evaluation plots."""

    levels = [s["merging_level"] for s in all_stats]

    # Plot 1: Rewards by level
    plt.figure(figsize=(10, 6))
    rewards = [s["avg_reward"] for s in all_stats]
    reward_stds = [s["std_reward"] for s in all_stats]

    plt.bar(levels, rewards, yerr=reward_stds, capsize=5, color="steelblue")
    plt.xlabel("Merging Level")
    plt.ylabel("Average Episode Reward")
    plt.title("ISDT Performance by Traffic Density")
    plt.xticks(levels)
    plt.tight_layout()
    plt.savefig(output_dir / "rewards_by_level.png", dpi=150)
    plt.close()

    # Plot 2: Collision rate by level
    plt.figure(figsize=(10, 6))
    collision_rates = [s["collision_rate"] for s in all_stats]

    bars = plt.bar(levels, collision_rates, color="coral")
    plt.xlabel("Merging Level")
    plt.ylabel("Collision Rate (%)")
    plt.title("Collision Rate by Traffic Density")
    plt.xticks(levels)

    # Add value labels
    for bar, rate in zip(bars, collision_rates):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{rate:.1f}%",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(output_dir / "collision_rate_by_level.png", dpi=150)
    plt.close()

    # Plot 3: Average velocity by level
    plt.figure(figsize=(10, 6))
    velocities = [s["avg_velocity"] for s in all_stats]
    vel_stds = [s["std_velocity"] for s in all_stats]

    plt.bar(levels, velocities, yerr=vel_stds, capsize=5, color="seagreen")
    plt.xlabel("Merging Level")
    plt.ylabel("Average Velocity (m/s)")
    plt.title("Average Velocity by Traffic Density")
    plt.xticks(levels)
    plt.tight_layout()
    plt.savefig(output_dir / "velocity_by_level.png", dpi=150)
    plt.close()

    # Plot 4: Multi-metric comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Rewards
    axes[0].bar(levels, rewards, color="steelblue")
    axes[0].set_xlabel("Merging Level")
    axes[0].set_ylabel("Avg Reward")
    axes[0].set_title("Reward")

    # Collision Rate
    axes[1].bar(levels, collision_rates, color="coral")
    axes[1].set_xlabel("Merging Level")
    axes[1].set_ylabel("Collision Rate (%)")
    axes[1].set_title("Safety")

    # Velocity
    axes[2].bar(levels, velocities, color="seagreen")
    axes[2].set_xlabel("Merging Level")
    axes[2].set_ylabel("Avg Velocity (m/s)")
    axes[2].set_title("Efficiency")

    plt.tight_layout()
    plt.savefig(output_dir / "multi_metric_comparison.png", dpi=150)
    plt.close()

    print(f"\nPlots saved to {output_dir}")


def save_results(all_stats: List[Dict], output_dir: Path):
    """Save results to JSON."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results = {"timestamp": timestamp, "stats_by_level": all_stats}

    with open(output_dir / "eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Also save as a simple text report
    with open(output_dir / "eval_report.txt", "w") as f:
        f.write("ISDT Evaluation Report\n")
        f.write("=" * 60 + "\n\n")

        for stats in all_stats:
            f.write(f"Merging Level {stats['merging_level']}\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Episodes: {stats['num_episodes']}\n")
            f.write(
                f"  Avg Reward: {stats['avg_reward']:.2f} ± {stats['std_reward']:.2f}\n"
            )
            f.write(f"  Collision Rate: {stats['collision_rate']:.1f}%\n")
            f.write(
                f"  Avg Velocity: {stats['avg_velocity']:.2f} ± {stats['std_velocity']:.2f} m/s\n"
            )
            f.write(f"  Avg Merges: {stats['avg_merges']:.2f}\n")
            f.write(f"  Avg Episode Length: {stats['avg_length']:.1f}\n")
            f.write("\n")

    print(f"Results saved to {output_dir}")


def main():
    """Main evaluation function."""
    args = parse_args()

    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model, config = load_model(args.checkpoint, device)
    agent = ISDTAgent(model, config, device)

    print(f"\nModel Configuration:")
    print(f"  Agents: {config.num_agents}")
    print(f"  Embed dim: {config.embed_dim}")
    print(f"  ITB layers: {config.num_itb_layers}")
    print(f"  OTB layers: {config.num_otb_layers}")

    # Evaluate on each merging level
    all_stats = []
    all_results = {}

    for level in args.merging_levels:
        stats, results = evaluate_level(
            agent,
            config,
            device,
            merging_level=level,
            num_episodes=args.num_episodes,
            render=args.render,
            save_trajectories=args.save_trajectories,
            seed=args.seed,
        )

        all_stats.append(stats)
        all_results[level] = results

        print(f"\nLevel {level} Results:")
        print(f"  Avg Reward: {stats['avg_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"  Collision Rate: {stats['collision_rate']:.1f}%")
        print(f"  Avg Velocity: {stats['avg_velocity']:.2f} m/s")

    # Generate plots
    plot_results(all_stats, output_dir)

    # Save results
    save_results(all_stats, output_dir)

    # Save trajectories if requested
    if args.save_trajectories:
        with open(output_dir / "trajectories.json", "w") as f:
            json.dump(
                {
                    level: results["trajectories"]
                    for level, results in all_results.items()
                },
                f,
            )

    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)

    # Summary table
    print("\nSummary Table:")
    print("-" * 60)
    print(f"{'Level':<10} {'Reward':<15} {'Collision':<12} {'Velocity':<12}")
    print("-" * 60)
    for stats in all_stats:
        print(
            f"{stats['merging_level']:<10} "
            f"{stats['avg_reward']:.2f} ± {stats['std_reward']:.2f}".ljust(15) + " "
            f"{stats['collision_rate']:.1f}%".ljust(12) + " "
            f"{stats['avg_velocity']:.2f} m/s"
        )
    print("-" * 60)


if __name__ == "__main__":
    main()
