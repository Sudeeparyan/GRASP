"""
Evaluation Script for Q-FAIR-MIX
Evaluate trained models and generate visualizations.
"""

import yaml
import torch
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from envs import MultiAgentHighwayEnv
from algorithms import QFairMix
from utils import MetricsCollector, CooperativeMetrics, plot_cooperative_metrics


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def evaluate_model(
    model_path: str,
    config_path: str = "configs/hyperparameters.yaml",
    num_episodes: int = 100,
    render: bool = False,
    save_video: bool = False,
):
    """
    Evaluate a trained Q-FAIR-MIX model.

    Args:
        model_path: Path to trained model checkpoint
        config_path: Path to configuration file
        num_episodes: Number of evaluation episodes
        render: Whether to render episodes
        save_video: Whether to save video
    """
    # Load configuration
    config = load_config(config_path)

    # Create environment
    print("Creating environment...")
    env_config = {
        "num_agents": config["environment"]["num_agents"],
        "num_lanes": config["environment"]["num_lanes"],
        "occupancy_grid": config["environment"]["occupancy_grid"],
        "vehicle_state_dim": config["environment"]["vehicle_state_dim"],
        "reward": config["reward"],
    }
    env = MultiAgentHighwayEnv(env_config)

    # Create agent
    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = QFairMix(config, device=device)
    agent.load(model_path)

    print(f"Loaded model from {model_path}")

    # Metrics
    metrics = MetricsCollector()
    coop_metrics = CooperativeMetrics()

    # Evaluation loop
    print(f"\nEvaluating for {num_episodes} episodes...")

    for episode in tqdm(range(num_episodes)):
        observations, _ = env.reset()
        done = False
        step = 0

        while not done:
            # Select actions (greedy)
            actions = agent.select_actions(observations, epsilon=0.0)

            # Step environment
            next_observations, rewards, dones, truncated, infos = env.step(actions)

            # Update metrics
            metrics.update_step(rewards, observations, actions, infos)

            # Render if requested
            if render:
                env.render()

            observations = next_observations
            done = all(dones.values()) or all(truncated.values())
            step += 1

        # End episode
        metrics.end_episode(infos)

    # Print results
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    eval_metrics = metrics.get_episode_metrics()

    print(f"\nPerformance Metrics:")
    print(f"  Average Return: {eval_metrics.get('episode_return', 0):.2f}")
    print(f"  Average Episode Length: {eval_metrics.get('episode_length', 0):.1f}")
    print(f"  Cooperative Rate: {eval_metrics.get('cooperative_rate', 0):.2%}")
    print(f"  Average Speed: {eval_metrics.get('average_speed', 0):.2f} m/s")
    print(f"  Collision Rate: {eval_metrics.get('collision_rate', 0):.2%}")
    print(
        f"  Lane Changes per Episode: {eval_metrics.get('lane_changes_per_episode', 0):.1f}"
    )

    # Plot metrics
    print("\nGenerating plots...")

    # Get data
    returns = metrics.get_all_returns()
    cooperative_rates = np.array(metrics.cooperative_rates)
    lane_changes = np.array(metrics.lane_change_counts)
    collisions = np.array(metrics.collision_counts)

    # Plot
    if len(returns) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Returns
        ax = axes[0, 0]
        ax.hist(returns, bins=30, alpha=0.7, edgecolor="black")
        ax.axvline(
            np.mean(returns),
            color="r",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {np.mean(returns):.2f}",
        )
        ax.set_xlabel("Return")
        ax.set_ylabel("Frequency")
        ax.set_title("Return Distribution")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Cooperative rate
        ax = axes[0, 1]
        if len(cooperative_rates) > 0:
            ax.plot(cooperative_rates, alpha=0.5)
            ax.axhline(
                np.mean(cooperative_rates),
                color="r",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(cooperative_rates):.2%}",
            )
            ax.set_xlabel("Episode")
            ax.set_ylabel("Cooperative Rate")
            ax.set_title("Cooperation Over Episodes")
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Lane changes
        ax = axes[1, 0]
        if len(lane_changes) > 0:
            ax.plot(lane_changes, alpha=0.5)
            ax.axhline(
                np.mean(lane_changes),
                color="r",
                linestyle="--",
                linewidth=2,
                label=f"Mean: {np.mean(lane_changes):.1f}",
            )
            ax.set_xlabel("Episode")
            ax.set_ylabel("Lane Changes")
            ax.set_title("Lane Changes per Episode")
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Collisions
        ax = axes[1, 1]
        if len(collisions) > 0:
            collision_rate = collisions / num_episodes
            ax.bar(["Collision Rate"], [collision_rate.mean()])
            ax.set_ylabel("Rate")
            ax.set_title("Collision Rate")
            ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()

        # Save
        output_dir = Path(model_path).parent
        plot_path = output_dir / "evaluation_results.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"Saved plots to {plot_path}")

        plt.show()

    env.close()

    print("\nEvaluation complete!")

    return eval_metrics


def compare_models(
    model_paths: dict,
    config_path: str = "configs/hyperparameters.yaml",
    num_episodes: int = 100,
):
    """
    Compare multiple trained models.

    Args:
        model_paths: Dict mapping model name to checkpoint path
        config_path: Path to configuration file
        num_episodes: Number of evaluation episodes per model
    """
    from utils import plot_comparison

    results = {}

    for model_name, model_path in model_paths.items():
        print(f"\nEvaluating {model_name}...")
        metrics = evaluate_model(
            model_path=model_path,
            config_path=config_path,
            num_episodes=num_episodes,
            render=False,
        )
        results[model_name] = metrics

    # Print comparison table
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(f"{'Model':<20} {'Return':<12} {'Coop Rate':<12} {'Collisions':<12}")
    print("-" * 70)

    for model_name, metrics in results.items():
        print(
            f"{model_name:<20} "
            f"{metrics.get('episode_return', 0):>11.2f} "
            f"{metrics.get('cooperative_rate', 0):>11.2%} "
            f"{metrics.get('collision_rate', 0):>11.2%}"
        )

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Q-FAIR-MIX")
    parser.add_argument(
        "--model", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/hyperparameters.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--episodes", type=int, default=100, help="Number of evaluation episodes"
    )
    parser.add_argument("--render", action="store_true", help="Render episodes")
    parser.add_argument("--save-video", action="store_true", help="Save video")

    args = parser.parse_args()

    evaluate_model(
        model_path=args.model,
        config_path=args.config,
        num_episodes=args.episodes,
        render=args.render,
        save_video=args.save_video,
    )
