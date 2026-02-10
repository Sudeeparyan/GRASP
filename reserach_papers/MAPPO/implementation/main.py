"""
Main Training and Evaluation Script for MAPPO CAV Longitudinal Control
Implementation of: "Multi-Agent Deep Reinforcement Learning for Longitudinal Control
of CAVs in Mixed Traffic Environments with Unreliable Communication"

This script implements the full experimental pipeline from Section 4:
1. Training with 10% packet loss rate (Section 4.2)
2. Performance comparison: MAPPO vs Dist-PPO vs Value-PPO
3. Packet loss rate experiments: 10%, 30%, 50% (Section 4.3)
4. Generate all figures and tables from the paper

Usage:
    python main.py --mode train --algorithm mappo
    python main.py --mode train_all
    python main.py --mode evaluate --packet_loss_rate 0.1
    python main.py --mode full_experiment
"""

import argparse
import os
import sys
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
from tqdm import tqdm


def convert_to_serializable(obj: Any) -> Any:
    """
    Convert numpy types to Python native types for JSON serialization.

    Args:
        obj: Object to convert

    Returns:
        JSON-serializable object
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64, np.floating)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif hasattr(obj, "__dict__"):
        # Handle dataclass-like objects
        return convert_to_serializable(obj.__dict__)
    return obj


from config import Config, get_config, save_config
from env import CAVPlatoonEnv, make_cav_env
from agents import MAPPOAgent, DistributionPPOAgent, ValuePPOAgent, create_agent
from sumo_config_generator import generate_all_sumo_files
from metrics import (
    EpisodeMetrics,
    ExperimentMetrics,
    collect_episode_metrics,
    aggregate_experiment_metrics,
    generate_rci_table,
    print_experiment_summary,
    MetricsLogger,
    compute_rci,
)
from visualization import (
    plot_velocity_results,
    plot_acceleration_results,
    plot_spacing_results,
    plot_reward_convergence,
    plot_reward_comparison,
    plot_rci_comparison,
    create_all_figures,
)


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train_episode(
    env: CAVPlatoonEnv, agent, use_global_state: bool = True
) -> EpisodeMetrics:
    """
    Train for one episode

    Args:
        env: Environment instance
        agent: Agent instance
        use_global_state: Whether to use global state (MAPPO vs PPO)

    Returns:
        Episode metrics
    """
    obs, info = env.reset()
    done = False
    truncated = False

    while not (done or truncated):
        if use_global_state:
            # MAPPO uses global state for critic
            global_state = env.get_global_state()
            action, value, log_prob = agent.select_action(obs, global_state)

            # Step environment
            next_obs, reward, done, truncated, info = env.step(action)

            # Store transition
            agent.store_transition(
                obs, action, reward, done or truncated, value, log_prob, global_state
            )
        else:
            # Standard PPO uses local observation only
            action, value, log_prob = agent.select_action(obs)

            next_obs, reward, done, truncated, info = env.step(action)

            agent.store_transition(
                obs, action, reward, done or truncated, value, log_prob
            )

        obs = next_obs

    # Compute advantages at end of episode
    if use_global_state:
        global_state = env.get_global_state()
        agent.compute_advantages(obs, global_state)
    else:
        agent.compute_advantages(obs)

    # Perform PPO update
    update_stats = agent.update()

    # Collect metrics
    return collect_episode_metrics(env)


def evaluate_episode(
    env: CAVPlatoonEnv, agent, use_global_state: bool = True, deterministic: bool = True
) -> EpisodeMetrics:
    """
    Evaluate for one episode without training

    Args:
        env: Environment instance
        agent: Agent instance
        use_global_state: Whether to use global state
        deterministic: Use deterministic policy

    Returns:
        Episode metrics
    """
    obs, info = env.reset()
    done = False
    truncated = False

    while not (done or truncated):
        if use_global_state:
            global_state = env.get_global_state()
            action, _, _ = agent.select_action(
                obs, global_state, deterministic=deterministic
            )
        else:
            action, _, _ = agent.select_action(obs, deterministic=deterministic)

        obs, reward, done, truncated, info = env.step(action)

    return collect_episode_metrics(env)


def train_agent(
    algorithm: str,
    config: Config,
    num_episodes: int = 300,
    eval_frequency: int = 10,
    save_frequency: int = 50,
    packet_loss_rate: float = 0.1,
    use_sumo: bool = False,
    device: str = "cpu",
    output_dir: str = "results",
) -> Tuple[object, Dict]:
    """
    Train an agent

    Args:
        algorithm: 'mappo', 'dist_ppo', or 'value_ppo'
        config: Configuration object
        num_episodes: Number of training episodes
        eval_frequency: Evaluation frequency
        save_frequency: Checkpoint save frequency
        packet_loss_rate: Packet loss rate for training
        use_sumo: Whether to use SUMO simulation
        device: Compute device
        output_dir: Output directory

    Returns:
        Tuple of (trained agent, training results)
    """
    print(f"\n{'='*60}")
    print(f"Training {algorithm.upper()} Agent")
    print(f"Packet Loss Rate: {int(packet_loss_rate*100)}%")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Create environment
    env = make_cav_env(
        packet_loss_rate=packet_loss_rate, use_sumo=use_sumo, config=config
    )

    # Get dimensions
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    global_state_dim = obs_dim  # Same for this setup

    # Create agent
    use_global_state = algorithm == "mappo"
    agent = create_agent(
        algorithm,
        obs_dim,
        action_dim,
        global_state_dim if use_global_state else None,
        config,
        device,
    )

    # Create output directories
    checkpoint_dir = os.path.join(output_dir, algorithm, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Training loop
    metrics_logger = MetricsLogger(os.path.join(output_dir, algorithm))
    episode_rewards = []
    best_reward = float("-inf")

    pbar = tqdm(range(num_episodes), desc=f"Training {algorithm}")

    for episode in pbar:
        # Train episode
        episode_metrics = train_episode(env, agent, use_global_state)

        # Log metrics
        episode_rewards.append(episode_metrics.total_reward)
        metrics_logger.log_episode_reward(algorithm, episode_metrics.total_reward)

        # Update progress bar
        avg_reward = np.mean(episode_rewards[-50:]) if episode_rewards else 0
        pbar.set_postfix(
            {
                "reward": f"{episode_metrics.total_reward:.1f}",
                "avg_reward": f"{avg_reward:.1f}",
            }
        )

        # Evaluation
        if (episode + 1) % eval_frequency == 0:
            eval_metrics = evaluate_episode(env, agent, use_global_state)
            print(
                f"\nEpisode {episode+1}: Eval Reward = {eval_metrics.total_reward:.1f}"
            )

        # Save checkpoint
        if (episode + 1) % save_frequency == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{episode+1}.pt")
            agent.save(checkpoint_path)

            # Save best model
            if episode_metrics.total_reward > best_reward:
                best_reward = episode_metrics.total_reward
                agent.save(os.path.join(checkpoint_dir, "best_model.pt"))

    # Final save
    agent.save(os.path.join(checkpoint_dir, "final_model.pt"))

    # Collect final evaluation results
    print("\nFinal Evaluation...")
    final_metrics_list = []
    for _ in range(5):
        eval_metrics = evaluate_episode(env, agent, use_global_state)
        final_metrics_list.append(eval_metrics)

    final_results = aggregate_experiment_metrics(final_metrics_list)
    print_experiment_summary(final_results, algorithm, packet_loss_rate)

    env.close()

    return agent, {
        "episode_rewards": episode_rewards,
        "training_stats": agent.training_stats,
        "final_metrics": final_results,
    }


def run_packet_loss_experiment(
    algorithm: str,
    agent,
    config: Config,
    packet_loss_rates: List[float] = [0.1, 0.3, 0.5],
    num_episodes: int = 10,
    use_sumo: bool = False,
) -> Dict[float, ExperimentMetrics]:
    """
    Run packet loss rate experiments (Section 4.3)

    Args:
        algorithm: Algorithm name
        agent: Trained agent
        config: Configuration
        packet_loss_rates: List of packet loss rates to test
        num_episodes: Number of evaluation episodes per rate
        use_sumo: Whether to use SUMO

    Returns:
        Dict mapping packet loss rate to experiment metrics
    """
    print(f"\n{'='*60}")
    print(f"Packet Loss Rate Experiments: {algorithm}")
    print(f"{'='*60}\n")

    use_global_state = algorithm == "mappo"
    results = {}

    for rate in packet_loss_rates:
        print(f"\nTesting with {int(rate*100)}% packet loss...")

        # Create environment with specific packet loss rate
        env = make_cav_env(packet_loss_rate=rate, use_sumo=use_sumo, config=config)

        # Run evaluation episodes
        episode_metrics_list = []
        for ep in range(num_episodes):
            metrics = evaluate_episode(env, agent, use_global_state)
            episode_metrics_list.append(metrics)

        # Aggregate results
        exp_metrics = aggregate_experiment_metrics(episode_metrics_list)
        results[rate] = exp_metrics

        print(f"  RCI: {exp_metrics.rci:.3f}")
        print(f"  Mean Reward: {exp_metrics.mean_reward:.1f}")
        print(f"  Collision Rate: {exp_metrics.collision_rate*100:.1f}%")

        env.close()

    return results


def run_full_experiment(
    config: Config,
    num_training_episodes: int = 300,
    num_eval_episodes: int = 10,
    packet_loss_rates: List[float] = [0.1, 0.3, 0.5],
    use_sumo: bool = False,
    device: str = "cpu",
    output_dir: str = "results",
):
    """
    Run the full experiment as described in Section 4

    This includes:
    1. Training all three algorithms
    2. Performance evaluation
    3. Packet loss rate experiments
    4. Generating all figures and tables

    Args:
        config: Configuration object
        num_training_episodes: Training episodes
        num_eval_episodes: Evaluation episodes
        packet_loss_rates: Packet loss rates to test
        use_sumo: Whether to use SUMO
        device: Compute device
        output_dir: Output directory
    """
    print("\n" + "=" * 80)
    print("FULL EXPERIMENT: Distribution-based MAPPO for CAV Longitudinal Control")
    print("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = os.path.join(output_dir, f"experiment_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)

    # Save configuration
    save_config(config, os.path.join(experiment_dir, "config.yaml"))

    # Generate SUMO files (if needed)
    if use_sumo:
        print("\nGenerating SUMO configuration files...")
        generate_all_sumo_files()

    algorithms = ["mappo", "dist_ppo", "value_ppo"]
    all_results = {"training": {}, "evaluation": {}, "packet_loss_experiments": {}}

    # Phase 1: Train all algorithms
    print("\n" + "-" * 60)
    print("PHASE 1: Training All Algorithms")
    print("-" * 60)

    trained_agents = {}
    for algorithm in algorithms:
        agent, train_results = train_agent(
            algorithm=algorithm,
            config=config,
            num_episodes=num_training_episodes,
            packet_loss_rate=0.1,  # Default 10% for training
            use_sumo=use_sumo,
            device=device,
            output_dir=experiment_dir,
        )
        trained_agents[algorithm] = agent
        all_results["training"][algorithm] = train_results

    # Phase 2: Packet loss rate experiments
    print("\n" + "-" * 60)
    print("PHASE 2: Packet Loss Rate Experiments")
    print("-" * 60)

    for algorithm, agent in trained_agents.items():
        exp_results = run_packet_loss_experiment(
            algorithm=algorithm,
            agent=agent,
            config=config,
            packet_loss_rates=packet_loss_rates,
            num_episodes=num_eval_episodes,
            use_sumo=use_sumo,
        )
        all_results["packet_loss_experiments"][algorithm] = exp_results

    # Phase 3: Generate Table 2 (RCI Comparison)
    print("\n" + "-" * 60)
    print("PHASE 3: Generating Results")
    print("-" * 60)

    # Build RCI data for Table 2
    rci_data = {}
    for algorithm, exp_results in all_results["packet_loss_experiments"].items():
        rci_data[algorithm] = {
            rate: metrics.rci for rate, metrics in exp_results.items()
        }

    rci_table = generate_rci_table(
        {
            "mappo": all_results["packet_loss_experiments"]["mappo"],
            "dist_ppo": all_results["packet_loss_experiments"]["dist_ppo"],
            "value_ppo": all_results["packet_loss_experiments"]["value_ppo"],
        }
    )
    print(
        "\nTable 2: RCI Values for Different Algorithms Under Various Packet Loss Rates"
    )
    print(rci_table)

    # Save RCI table
    rci_table.to_csv(os.path.join(experiment_dir, "table2_rci.csv"))

    # Phase 4: Generate Figures
    print("\n" + "-" * 60)
    print("PHASE 4: Generating Figures")
    print("-" * 60)

    # Collect data for visualization
    figure_data = {
        "reward_histories": {
            algo: results["episode_rewards"]
            for algo, results in all_results["training"].items()
        },
        "rci_data": rci_data,
    }

    # Create figures
    figures_dir = os.path.join(experiment_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Figure 5: Reward convergence
    plot_reward_comparison(
        figure_data["reward_histories"],
        save_path=os.path.join(figures_dir, "figure5_reward_convergence.png"),
        show=False,
    )

    # RCI comparison
    plot_rci_comparison(
        figure_data["rci_data"],
        save_path=os.path.join(figures_dir, "table2_rci_chart.png"),
        show=False,
    )

    # Save all results
    results_summary = {
        "training_rewards": {
            algo: results["episode_rewards"]
            for algo, results in all_results["training"].items()
        },
        "rci_values": rci_data,
        "final_performance": {
            algo: {
                "mean_reward": all_results["training"][algo][
                    "final_metrics"
                ].mean_reward,
                "collision_rate": all_results["training"][algo][
                    "final_metrics"
                ].collision_rate,
            }
            for algo in algorithms
        },
    }

    # Convert numpy types to native Python types for JSON serialization
    results_summary = convert_to_serializable(results_summary)

    with open(os.path.join(experiment_dir, "results_summary.json"), "w") as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n{'='*80}")
    print("EXPERIMENT COMPLETED")
    print(f"Results saved to: {experiment_dir}")
    print(f"{'='*80}\n")

    return all_results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="MAPPO CAV Longitudinal Control Training and Evaluation"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "train_all", "evaluate", "full_experiment"],
        help="Operation mode",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="mappo",
        choices=["mappo", "dist_ppo", "value_ppo"],
        help="Algorithm to train/evaluate",
    )
    parser.add_argument(
        "--num_episodes", type=int, default=300, help="Number of training episodes"
    )
    parser.add_argument(
        "--packet_loss_rate",
        type=float,
        default=0.1,
        help="Packet loss rate (0.1, 0.3, or 0.5)",
    )
    parser.add_argument(
        "--use_sumo",
        action="store_true",
        help="Use SUMO simulation (requires SUMO installation)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (cuda or cpu)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="results", help="Output directory for results"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint for evaluation"
    )

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Get configuration
    config = get_config()
    config.training.seed = args.seed

    print(f"\n{'='*60}")
    print("MAPPO CAV Longitudinal Control Implementation")
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print(f"Random Seed: {args.seed}")
    print(f"{'='*60}\n")

    if args.mode == "train":
        # Train single algorithm
        train_agent(
            algorithm=args.algorithm,
            config=config,
            num_episodes=args.num_episodes,
            packet_loss_rate=args.packet_loss_rate,
            use_sumo=args.use_sumo,
            device=args.device,
            output_dir=args.output_dir,
        )

    elif args.mode == "train_all":
        # Train all algorithms
        for algorithm in ["mappo", "dist_ppo", "value_ppo"]:
            train_agent(
                algorithm=algorithm,
                config=config,
                num_episodes=args.num_episodes,
                packet_loss_rate=args.packet_loss_rate,
                use_sumo=args.use_sumo,
                device=args.device,
                output_dir=args.output_dir,
            )

    elif args.mode == "evaluate":
        # Evaluate a trained model
        if args.checkpoint is None:
            print("Error: --checkpoint required for evaluation mode")
            return

        # Load agent and evaluate
        env = make_cav_env(
            packet_loss_rate=args.packet_loss_rate,
            use_sumo=args.use_sumo,
            config=config,
        )

        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        agent = create_agent(
            args.algorithm, obs_dim, action_dim, obs_dim, config, args.device
        )
        agent.load(args.checkpoint)

        # Run evaluation
        use_global_state = args.algorithm == "mappo"
        metrics_list = []

        print("Running evaluation...")
        for _ in tqdm(range(10)):
            metrics = evaluate_episode(env, agent, use_global_state)
            metrics_list.append(metrics)

        results = aggregate_experiment_metrics(metrics_list)
        print_experiment_summary(results, args.algorithm, args.packet_loss_rate)

        env.close()

    elif args.mode == "full_experiment":
        # Run complete experiment
        run_full_experiment(
            config=config,
            num_training_episodes=args.num_episodes,
            packet_loss_rates=[0.1, 0.3, 0.5],
            use_sumo=args.use_sumo,
            device=args.device,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
