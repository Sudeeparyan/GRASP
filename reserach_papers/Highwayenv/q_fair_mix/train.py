"""
Training Script for Q-FAIR-MIX
Implements the complete training loop with all components.
"""

import yaml
import torch
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import time

from envs import MultiAgentHighwayEnv
from algorithms import QFairMix
from utils import EpisodeReplayBuffer, MetricsCollector, plot_training_curves


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def train(config_path: str = "configs/hyperparameters.yaml"):
    """
    Main training function.

    Paper Reference: Table I - Training Hyperparameters
    - Episodes: 10000
    - Batch size: 32 episodes
    - Buffer size: 5000 episodes
    - Learning rate: 0.001 (RMSprop)
    - Epsilon annealing: 50k steps
    """
    # Load configuration
    config = load_config(config_path)

    # Set random seeds
    seed = config.get("seed", 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Create log directory
    log_dir = Path(config["logging"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    # Tensorboard writer
    if config["logging"]["tensorboard"]:
        writer = SummaryWriter(log_dir / "tensorboard")
    else:
        writer = None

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
    print("Creating Q-FAIR-MIX agent...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    agent = QFairMix(config, device=device)

    # Create replay buffer
    buffer_size = config["training"]["buffer_size"]
    replay_buffer = EpisodeReplayBuffer(capacity=buffer_size)

    # Metrics collector
    metrics = MetricsCollector()

    # Training parameters
    max_episodes = config["training"]["max_episodes"]
    batch_size = config["training"]["batch_size"]
    train_frequency = config["training"]["train_frequency"]

    # Epsilon schedule for exploration
    epsilon_start = config["training"]["epsilon_start"]
    epsilon_end = config["training"]["epsilon_end"]
    epsilon_decay_steps = config["training"]["epsilon_decay_steps"]
    epsilon = epsilon_start
    epsilon_decay = (epsilon_start - epsilon_end) / epsilon_decay_steps

    # Training loop
    print(f"\nStarting training for {max_episodes} episodes...")
    print("=" * 70)

    total_steps = 0
    training_losses = []
    fairness_losses = []

    for episode in range(max_episodes):
        # Reset environment
        observations, _ = env.reset()
        episode_reward = 0
        done = False
        step = 0

        while not done:
            # Select actions
            actions = agent.select_actions(observations, epsilon=epsilon)

            # Take step in environment
            next_observations, rewards, dones, truncated, infos = env.step(actions)

            # Store transition in buffer
            replay_buffer.add_transition(
                observation=observations,
                action=actions,
                reward=rewards,
                next_observation=next_observations,
                done=dones,
            )

            # Update metrics
            metrics.update_step(rewards, observations, actions, infos)

            # Update state
            observations = next_observations
            episode_reward += sum(rewards.values()) / len(rewards)
            step += 1
            total_steps += 1

            # Decay epsilon
            if epsilon > epsilon_end:
                epsilon -= epsilon_decay
                epsilon = max(epsilon, epsilon_end)

            # Training step
            if total_steps % train_frequency == 0 and replay_buffer.is_ready(
                batch_size
            ):
                batch = replay_buffer.sample_batch(batch_size)

                if batch is not None:
                    loss_dict = agent.train_step(batch)
                    training_losses.append(loss_dict["total_loss"])
                    fairness_losses.append(loss_dict["fairness_loss"])

                    # Log to tensorboard
                    if writer:
                        writer.add_scalar(
                            "Loss/total", loss_dict["total_loss"], total_steps
                        )
                        writer.add_scalar("Loss/td", loss_dict["td_loss"], total_steps)
                        writer.add_scalar(
                            "Loss/fairness", loss_dict["fairness_loss"], total_steps
                        )
                        writer.add_scalar("Q/mean", loss_dict["q_mean"], total_steps)

            # Check termination
            done = all(dones.values()) or all(truncated.values())

        # End episode
        replay_buffer.end_episode()
        metrics.end_episode(infos)

        # Logging
        if (episode + 1) % config["logging"]["print_frequency"] == 0:
            episode_metrics = metrics.get_episode_metrics()

            print(f"\nEpisode {episode + 1}/{max_episodes}")
            print(f"  Steps: {total_steps}")
            print(f"  Epsilon: {epsilon:.4f}")
            print(f"  Return: {episode_metrics.get('episode_return', 0):.2f}")
            print(
                f"  Cooperative Rate: {episode_metrics.get('cooperative_rate', 0):.2%}"
            )
            print(f"  Buffer Size: {len(replay_buffer)} episodes")

            if training_losses:
                print(f"  Recent Loss: {np.mean(training_losses[-100:]):.4f}")
                print(f"  Fairness Loss: {np.mean(fairness_losses[-100:]):.4f}")

            if writer:
                writer.add_scalar(
                    "Episode/return", episode_metrics.get("episode_return", 0), episode
                )
                writer.add_scalar(
                    "Episode/length", episode_metrics.get("episode_length", 0), episode
                )
                writer.add_scalar(
                    "Episode/cooperative_rate",
                    episode_metrics.get("cooperative_rate", 0),
                    episode,
                )
                writer.add_scalar("Training/epsilon", epsilon, episode)

        # Save checkpoint
        if (episode + 1) % config["logging"]["save_frequency"] == 0:
            checkpoint_path = log_dir / f"checkpoint_episode_{episode + 1}.pt"
            agent.save(str(checkpoint_path))
            print(f"  Saved checkpoint: {checkpoint_path}")

        # Evaluation
        if (episode + 1) % config["evaluation"]["eval_frequency"] == 0:
            print("\n  Running evaluation...")
            eval_metrics = evaluate(agent, env, num_episodes=10)
            print(
                f"  Eval Return: {eval_metrics['mean_return']:.2f} ± {eval_metrics['std_return']:.2f}"
            )

            if writer:
                writer.add_scalar("Eval/return", eval_metrics["mean_return"], episode)

    # Final save
    final_path = log_dir / "final_model.pt"
    agent.save(str(final_path))
    print(f"\nTraining complete! Final model saved to {final_path}")

    # Plot training curves
    print("\nGenerating training plots...")
    returns = metrics.get_all_returns()
    plot_training_curves(
        returns=returns,
        losses=np.array(training_losses) if training_losses else None,
        fairness_scores=np.array(fairness_losses) if fairness_losses else None,
        save_path=str(log_dir / "training_curves.png"),
    )

    # Close
    env.close()
    if writer:
        writer.close()

    print("\nTraining complete!")


def evaluate(agent, env, num_episodes: int = 100, render: bool = False) -> dict:
    """
    Evaluate trained agent.

    Args:
        agent: Trained Q-FAIR-MIX agent
        env: Environment
        num_episodes: Number of evaluation episodes
        render: Whether to render episodes

    Returns:
        Dictionary of evaluation metrics
    """
    returns = []
    cooperative_rates = []
    collision_counts = []

    for episode in range(num_episodes):
        observations, _ = env.reset()
        episode_return = 0
        done = False
        same_lane_steps = 0
        total_steps = 0

        while not done:
            # Greedy action selection (epsilon=0)
            actions = agent.select_actions(observations, epsilon=0.0)

            # Step
            next_observations, rewards, dones, truncated, infos = env.step(actions)

            # Track metrics
            episode_return += sum(rewards.values()) / len(rewards)

            # Track cooperation (simplified)
            if len(set(actions.values())) == 1:
                same_lane_steps += 1
            total_steps += 1

            # Render
            if render:
                env.render()
                time.sleep(0.05)

            observations = next_observations
            done = all(dones.values()) or all(truncated.values())

        returns.append(episode_return)
        cooperative_rates.append(
            same_lane_steps / total_steps if total_steps > 0 else 0
        )
        collision_counts.append(
            sum(info.get("crashed", False) for info in infos.values())
        )

    return {
        "mean_return": np.mean(returns),
        "std_return": np.std(returns),
        "mean_cooperative_rate": np.mean(cooperative_rates),
        "collision_rate": np.mean(collision_counts) / num_episodes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Q-FAIR-MIX")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/hyperparameters.yaml",
        help="Path to config file",
    )

    args = parser.parse_args()

    train(args.config)
