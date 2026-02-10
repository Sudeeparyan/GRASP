"""
Training Script for ISDT

This implements the training loop as described in Section 3.4 and Section 4.2.

Training Configuration (Table 2):
- Total steps: 4M
- Rollout steps: 512
- Num envs: 16 (parallel environments)
- Epochs per update: 10
- PPO clip: 0.05
- Entropy coefficient: 0.01

The training uses the sequential Stackelberg mechanism where agents
make decisions in priority order, conditioning on previous agents' intentions.
"""

import os
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .config import ISDTConfig
from .models import ISDTModel, create_isdt_model
from .agent import ISDTAgent
from .ppo import ISDT_PPO
from .storage import MultiEnvRolloutBuffer
from .envs import HighwayMergingEnv, make_highway_merging_env


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train ISDT model")

    # Training parameters
    parser.add_argument(
        "--total-steps", type=int, default=4_000_000, help="Total training steps"
    )
    parser.add_argument(
        "--num-envs", type=int, default=16, help="Number of parallel environments"
    )
    parser.add_argument(
        "--rollout-steps", type=int, default=512, help="Steps per rollout"
    )
    parser.add_argument("--epochs", type=int, default=10, help="PPO epochs per update")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")

    # Environment
    parser.add_argument(
        "--num-agents", type=int, default=5, help="Number of CAV agents"
    )
    parser.add_argument("--num-hdvs", type=int, default=5, help="Number of HDVs")
    parser.add_argument(
        "--merging-level",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Traffic density level",
    )

    # Model
    parser.add_argument(
        "--embed-dim", type=int, default=128, help="Embedding dimension"
    )
    parser.add_argument(
        "--num-heads", type=int, default=4, help="Number of attention heads"
    )
    parser.add_argument(
        "--num-itb-layers", type=int, default=2, help="Number of ITB layers"
    )
    parser.add_argument(
        "--num-otb-layers", type=int, default=2, help="Number of OTB layers"
    )

    # PPO
    parser.add_argument(
        "--actor-lr", type=float, default=5e-4, help="Actor learning rate"
    )
    parser.add_argument(
        "--critic-lr", type=float, default=5e-4, help="Critic learning rate"
    )
    parser.add_argument(
        "--ppo-clip", type=float, default=0.05, help="PPO clip parameter"
    )
    parser.add_argument(
        "--entropy-coef", type=float, default=0.01, help="Entropy coefficient"
    )
    parser.add_argument(
        "--value-coef", type=float, default=0.5, help="Value loss coefficient"
    )
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")

    # Logging and checkpointing
    parser.add_argument(
        "--log-dir", type=str, default="./logs", help="Logging directory"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--log-interval", type=int, default=10, help="Logging interval (updates)"
    )
    parser.add_argument(
        "--save-interval", type=int, default=100, help="Save interval (updates)"
    )
    parser.add_argument(
        "--eval-interval", type=int, default=50, help="Evaluation interval (updates)"
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device", type=str, default="auto", help="Device (cpu/cuda/auto)"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Resume from checkpoint"
    )

    return parser.parse_args()


def make_envs(args, num_envs: int) -> List[HighwayMergingEnv]:
    """Create multiple parallel environments."""
    envs = []
    for i in range(num_envs):
        env = make_highway_merging_env(
            num_cavs=args.num_agents,
            num_hdvs=args.num_hdvs,
            merging_level=args.merging_level,
            seed=args.seed + i,
        )
        envs.append(env)
    return envs


def collect_rollouts(
    envs: List[HighwayMergingEnv],
    agent: ISDTAgent,
    buffer: MultiEnvRolloutBuffer,
    rollout_steps: int,
    current_obs: List[Dict],
    device: torch.device,
) -> Tuple[List[Dict], Dict]:
    """
    Collect rollouts from multiple environments.

    This implements the sequential inference procedure where agents
    make decisions in priority order (Proposition 2).

    Returns:
        Updated observations and episode statistics
    """
    num_envs = len(envs)
    episode_rewards = []
    episode_lengths = []

    for step in range(rollout_steps):
        # Convert observations to tensors
        batch_global_states = []
        batch_observations = []

        for obs in current_obs:
            batch_global_states.append(obs["global_state"])
            batch_observations.append(obs["observations"])

        # Stack batch - shape: (num_envs, ...)
        global_states = np.array(batch_global_states, dtype=np.float32)
        observations = np.array(batch_observations, dtype=np.float32)

        # Get actions using sequential inference
        with torch.no_grad():
            # For each environment, run sequential inference
            all_steering = []
            all_acceleration = []
            all_log_probs = []
            all_role_log_probs = []
            all_latent_log_probs = []
            all_values = []
            all_roles = []
            all_c_steer = []
            all_c_accel = []

            for env_idx in range(num_envs):
                result = agent.act(global_states[env_idx], observations[env_idx])

                all_steering.append(result.steering)
                all_acceleration.append(result.acceleration)
                all_log_probs.append(result.log_probs)
                all_role_log_probs.append(result.role_log_probs)
                all_latent_log_probs.append(result.latent_log_probs)
                all_values.append(result.values)
                all_roles.append(result.roles)
                all_c_steer.append(result.c_steer)
                all_c_accel.append(result.c_accel)

        # Step all environments
        next_obs = []
        rewards = []
        dones = []

        for env_idx, env in enumerate(envs):
            # Combine steering and acceleration into action array
            actions = np.stack(
                [all_steering[env_idx], all_acceleration[env_idx]], axis=-1
            )
            actions = actions.reshape(
                -1
            )  # Flatten for env: [steer0, acc0, steer1, acc1, ...]
            obs, reward, terminated, truncated, info = env.step(actions)
            done = terminated or truncated

            next_obs.append(obs)
            rewards.append(reward)
            dones.append(done)

            if done:
                # Record episode stats
                if "episode_reward" in info:
                    episode_rewards.append(info["episode_reward"])
                if "episode_length" in info:
                    episode_lengths.append(info["episode_length"])

                # Reset environment
                obs, _ = env.reset()
                next_obs[env_idx] = obs

        # Stack arrays for batch storage
        batch_global_states = np.array(
            [current_obs[i]["global_state"] for i in range(num_envs)]
        )
        batch_observations = np.array(
            [current_obs[i]["observations"] for i in range(num_envs)]
        )
        batch_roles = np.array(all_roles)
        batch_c_steer = np.array(all_c_steer)
        batch_c_accel = np.array(all_c_accel)
        batch_log_probs = np.array(all_log_probs)
        batch_role_log_probs = np.array(all_role_log_probs)
        batch_latent_log_probs = np.array(all_latent_log_probs)
        batch_rewards = np.array(rewards)
        batch_values = np.array(all_values)
        batch_dones = np.array(dones)

        # Store transitions in buffer
        buffer.add(
            global_states=batch_global_states,
            observations=batch_observations,
            roles=batch_roles,
            c_steer=batch_c_steer,
            c_accel=batch_c_accel,
            log_probs=batch_log_probs,
            role_log_probs=batch_role_log_probs,
            latent_log_probs=batch_latent_log_probs,
            rewards=batch_rewards,
            values=batch_values,
            dones=batch_dones,
        )

        current_obs = next_obs

    # Compute returns and advantages
    # Get value estimates for last observation
    with torch.no_grad():
        final_values = []
        for env_idx in range(num_envs):
            result = agent.act(
                current_obs[env_idx]["global_state"],
                current_obs[env_idx]["observations"],
            )
            final_values.append(result.values)

    buffer.compute_returns_and_advantages(
        last_values=np.array(final_values),
        last_dones=np.array([False] * num_envs),
    )

    stats = {"episode_rewards": episode_rewards, "episode_lengths": episode_lengths}

    return current_obs, stats


def train(args):
    """Main training function."""
    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create config
    config = ISDTConfig(
        num_agents=args.num_agents,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_itb_layers=args.num_itb_layers,
        num_otb_layers=args.num_otb_layers,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        ppo_clip=args.ppo_clip,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        rollout_steps=args.rollout_steps,
        ppo_epochs=args.epochs,
        mini_batch_size=args.batch_size,
        max_hdvs=args.num_hdvs,
        merging_level=args.merging_level,
    )

    # Create environments
    print(f"Creating {args.num_envs} environments...")
    envs = make_envs(args, args.num_envs)

    # Get observation dimensions from environment
    obs_dim = envs[0].obs_dim * 5  # Self + 4 neighbors
    global_state_dim = envs[0].global_state_dim

    # Update config
    config.obs_dim = obs_dim
    config.global_state_dim = global_state_dim

    # Create model
    print("Creating ISDT model...")
    model = create_isdt_model(config)

    # Create agent and PPO trainer
    agent = ISDTAgent(model, config, device)
    ppo = ISDT_PPO(
        model=model,
        actor_lr=config.actor_lr,
        critic_lr=config.critic_lr,
        ppo_epochs=config.ppo_epochs,
        ppo_clip=config.ppo_clip,
        entropy_coef=config.entropy_coef,
        value_coef=config.value_coef,
        max_grad_norm=config.max_grad_norm,
        optim_eps=config.optim_eps,
        device=device,
    )

    # Load checkpoint if resuming
    start_update = 0
    total_steps_done = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        ppo.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        ppo.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        start_update = checkpoint["update"]
        total_steps_done = checkpoint["total_steps"]
        print(f"Resumed from update {start_update}")

    # Create storage buffer
    buffer = MultiEnvRolloutBuffer(
        buffer_size=args.rollout_steps,
        num_envs=args.num_envs,
        num_agents=args.num_agents,
        obs_dim=obs_dim,
        global_state_dim=global_state_dim,
        latent_dim=config.latent_dim,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )

    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir) / f"isdt_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Initialize observations
    current_obs = [env.reset()[0] for env in envs]

    # Calculate number of updates
    steps_per_update = args.num_envs * args.rollout_steps
    num_updates = args.total_steps // steps_per_update

    print(f"\n{'='*60}")
    print(f"Training ISDT")
    print(f"{'='*60}")
    print(f"Total steps: {args.total_steps:,}")
    print(f"Steps per update: {steps_per_update:,}")
    print(f"Number of updates: {num_updates:,}")
    print(f"{'='*60}\n")

    # Training loop
    all_episode_rewards = []
    update_times = []

    for update in range(start_update, num_updates):
        update_start = time.time()

        # Collect rollouts
        current_obs, rollout_stats = collect_rollouts(
            envs, agent, buffer, args.rollout_steps, current_obs, device
        )

        # Update policy
        ppo_stats = ppo.update(buffer, args.epochs)

        buffer.reset()

        # Track stats
        total_steps_done += steps_per_update
        update_time = time.time() - update_start
        update_times.append(update_time)

        if rollout_stats["episode_rewards"]:
            all_episode_rewards.extend(rollout_stats["episode_rewards"])

        # Logging
        if (update + 1) % args.log_interval == 0:
            fps = steps_per_update / update_time

            # Average stats over recent episodes
            recent_rewards = all_episode_rewards[-100:] if all_episode_rewards else [0]
            avg_reward = np.mean(recent_rewards)

            print(
                f"Update {update + 1}/{num_updates} | "
                f"Steps: {total_steps_done:,} | "
                f"FPS: {fps:.0f} | "
                f"Avg Reward: {avg_reward:.2f} | "
                f"Policy Loss: {ppo_stats['policy_loss']:.4f} | "
                f"Value Loss: {ppo_stats['value_loss']:.4f}"
            )

            # TensorBoard logging
            writer.add_scalar("train/reward", avg_reward, total_steps_done)
            writer.add_scalar(
                "train/policy_loss", ppo_stats["policy_loss"], total_steps_done
            )
            writer.add_scalar(
                "train/value_loss", ppo_stats["value_loss"], total_steps_done
            )
            writer.add_scalar("train/entropy", ppo_stats["entropy"], total_steps_done)
            writer.add_scalar("train/fps", fps, total_steps_done)

        # Save checkpoint
        if (update + 1) % args.save_interval == 0:
            checkpoint_path = checkpoint_dir / f"isdt_update_{update + 1}.pt"
            torch.save(
                {
                    "update": update + 1,
                    "total_steps": total_steps_done,
                    "model_state_dict": model.state_dict(),
                    "actor_optimizer_state_dict": ppo.actor_optimizer.state_dict(),
                    "critic_optimizer_state_dict": ppo.critic_optimizer.state_dict(),
                    "config": config,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint: {checkpoint_path}")

        # Evaluation
        if (update + 1) % args.eval_interval == 0:
            eval_reward = evaluate(agent, config, device, num_episodes=10)
            print(f"Evaluation reward: {eval_reward:.2f}")
            writer.add_scalar("eval/reward", eval_reward, total_steps_done)

    # Save final model
    final_path = checkpoint_dir / "isdt_final.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": config}, final_path)
    print(f"\nTraining complete! Final model saved to {final_path}")

    # Cleanup
    writer.close()
    for env in envs:
        env.close()


def evaluate(
    agent: ISDTAgent, config: ISDTConfig, device: torch.device, num_episodes: int = 10
) -> float:
    """Evaluate agent performance."""
    env = make_highway_merging_env(
        num_cavs=config.num_agents,
        num_hdvs=config.max_hdvs,
        merging_level=config.merging_level,
    )

    episode_rewards = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            # Get actions (deterministic for evaluation)
            result = agent.act(
                obs["global_state"], obs["observations"], deterministic=True
            )

            # Combine steering and acceleration into action array
            actions = np.stack([result.steering, result.acceleration], axis=-1)
            actions = actions.reshape(-1)

            obs, rewards, terminated, truncated, _ = env.step(actions)
            episode_reward += rewards.sum() if hasattr(rewards, "sum") else rewards
            done = terminated or truncated

        episode_rewards.append(episode_reward)

    env.close()
    return np.mean(episode_rewards)


if __name__ == "__main__":
    args = parse_args()
    train(args)
