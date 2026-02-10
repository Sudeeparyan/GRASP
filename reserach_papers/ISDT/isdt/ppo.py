"""
Proximal Policy Optimization (PPO) for ISDT - Section 3.4

Implements the hybrid PPO loss function that handles mixed discrete/continuous spaces:
- Policy loss with clipped surrogate objective (Equation 14)
- Value loss with clipped value objective (Equation 15)

Key adaptations for ISDT:
1. Probability ratio computed from joint (role, latent) distribution
2. Entropy is sum of discrete (role) and continuous (latent) entropies
3. Support for intention-aware conditioning through OTB

Reference: Schulman et al., 2017 - Proximal Policy Optimization Algorithms
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from typing import Dict, Optional, Tuple
import numpy as np

from .storage import RolloutBuffer, MultiEnvRolloutBuffer, RolloutBatchSamples
from .models import ISDTModel


class ISDT_PPO:
    """
    PPO trainer for ISDT with hybrid discrete-continuous policy.

    Implements the training paradigm from Section 3.4:
    - Clipped surrogate objective for policy (Equation 14)
    - Clipped value loss (Equation 15)
    - Joint probability ratio over (role, latent)
    - Combined entropy bonus

    The trainer supports both the hybrid policy structure and the
    intention-aware Stackelberg conditioning mechanism.
    """

    def __init__(
        self,
        model: ISDTModel,
        actor_lr: float = 5e-4,
        critic_lr: float = 5e-4,
        ppo_epochs: int = 5,
        ppo_clip: float = 0.05,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        optim_eps: float = 1e-5,
        use_clipped_value_loss: bool = True,
        normalize_advantage: bool = True,
        device: str = "cpu",
    ):
        """
        Initialize PPO trainer.

        Args:
            model: ISDT model to train
            actor_lr: Learning rate for actor (policy) - Table 2
            critic_lr: Learning rate for critic (value) - Table 2
            ppo_epochs: Number of PPO epochs per update - Table 2 (5)
            ppo_clip: PPO clipping parameter ε - Table 2 (0.05)
            entropy_coef: Entropy coefficient η - Table 2 (0.01)
            value_coef: Value loss coefficient
            max_grad_norm: Maximum gradient norm - Table 2 (0.5)
            optim_eps: Optimizer epsilon - Table 2 (1e-5)
            use_clipped_value_loss: Use clipped value loss (Equation 15)
            normalize_advantage: Normalize advantages before update
            device: Training device
        """
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

        # PPO hyperparameters from Table 2
        self.ppo_epochs = ppo_epochs
        self.ppo_clip = ppo_clip
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.normalize_advantage = normalize_advantage

        # Optimizers (Adam as specified in Table 2)
        # Separate optimizers for actor and critic as is common practice
        self.actor_optimizer = optim.Adam(
            list(model.itb.parameters())
            + list(model.otb.parameters())
            + list(model.role_head.parameters())
            + list(model.latent_head.parameters()),
            lr=actor_lr,
            eps=optim_eps,
        )

        self.critic_optimizer = optim.Adam(
            list(model.critic_head.parameters()), lr=critic_lr, eps=optim_eps
        )

        # Or combined optimizer (alternative approach)
        self.combined_optimizer = optim.Adam(
            model.parameters(), lr=actor_lr, eps=optim_eps
        )

        # Training statistics
        self.training_stats = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }

    def compute_policy_loss(
        self,
        batch: RolloutBatchSamples,
        new_log_probs: torch.Tensor,
        entropy: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute PPO policy loss (Equation 14).

        L(θ,ω,ζ) = E[min(r * A, clip(r, 1±ε) * A) + η * S(π)]

        where:
        - r = π_new(d,c|s) / π_old(d,c|s) is the probability ratio
        - A is the advantage estimate
        - S is the entropy (sum of role and latent entropies)
        - η is the entropy coefficient

        Args:
            batch: Batch of samples from rollout buffer
            new_log_probs: Log probabilities under current policy
            entropy: Entropy of current policy

        Returns:
            Tuple of (loss, info_dict)
        """
        # Probability ratio (Equation 14)
        # r^i = π_new(d^i, c^i | ...) / π_old(d^i, c^i | ...)
        # In log space: log(r) = log_prob_new - log_prob_old
        log_ratio = new_log_probs - batch.old_log_probs
        ratio = torch.exp(log_ratio)

        # Advantages (already computed via GAE)
        advantages = batch.advantages

        # Optional: normalize advantages
        if self.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Clipped surrogate objective
        # min(r * A, clip(r, 1-ε, 1+ε) * A)
        surrogate1 = ratio * advantages
        surrogate2 = (
            torch.clamp(ratio, 1.0 - self.ppo_clip, 1.0 + self.ppo_clip) * advantages
        )

        # Take minimum (pessimistic bound)
        policy_loss = -torch.min(surrogate1, surrogate2)

        # Add entropy bonus
        # S(π) = H(π_role) + H(π_latent)
        entropy_bonus = self.entropy_coef * entropy

        # Total actor loss (negative because we maximize)
        total_policy_loss = (policy_loss - entropy_bonus).mean()

        # Compute diagnostics
        with torch.no_grad():
            # Approximate KL divergence
            approx_kl = ((ratio - 1) - log_ratio).mean().item()

            # Clip fraction (how often the ratio was clipped)
            clip_fraction = (
                ((ratio < 1.0 - self.ppo_clip) | (ratio > 1.0 + self.ppo_clip))
                .float()
                .mean()
                .item()
            )

        info = {
            "policy_loss": policy_loss.mean().item(),
            "entropy": entropy.mean().item(),
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "ratio_mean": ratio.mean().item(),
            "ratio_std": ratio.std().item(),
        }

        return total_policy_loss, info

    def compute_value_loss(
        self, batch: RolloutBatchSamples, new_values: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute PPO value loss (Equation 15).

        L(θ,φ) = E[max((V - R)², (clip(V, V_old ± ε) - R)²)]

        Uses clipped value loss to prevent large value updates.

        Args:
            batch: Batch of samples from rollout buffer
            new_values: Value estimates under current network

        Returns:
            Tuple of (loss, info_dict)
        """
        returns = batch.returns
        old_values = batch.values

        if self.use_clipped_value_loss:
            # Clipped value loss (Equation 15)
            value_pred_clipped = old_values + torch.clamp(
                new_values - old_values, -self.ppo_clip, self.ppo_clip
            )

            value_loss1 = (new_values - returns) ** 2
            value_loss2 = (value_pred_clipped - returns) ** 2

            value_loss = 0.5 * torch.max(value_loss1, value_loss2).mean()
        else:
            # Standard MSE loss
            value_loss = 0.5 * ((new_values - returns) ** 2).mean()

        info = {
            "value_loss": value_loss.item(),
            "value_mean": new_values.mean().item(),
            "return_mean": returns.mean().item(),
        }

        return value_loss, info

    def update(self, buffer: RolloutBuffer, batch_size: Optional[int] = None) -> Dict:
        """
        Perform PPO update using data from buffer.

        As noted in Section 3.4:
        "entire joint action sequences are stored in a replay buffer,
        enabling efficient, parallelized updates"

        Args:
            buffer: Rollout buffer with collected trajectories
            batch_size: Batch size for mini-batch updates

        Returns:
            Dictionary with training statistics
        """
        # Use full batch if not specified
        if batch_size is None:
            batch_size = buffer.size()

        all_stats = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }

        # Multiple PPO epochs (Table 2: 5 epochs)
        for epoch in range(self.ppo_epochs):
            # Iterate over mini-batches
            for batch in buffer.flatten_and_get_samples(batch_size):
                # Move batch to device
                batch = self._batch_to_device(batch)

                # Evaluate current policy on batch
                new_log_probs, entropy, new_values = self.model.evaluate_actions(
                    batch.global_states,
                    batch.observations,
                    batch.roles,
                    batch.c_steer,
                    batch.c_accel,
                    batch.predecessor_roles,
                    batch.predecessor_latents,
                )

                # Compute losses
                policy_loss, policy_info = self.compute_policy_loss(
                    batch, new_log_probs, entropy
                )
                value_loss, value_info = self.compute_value_loss(batch, new_values)

                # Combined loss
                total_loss = policy_loss + self.value_coef * value_loss

                # Update
                self.combined_optimizer.zero_grad()
                total_loss.backward()

                # Gradient clipping (Table 2: max_grad_norm = 0.5)
                clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.combined_optimizer.step()

                # Record statistics
                all_stats["policy_loss"].append(policy_info["policy_loss"])
                all_stats["value_loss"].append(value_info["value_loss"])
                all_stats["entropy"].append(policy_info["entropy"])
                all_stats["approx_kl"].append(policy_info["approx_kl"])
                all_stats["clip_fraction"].append(policy_info["clip_fraction"])

        # Average statistics
        final_stats = {k: np.mean(v) for k, v in all_stats.items()}

        # Store for logging
        for key in self.training_stats:
            self.training_stats[key].append(final_stats[key])

        return final_stats

    def update_multi_env(
        self, buffer: MultiEnvRolloutBuffer, batch_size: int = 256
    ) -> Dict:
        """
        Update using multi-environment buffer.

        Flattens data across environments and time for efficient batch processing.
        """
        all_stats = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }

        for epoch in range(self.ppo_epochs):
            for batch in buffer.flatten_and_get_samples(
                batch_size, normalize_advantage=self.normalize_advantage
            ):
                batch = self._batch_to_device(batch)

                new_log_probs, entropy, new_values = self.model.evaluate_actions(
                    batch.global_states,
                    batch.observations,
                    batch.roles,
                    batch.c_steer,
                    batch.c_accel,
                    batch.predecessor_roles,
                    batch.predecessor_latents,
                )

                policy_loss, policy_info = self.compute_policy_loss(
                    batch, new_log_probs, entropy
                )
                value_loss, value_info = self.compute_value_loss(batch, new_values)

                total_loss = policy_loss + self.value_coef * value_loss

                self.combined_optimizer.zero_grad()
                total_loss.backward()
                clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.combined_optimizer.step()

                all_stats["policy_loss"].append(policy_info["policy_loss"])
                all_stats["value_loss"].append(value_info["value_loss"])
                all_stats["entropy"].append(policy_info["entropy"])
                all_stats["approx_kl"].append(policy_info["approx_kl"])
                all_stats["clip_fraction"].append(policy_info["clip_fraction"])

        return {k: np.mean(v) for k, v in all_stats.items()}

    def _batch_to_device(self, batch: RolloutBatchSamples) -> RolloutBatchSamples:
        """Move batch tensors to training device."""
        return RolloutBatchSamples(
            global_states=batch.global_states.to(self.device),
            observations=batch.observations.to(self.device),
            roles=batch.roles.to(self.device),
            c_steer=batch.c_steer.to(self.device),
            c_accel=batch.c_accel.to(self.device),
            old_log_probs=batch.old_log_probs.to(self.device),
            old_role_log_probs=batch.old_role_log_probs.to(self.device),
            old_latent_log_probs=batch.old_latent_log_probs.to(self.device),
            advantages=batch.advantages.to(self.device),
            returns=batch.returns.to(self.device),
            values=batch.values.to(self.device),
            predecessor_roles=batch.predecessor_roles.to(self.device),
            predecessor_latents=batch.predecessor_latents.to(self.device),
        )

    def save(self, path: str):
        """Save model and optimizer states."""
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.combined_optimizer.state_dict(),
                "training_stats": self.training_stats,
            },
            path,
        )

    def load(self, path: str):
        """Load model and optimizer states."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.combined_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.training_stats = checkpoint.get("training_stats", self.training_stats)


class PPOScheduler:
    """
    Learning rate and entropy coefficient scheduler for PPO.

    Implements linear decay as commonly used in PPO training.
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        initial_lr: float,
        total_steps: int,
        min_lr: float = 1e-6,
        entropy_coef_initial: float = 0.01,
        entropy_coef_final: float = 0.001,
    ):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.total_steps = total_steps
        self.entropy_coef_initial = entropy_coef_initial
        self.entropy_coef_final = entropy_coef_final
        self.current_step = 0

    def step(self):
        """Update learning rate and return current entropy coefficient."""
        self.current_step += 1

        # Linear decay
        progress = min(self.current_step / self.total_steps, 1.0)

        # Learning rate decay
        new_lr = self.initial_lr * (1 - progress) + self.min_lr * progress
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = new_lr

        # Entropy coefficient decay
        entropy_coef = (
            self.entropy_coef_initial * (1 - progress)
            + self.entropy_coef_final * progress
        )

        return entropy_coef

    def get_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]["lr"]


if __name__ == "__main__":
    # Test PPO implementation
    from .config import ISDTConfig, get_debug_config
    from .models.isdt_model import create_isdt_model

    print("PPO Implementation Test")
    print("=" * 60)

    # Use debug config for faster testing
    config = get_debug_config()
    model = create_isdt_model(config)

    # Initialize PPO
    ppo = ISDT_PPO(
        model=model,
        actor_lr=config.actor_lr,
        critic_lr=config.critic_lr,
        ppo_epochs=config.ppo_epochs,
        ppo_clip=config.ppo_clip,
        entropy_coef=config.entropy_coef,
        max_grad_norm=config.max_grad_norm,
        device="cpu",
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create test buffer
    buffer = RolloutBuffer(
        buffer_size=100,
        num_agents=config.num_agents,
        global_state_dim=config.global_state_dim,
        obs_dim=config.obs_dim,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )

    # Fill buffer with dummy data
    print("\nFilling buffer with test data...")
    for i in range(100):
        buffer.add(
            global_state=np.random.randn(config.global_state_dim).astype(np.float32),
            observations=np.random.randn(config.num_agents, config.obs_dim).astype(
                np.float32
            ),
            roles=np.random.randint(0, 9, size=(config.num_agents,)),
            c_steer=np.random.rand(config.num_agents).astype(np.float32),
            c_accel=np.random.rand(config.num_agents).astype(np.float32),
            log_probs=np.random.randn(config.num_agents).astype(np.float32),
            role_log_probs=np.random.randn(config.num_agents).astype(np.float32),
            latent_log_probs=np.random.randn(config.num_agents).astype(np.float32),
            rewards=np.random.randn(config.num_agents).astype(np.float32),
            values=np.random.randn(config.num_agents).astype(np.float32),
            done=i == 99,
        )

    # Compute returns
    last_values = np.random.randn(config.num_agents).astype(np.float32)
    buffer.compute_returns_and_advantages(last_values, last_done=True)

    # Run update
    print("\nRunning PPO update...")
    stats = ppo.update(buffer, batch_size=32)

    print("\nTraining Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.6f}")

    print("\nPPO update completed successfully!")
