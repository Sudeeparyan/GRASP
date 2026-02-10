"""
MAPPO and Baseline Agent Implementations
Based on Section 3.2.2 (MAPPO Algorithm) and Section 4.2 (Baseline Comparisons)

Agents:
1. MAPPOAgent - Distribution-based MAPPO (main algorithm)
2. DistributionPPOAgent - Distribution-based PPO (baseline)
3. ValuePPOAgent - Value-based PPO (baseline)

Key features:
- Centralized training, decentralized execution (MAPPO)
- PPO clipped objective (Eq 5)
- GAE advantage estimation
- Distribution-based action mapping (Eq 3, 4)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from collections import deque
import os

from networks import (
    DistributionActor,
    ValueActor,
    Critic,
    LocalCritic,
    create_mappo_networks,
    create_dist_ppo_networks,
    create_value_ppo_networks,
)
from config import Config, MAPPOConfig, get_config


class RolloutBuffer:
    """
    Buffer to store rollout data for PPO updates

    Stores trajectories: (obs, action, reward, done, value, log_prob)
    Computes advantages using GAE (Generalized Advantage Estimation)
    """

    def __init__(
        self,
        buffer_size: int,
        obs_dim: int,
        action_dim: int,
        global_state_dim: Optional[int] = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        """
        Initialize rollout buffer

        Args:
            buffer_size: Maximum buffer size
            obs_dim: Observation dimension
            action_dim: Action dimension
            global_state_dim: Global state dimension (for MAPPO)
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            device: Compute device
        """
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_state_dim = global_state_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device

        self.reset()

    def reset(self):
        """Reset buffer"""
        self.observations = []
        self.global_states = []  # For MAPPO
        self.actions = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.log_probs = []

        self.advantages = None
        self.returns = None
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
        global_state: Optional[np.ndarray] = None,
    ):
        """Add a transition to buffer"""
        self.observations.append(obs.copy())
        self.actions.append(action.copy())
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
        self.log_probs.append(log_prob)

        if global_state is not None:
            self.global_states.append(global_state.copy())

        self.ptr += 1

    def compute_returns_and_advantages(self, last_value: float):
        """
        Compute returns and advantages using GAE

        GAE formula:
        A_t = δ_t + (γλ)δ_{t+1} + ... + (γλ)^{T-t+1}δ_{T-1}
        where δ_t = r_t + γV(s_{t+1}) - V(s_t)

        Args:
            last_value: Value of the last state
        """
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        dones = np.array(self.dones + [False])

        # GAE computation
        advantages = np.zeros_like(rewards)
        last_gae = 0

        for t in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - dones[t + 1]
            delta = (
                rewards[t] + self.gamma * values[t + 1] * next_non_terminal - values[t]
            )
            advantages[t] = last_gae = (
                delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            )

        # Returns = advantages + values
        returns = advantages + values[:-1]

        self.advantages = advantages
        self.returns = returns

    def get_batches(self, batch_size: int) -> List[Dict]:
        """
        Get minibatches for PPO update

        Args:
            batch_size: Minibatch size

        Returns:
            List of batch dictionaries
        """
        n_samples = len(self.observations)
        indices = np.random.permutation(n_samples)

        batches = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_indices = indices[start:end]

            batch = {
                "obs": torch.FloatTensor(
                    np.array([self.observations[i] for i in batch_indices])
                ).to(self.device),
                "actions": torch.FloatTensor(
                    np.array([self.actions[i] for i in batch_indices])
                ).to(self.device),
                "log_probs": torch.FloatTensor(
                    np.array([self.log_probs[i] for i in batch_indices])
                )
                .to(self.device)
                .unsqueeze(-1),
                "advantages": torch.FloatTensor(self.advantages[batch_indices])
                .to(self.device)
                .unsqueeze(-1),
                "returns": torch.FloatTensor(self.returns[batch_indices])
                .to(self.device)
                .unsqueeze(-1),
            }

            if self.global_states:
                batch["global_states"] = torch.FloatTensor(
                    np.array([self.global_states[i] for i in batch_indices])
                ).to(self.device)

            batches.append(batch)

        return batches

    def __len__(self):
        return len(self.observations)


class MAPPOAgent:
    """
    Multi-Agent Proximal Policy Optimization (MAPPO) Agent

    Based on Section 3.2.2:
    - Centralized Training: Critic sees global state
    - Decentralized Execution: Actor uses local observation

    Key equations:
    - Eq 5: PPO clipped objective
    - Eq 7: Critic loss
    - Eq 8: Target value
    - Eq 9: Policy gradient
    """

    def __init__(
        self,
        obs_dim: int,
        global_state_dim: int,
        action_dim: int,
        config: Optional[Config] = None,
        device: str = "cpu",
    ):
        """
        Initialize MAPPO agent

        Args:
            obs_dim: Local observation dimension
            global_state_dim: Global state dimension
            action_dim: Action dimension
            config: Configuration object
            device: Compute device
        """
        self.config = config if config else get_config()
        self.device = device
        self.obs_dim = obs_dim
        self.global_state_dim = global_state_dim
        self.action_dim = action_dim

        # MAPPO hyperparameters
        mappo_config = self.config.mappo
        self.clip_epsilon = mappo_config.clip_epsilon
        self.gamma = mappo_config.gamma
        self.gae_lambda = mappo_config.gae_lambda
        self.ppo_epochs = mappo_config.ppo_epochs
        self.mini_batch_size = mappo_config.mini_batch_size
        self.entropy_coef = mappo_config.entropy_coef
        self.value_loss_coef = mappo_config.value_loss_coef
        self.max_grad_norm = mappo_config.max_grad_norm

        # Create networks (Section 3.2.2)
        self.actor, self.critic = create_mappo_networks(
            obs_dim, global_state_dim, action_dim, self.config.network
        )
        self.actor.to(device)
        self.critic.to(device)

        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=mappo_config.actor_lr
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=mappo_config.critic_lr
        )

        # Rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=self.config.training.max_steps_per_episode,
            obs_dim=obs_dim,
            action_dim=action_dim,
            global_state_dim=global_state_dim,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            device=device,
        )

        # Training stats
        self.training_stats = {
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
            "approx_kl": [],
        }

    def select_action(
        self, obs: np.ndarray, global_state: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        Select action using the actor network

        Decentralized execution: Actor only uses local observation

        Args:
            obs: Local observation
            global_state: Global state (for value estimation)
            deterministic: If True, select mean action

        Returns:
            Tuple of (action, value, log_prob)
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)

            # Get action from actor (decentralized - uses local obs)
            action, log_prob = self.actor.get_action(obs_tensor, deterministic)

            # Get value from critic (centralized - uses global state)
            value = self.critic(state_tensor)

            action = action.cpu().numpy().squeeze(0)
            value = value.cpu().numpy().item()
            log_prob = log_prob.cpu().numpy().item()

        return action, value, log_prob

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
        global_state: np.ndarray,
    ):
        """Store transition in buffer"""
        self.buffer.add(obs, action, reward, done, value, log_prob, global_state)

    def compute_advantages(self, last_obs: np.ndarray, last_global_state: np.ndarray):
        """Compute advantages for stored transitions"""
        with torch.no_grad():
            state_tensor = (
                torch.FloatTensor(last_global_state).unsqueeze(0).to(self.device)
            )
            last_value = self.critic(state_tensor).cpu().numpy().item()

        self.buffer.compute_returns_and_advantages(last_value)

    def update(self) -> Dict[str, float]:
        """
        Perform PPO update

        Implements:
        - Eq 5: Clipped policy objective
        - Eq 7: Critic loss

        Returns:
            Dictionary of training statistics
        """
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        total_approx_kl = 0
        n_updates = 0

        # Normalize advantages
        advantages = self.buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.buffer.advantages = advantages

        for _ in range(self.ppo_epochs):
            batches = self.buffer.get_batches(self.mini_batch_size)

            for batch in batches:
                obs = batch["obs"]
                global_states = batch["global_states"]
                actions = batch["actions"]
                old_log_probs = batch["log_probs"]
                advantages_batch = batch["advantages"]
                returns = batch["returns"]

                # Evaluate actions with current policy
                new_log_probs, entropy = self.actor.evaluate_actions(obs, actions)

                # Compute ratio (Eq 5)
                ratio = torch.exp(new_log_probs - old_log_probs)

                # Clipped surrogate objective (Eq 5)
                surr1 = ratio * advantages_batch
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * advantages_batch
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                # Entropy bonus for exploration
                entropy_loss = -entropy.mean()

                # Total policy loss
                policy_loss = actor_loss + self.entropy_coef * entropy_loss

                # Update actor
                self.actor_optimizer.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                # Critic loss (Eq 7)
                values = self.critic(global_states)
                critic_loss = self.value_loss_coef * F.mse_loss(values, returns)

                # Update critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                # Compute approximate KL divergence for early stopping
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                total_approx_kl += approx_kl.item()
                n_updates += 1

        # Reset buffer
        self.buffer.reset()

        stats = {
            "actor_loss": total_actor_loss / n_updates,
            "critic_loss": total_critic_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "approx_kl": total_approx_kl / n_updates,
        }

        for key, value in stats.items():
            self.training_stats[key].append(value)

        return stats

    def save(self, path: str):
        """Save agent to file"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
                "config": self.config,
            },
            path,
        )

    def load(self, path: str):
        """Load agent from file"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])


class DistributionPPOAgent:
    """
    Distribution-based PPO Agent (Baseline)

    Based on Section 4.2:
    - Uses distribution-based action selection (same as MAPPO actor)
    - Critic uses LOCAL observations only (not global state)

    This is the baseline to compare MAPPO's centralized critic advantage
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: Optional[Config] = None,
        device: str = "cpu",
    ):
        """
        Initialize Distribution PPO agent

        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            config: Configuration object
            device: Compute device
        """
        self.config = config if config else get_config()
        self.device = device
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # PPO hyperparameters
        mappo_config = self.config.mappo
        self.clip_epsilon = mappo_config.clip_epsilon
        self.gamma = mappo_config.gamma
        self.gae_lambda = mappo_config.gae_lambda
        self.ppo_epochs = mappo_config.ppo_epochs
        self.mini_batch_size = mappo_config.mini_batch_size
        self.entropy_coef = mappo_config.entropy_coef
        self.value_loss_coef = mappo_config.value_loss_coef
        self.max_grad_norm = mappo_config.max_grad_norm

        # Create networks (distribution-based actor, local critic)
        self.actor, self.critic = create_dist_ppo_networks(
            obs_dim, action_dim, self.config.network
        )
        self.actor.to(device)
        self.critic.to(device)

        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=mappo_config.actor_lr
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=mappo_config.critic_lr
        )

        # Rollout buffer (no global state)
        self.buffer = RolloutBuffer(
            buffer_size=self.config.training.max_steps_per_episode,
            obs_dim=obs_dim,
            action_dim=action_dim,
            global_state_dim=None,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            device=device,
        )

        self.training_stats = {
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
            "approx_kl": [],
        }

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        Select action using local observation only

        Args:
            obs: Local observation
            deterministic: If True, select mean action

        Returns:
            Tuple of (action, value, log_prob)
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

            action, log_prob = self.actor.get_action(obs_tensor, deterministic)
            value = self.critic(obs_tensor)

            action = action.cpu().numpy().squeeze(0)
            value = value.cpu().numpy().item()
            log_prob = log_prob.cpu().numpy().item()

        return action, value, log_prob

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
    ):
        """Store transition in buffer"""
        self.buffer.add(obs, action, reward, done, value, log_prob)

    def compute_advantages(self, last_obs: np.ndarray):
        """Compute advantages for stored transitions"""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(last_obs).unsqueeze(0).to(self.device)
            last_value = self.critic(obs_tensor).cpu().numpy().item()

        self.buffer.compute_returns_and_advantages(last_value)

    def update(self) -> Dict[str, float]:
        """Perform PPO update"""
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        total_approx_kl = 0
        n_updates = 0

        # Normalize advantages
        advantages = self.buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.buffer.advantages = advantages

        for _ in range(self.ppo_epochs):
            batches = self.buffer.get_batches(self.mini_batch_size)

            for batch in batches:
                obs = batch["obs"]
                actions = batch["actions"]
                old_log_probs = batch["log_probs"]
                advantages_batch = batch["advantages"]
                returns = batch["returns"]

                # Evaluate actions
                new_log_probs, entropy = self.actor.evaluate_actions(obs, actions)

                # PPO clipped objective
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages_batch
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * advantages_batch
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                entropy_loss = -entropy.mean()
                policy_loss = actor_loss + self.entropy_coef * entropy_loss

                self.actor_optimizer.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                # Critic loss (local observations only)
                values = self.critic(obs)
                critic_loss = self.value_loss_coef * F.mse_loss(values, returns)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                total_approx_kl += approx_kl.item()
                n_updates += 1

        self.buffer.reset()

        stats = {
            "actor_loss": total_actor_loss / n_updates,
            "critic_loss": total_critic_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "approx_kl": total_approx_kl / n_updates,
        }

        for key, value in stats.items():
            self.training_stats[key].append(value)

        return stats

    def save(self, path: str):
        """Save agent"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str):
        """Load agent"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])


class ValuePPOAgent:
    """
    Value-based PPO Agent (Baseline)

    Based on Section 4.2:
    - Directly outputs action values (not distribution)
    - May lead to more abrupt action changes
    - Less robust to uncertainties
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: Optional[Config] = None,
        device: str = "cpu",
    ):
        """
        Initialize Value PPO agent

        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension
            config: Configuration object
            device: Compute device
        """
        self.config = config if config else get_config()
        self.device = device
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # PPO hyperparameters
        mappo_config = self.config.mappo
        self.clip_epsilon = mappo_config.clip_epsilon
        self.gamma = mappo_config.gamma
        self.gae_lambda = mappo_config.gae_lambda
        self.ppo_epochs = mappo_config.ppo_epochs
        self.mini_batch_size = mappo_config.mini_batch_size
        self.entropy_coef = mappo_config.entropy_coef
        self.value_loss_coef = mappo_config.value_loss_coef
        self.max_grad_norm = mappo_config.max_grad_norm

        # Create networks (value-based actor, local critic)
        self.actor, self.critic = create_value_ppo_networks(
            obs_dim, action_dim, self.config.network
        )
        self.actor.to(device)
        self.critic.to(device)

        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=mappo_config.actor_lr
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=mappo_config.critic_lr
        )

        # Rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=self.config.training.max_steps_per_episode,
            obs_dim=obs_dim,
            action_dim=action_dim,
            global_state_dim=None,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            device=device,
        )

        self.training_stats = {
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
            "approx_kl": [],
        }

    def select_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """Select action using local observation"""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

            action, log_prob = self.actor.get_action(obs_tensor, deterministic)
            value = self.critic(obs_tensor)

            action = action.cpu().numpy().squeeze(0)
            value = value.cpu().numpy().item()
            log_prob = log_prob.cpu().numpy().item()

        return action, value, log_prob

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
    ):
        """Store transition in buffer"""
        self.buffer.add(obs, action, reward, done, value, log_prob)

    def compute_advantages(self, last_obs: np.ndarray):
        """Compute advantages"""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(last_obs).unsqueeze(0).to(self.device)
            last_value = self.critic(obs_tensor).cpu().numpy().item()

        self.buffer.compute_returns_and_advantages(last_value)

    def update(self) -> Dict[str, float]:
        """Perform PPO update"""
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        total_approx_kl = 0
        n_updates = 0

        # Normalize advantages
        advantages = self.buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.buffer.advantages = advantages

        for _ in range(self.ppo_epochs):
            batches = self.buffer.get_batches(self.mini_batch_size)

            for batch in batches:
                obs = batch["obs"]
                actions = batch["actions"]
                old_log_probs = batch["log_probs"]
                advantages_batch = batch["advantages"]
                returns = batch["returns"]

                # Evaluate actions
                new_log_probs, entropy = self.actor.evaluate_actions(obs, actions)

                # PPO clipped objective
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages_batch
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * advantages_batch
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                entropy_loss = -entropy.mean()
                policy_loss = actor_loss + self.entropy_coef * entropy_loss

                self.actor_optimizer.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                # Critic loss
                values = self.critic(obs)
                critic_loss = self.value_loss_coef * F.mse_loss(values, returns)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                total_approx_kl += approx_kl.item()
                n_updates += 1

        self.buffer.reset()

        stats = {
            "actor_loss": total_actor_loss / n_updates,
            "critic_loss": total_critic_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "approx_kl": total_approx_kl / n_updates,
        }

        for key, value in stats.items():
            self.training_stats[key].append(value)

        return stats

    def save(self, path: str):
        """Save agent"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str):
        """Load agent"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])


# Add missing import
import torch.nn.functional as F


def create_agent(
    agent_type: str,
    obs_dim: int,
    action_dim: int,
    global_state_dim: Optional[int] = None,
    config: Optional[Config] = None,
    device: str = "cpu",
) -> Union[MAPPOAgent, DistributionPPOAgent, ValuePPOAgent]:
    """
    Factory function to create agents

    Args:
        agent_type: One of 'mappo', 'dist_ppo', 'value_ppo'
        obs_dim: Observation dimension
        action_dim: Action dimension
        global_state_dim: Global state dimension (for MAPPO)
        config: Configuration object
        device: Compute device

    Returns:
        Agent instance
    """
    if agent_type == "mappo":
        if global_state_dim is None:
            global_state_dim = obs_dim
        return MAPPOAgent(obs_dim, global_state_dim, action_dim, config, device)
    elif agent_type == "dist_ppo":
        return DistributionPPOAgent(obs_dim, action_dim, config, device)
    elif agent_type == "value_ppo":
        return ValuePPOAgent(obs_dim, action_dim, config, device)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


if __name__ == "__main__":
    # Test agents
    print("Testing Agents...")

    obs_dim = 12
    action_dim = 5
    global_state_dim = 12

    # Test MAPPO Agent
    print("\n1. MAPPO Agent:")
    mappo = create_agent("mappo", obs_dim, action_dim, global_state_dim)
    obs = np.random.randn(obs_dim).astype(np.float32)
    global_state = np.random.randn(global_state_dim).astype(np.float32)
    action, value, log_prob = mappo.select_action(obs, global_state)
    print(f"   Action: {action}")
    print(f"   Value: {value:.4f}")
    print(f"   Log prob: {log_prob:.4f}")

    # Test Distribution PPO Agent
    print("\n2. Distribution PPO Agent:")
    dist_ppo = create_agent("dist_ppo", obs_dim, action_dim)
    action, value, log_prob = dist_ppo.select_action(obs)
    print(f"   Action: {action}")
    print(f"   Value: {value:.4f}")

    # Test Value PPO Agent
    print("\n3. Value PPO Agent:")
    value_ppo = create_agent("value_ppo", obs_dim, action_dim)
    action, value, log_prob = value_ppo.select_action(obs)
    print(f"   Action: {action}")
    print(f"   Value: {value:.4f}")

    print("\nAll agent tests passed!")
