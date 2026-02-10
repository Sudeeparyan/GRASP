"""
Rollout Buffer for ISDT Training - Section 3.4

Stores trajectories for PPO training. As noted in Section 3.4:
"entire joint action sequences are stored in a replay buffer,
enabling efficient, parallelized updates that significantly increase training speed."

Critical: Must store both final actions AND latent variables (d and c)
for proper policy gradient computation with the hybrid loss function.
"""

import torch
import numpy as np
from typing import Dict, Generator, Optional, Tuple, NamedTuple
from dataclasses import dataclass


class RolloutBatchSamples(NamedTuple):
    """Batch of samples from rollout buffer."""

    global_states: torch.Tensor  # (batch, global_state_dim)
    observations: torch.Tensor  # (batch, num_agents, obs_dim)
    roles: torch.Tensor  # (batch, num_agents) - Latent roles d
    c_steer: torch.Tensor  # (batch, num_agents) - Latent steering c_steer
    c_accel: torch.Tensor  # (batch, num_agents) - Latent acceleration c_accel
    old_log_probs: torch.Tensor  # (batch, num_agents) - Old total log probs
    old_role_log_probs: torch.Tensor  # (batch, num_agents) - Old role log probs
    old_latent_log_probs: torch.Tensor  # (batch, num_agents) - Old latent log probs
    advantages: torch.Tensor  # (batch, num_agents) - GAE advantages
    returns: torch.Tensor  # (batch, num_agents) - Discounted returns
    values: torch.Tensor  # (batch, num_agents) - Old value estimates
    predecessor_roles: torch.Tensor  # (batch, num_agents-1) - For OTB
    predecessor_latents: torch.Tensor  # (batch, num_agents-1, 2) - For OTB


class RolloutBuffer:
    """
    Rollout Buffer for storing multi-agent trajectories.

    Stores all necessary information for PPO updates including:
    - Environment states and observations
    - Latent roles and control variables (d, c_steer, c_accel)
    - Log probabilities for policy ratio computation
    - Rewards, values, and computed advantages
    - Predecessor intentions for OTB conditioning

    Supports GAE (Generalized Advantage Estimation) computation.
    """

    def __init__(
        self,
        buffer_size: int,
        num_agents: int,
        global_state_dim: int,
        obs_dim: int,
        num_roles: int = 9,
        latent_dim: int = 2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        """
        Initialize rollout buffer.

        Args:
            buffer_size: Maximum number of transitions to store
            num_agents: Number of agents
            global_state_dim: Dimension of global state
            obs_dim: Dimension of agent observation
            num_roles: Number of discrete roles
            latent_dim: Dimension of latent control
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            device: Device for tensors
        """
        self.buffer_size = buffer_size
        self.num_agents = num_agents
        self.global_state_dim = global_state_dim
        self.obs_dim = obs_dim
        self.num_roles = num_roles
        self.latent_dim = latent_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = torch.device(device)

        self.reset()

    def reset(self):
        """Reset buffer to empty state."""
        self.pos = 0
        self.full = False

        # Environment state
        self.global_states = np.zeros(
            (self.buffer_size, self.global_state_dim), dtype=np.float32
        )
        self.observations = np.zeros(
            (self.buffer_size, self.num_agents, self.obs_dim), dtype=np.float32
        )

        # Latent actions (intentions) - CRUCIAL for ISDT
        self.roles = np.zeros((self.buffer_size, self.num_agents), dtype=np.int64)
        self.c_steer = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.c_accel = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)

        # Log probabilities
        self.log_probs = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.role_log_probs = np.zeros(
            (self.buffer_size, self.num_agents), dtype=np.float32
        )
        self.latent_log_probs = np.zeros(
            (self.buffer_size, self.num_agents), dtype=np.float32
        )

        # Rewards and values
        self.rewards = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size,), dtype=np.float32)

        # Computed during finalization
        self.advantages = np.zeros(
            (self.buffer_size, self.num_agents), dtype=np.float32
        )
        self.returns = np.zeros((self.buffer_size, self.num_agents), dtype=np.float32)

        # Predecessor intentions for OTB (all agents except last)
        self.predecessor_roles = np.zeros(
            (self.buffer_size, self.num_agents - 1), dtype=np.int64
        )
        self.predecessor_latents = np.zeros(
            (self.buffer_size, self.num_agents - 1, self.latent_dim), dtype=np.float32
        )

        self.generator_ready = False

    def add(
        self,
        global_state: np.ndarray,
        observations: np.ndarray,
        roles: np.ndarray,
        c_steer: np.ndarray,
        c_accel: np.ndarray,
        log_probs: np.ndarray,
        role_log_probs: np.ndarray,
        latent_log_probs: np.ndarray,
        rewards: np.ndarray,
        values: np.ndarray,
        done: bool,
    ):
        """
        Add a transition to the buffer.

        Args:
            global_state: Global state (global_state_dim,)
            observations: Agent observations (num_agents, obs_dim)
            roles: Role indices (num_agents,)
            c_steer: Steering latents (num_agents,)
            c_accel: Acceleration latents (num_agents,)
            log_probs: Total log probabilities (num_agents,)
            role_log_probs: Role log probabilities (num_agents,)
            latent_log_probs: Latent log probabilities (num_agents,)
            rewards: Agent rewards (num_agents,)
            values: Value estimates (num_agents,)
            done: Episode done flag
        """
        self.global_states[self.pos] = global_state
        self.observations[self.pos] = observations
        self.roles[self.pos] = roles
        self.c_steer[self.pos] = c_steer
        self.c_accel[self.pos] = c_accel
        self.log_probs[self.pos] = log_probs
        self.role_log_probs[self.pos] = role_log_probs
        self.latent_log_probs[self.pos] = latent_log_probs
        self.rewards[self.pos] = rewards
        self.values[self.pos] = values
        self.dones[self.pos] = float(done)

        # Store predecessor information
        # Predecessors are all agents except the last one
        self.predecessor_roles[self.pos] = roles[:-1]
        self.predecessor_latents[self.pos, :, 0] = c_steer[:-1]
        self.predecessor_latents[self.pos, :, 1] = c_accel[:-1]

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

        self.generator_ready = False

    def compute_returns_and_advantages(self, last_values: np.ndarray, last_done: bool):
        """
        Compute GAE advantages and returns.

        Implements Generalized Advantage Estimation:
        A_t = sum_{l=0}^{inf} (gamma * lambda)^l * delta_{t+l}
        where delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)

        Args:
            last_values: Value estimates for the final state (num_agents,)
            last_done: Whether the episode ended
        """
        buffer_size = self.buffer_size if self.full else self.pos

        last_gae_lam = np.zeros(self.num_agents, dtype=np.float32)

        for step in reversed(range(buffer_size)):
            if step == buffer_size - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_values = self.values[step + 1]

            # TD error
            delta = (
                self.rewards[step]
                + self.gamma * next_values * next_non_terminal
                - self.values[step]
            )

            # GAE
            last_gae_lam = (
                delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            )
            self.advantages[step] = last_gae_lam

        # Returns = Advantages + Values
        self.returns[:buffer_size] = (
            self.advantages[:buffer_size] + self.values[:buffer_size]
        )

        self.generator_ready = True

    def normalize_advantages(self):
        """Normalize advantages across the buffer."""
        buffer_size = self.buffer_size if self.full else self.pos

        adv_mean = self.advantages[:buffer_size].mean()
        adv_std = self.advantages[:buffer_size].std() + 1e-8
        self.advantages[:buffer_size] = (
            self.advantages[:buffer_size] - adv_mean
        ) / adv_std

    def get_samples(
        self, batch_size: int
    ) -> Generator[RolloutBatchSamples, None, None]:
        """
        Generate batches of samples for training.

        Args:
            batch_size: Size of each batch

        Yields:
            RolloutBatchSamples with batch data
        """
        assert self.generator_ready, "Must call compute_returns_and_advantages first"

        buffer_size = self.buffer_size if self.full else self.pos
        indices = np.random.permutation(buffer_size)

        start_idx = 0
        while start_idx < buffer_size:
            batch_indices = indices[start_idx : start_idx + batch_size]

            yield RolloutBatchSamples(
                global_states=torch.tensor(
                    self.global_states[batch_indices], device=self.device
                ),
                observations=torch.tensor(
                    self.observations[batch_indices], device=self.device
                ),
                roles=torch.tensor(self.roles[batch_indices], device=self.device),
                c_steer=torch.tensor(self.c_steer[batch_indices], device=self.device),
                c_accel=torch.tensor(self.c_accel[batch_indices], device=self.device),
                old_log_probs=torch.tensor(
                    self.log_probs[batch_indices], device=self.device
                ),
                old_role_log_probs=torch.tensor(
                    self.role_log_probs[batch_indices], device=self.device
                ),
                old_latent_log_probs=torch.tensor(
                    self.latent_log_probs[batch_indices], device=self.device
                ),
                advantages=torch.tensor(
                    self.advantages[batch_indices], device=self.device
                ),
                returns=torch.tensor(self.returns[batch_indices], device=self.device),
                values=torch.tensor(self.values[batch_indices], device=self.device),
                predecessor_roles=torch.tensor(
                    self.predecessor_roles[batch_indices], device=self.device
                ),
                predecessor_latents=torch.tensor(
                    self.predecessor_latents[batch_indices], device=self.device
                ),
            )

            start_idx += batch_size

    def get_all(self) -> RolloutBatchSamples:
        """Get all data from buffer as a single batch."""
        buffer_size = self.buffer_size if self.full else self.pos

        return RolloutBatchSamples(
            global_states=torch.tensor(
                self.global_states[:buffer_size], device=self.device
            ),
            observations=torch.tensor(
                self.observations[:buffer_size], device=self.device
            ),
            roles=torch.tensor(self.roles[:buffer_size], device=self.device),
            c_steer=torch.tensor(self.c_steer[:buffer_size], device=self.device),
            c_accel=torch.tensor(self.c_accel[:buffer_size], device=self.device),
            old_log_probs=torch.tensor(
                self.log_probs[:buffer_size], device=self.device
            ),
            old_role_log_probs=torch.tensor(
                self.role_log_probs[:buffer_size], device=self.device
            ),
            old_latent_log_probs=torch.tensor(
                self.latent_log_probs[:buffer_size], device=self.device
            ),
            advantages=torch.tensor(self.advantages[:buffer_size], device=self.device),
            returns=torch.tensor(self.returns[:buffer_size], device=self.device),
            values=torch.tensor(self.values[:buffer_size], device=self.device),
            predecessor_roles=torch.tensor(
                self.predecessor_roles[:buffer_size], device=self.device
            ),
            predecessor_latents=torch.tensor(
                self.predecessor_latents[:buffer_size], device=self.device
            ),
        )

    def size(self) -> int:
        """Return current size of buffer."""
        return self.buffer_size if self.full else self.pos


class MultiEnvRolloutBuffer:
    """
    Rollout buffer for multiple parallel environments.

    Used with rollout_threads parallel environments as specified in Table 2.
    """

    def __init__(
        self,
        buffer_size: int,
        num_envs: int,
        num_agents: int,
        global_state_dim: int,
        obs_dim: int,
        num_roles: int = 9,
        latent_dim: int = 2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        """
        Initialize multi-environment buffer.

        Args:
            buffer_size: Steps per environment before update
            num_envs: Number of parallel environments
            ... (same as RolloutBuffer)
        """
        self.buffer_size = buffer_size
        self.num_envs = num_envs
        self.num_agents = num_agents
        self.global_state_dim = global_state_dim
        self.obs_dim = obs_dim
        self.num_roles = num_roles
        self.latent_dim = latent_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = torch.device(device)

        self.reset()

    def reset(self):
        """Reset buffer."""
        self.pos = 0

        # Environment states
        self.global_states = np.zeros(
            (self.buffer_size, self.num_envs, self.global_state_dim), dtype=np.float32
        )
        self.observations = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents, self.obs_dim),
            dtype=np.float32,
        )

        # Latent actions
        self.roles = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.int64
        )
        self.c_steer = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )
        self.c_accel = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )

        # Log probs
        self.log_probs = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )
        self.role_log_probs = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )
        self.latent_log_probs = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )

        # Rewards and values
        self.rewards = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )
        self.values = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )
        self.dones = np.zeros((self.buffer_size, self.num_envs), dtype=np.float32)

        # GAE
        self.advantages = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )
        self.returns = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents), dtype=np.float32
        )

        # Predecessor info
        self.predecessor_roles = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents - 1), dtype=np.int64
        )
        self.predecessor_latents = np.zeros(
            (self.buffer_size, self.num_envs, self.num_agents - 1, self.latent_dim),
            dtype=np.float32,
        )

        self.generator_ready = False

    def add(
        self,
        global_states: np.ndarray,
        observations: np.ndarray,
        roles: np.ndarray,
        c_steer: np.ndarray,
        c_accel: np.ndarray,
        log_probs: np.ndarray,
        role_log_probs: np.ndarray,
        latent_log_probs: np.ndarray,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
    ):
        """
        Add transitions from all environments.

        All inputs have shape (num_envs, ...).
        """
        self.global_states[self.pos] = global_states
        self.observations[self.pos] = observations
        self.roles[self.pos] = roles
        self.c_steer[self.pos] = c_steer
        self.c_accel[self.pos] = c_accel
        self.log_probs[self.pos] = log_probs
        self.role_log_probs[self.pos] = role_log_probs
        self.latent_log_probs[self.pos] = latent_log_probs
        self.rewards[self.pos] = rewards
        self.values[self.pos] = values
        self.dones[self.pos] = dones

        # Predecessor info
        self.predecessor_roles[self.pos] = roles[:, :-1]
        self.predecessor_latents[self.pos, :, :, 0] = c_steer[:, :-1]
        self.predecessor_latents[self.pos, :, :, 1] = c_accel[:, :-1]

        self.pos += 1
        self.generator_ready = False

    def compute_returns_and_advantages(
        self, last_values: np.ndarray, last_dones: np.ndarray
    ):
        """
        Compute GAE for all environments.

        Args:
            last_values: (num_envs, num_agents)
            last_dones: (num_envs,)
        """
        last_gae_lam = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)

        for step in reversed(range(self.pos)):
            if step == self.pos - 1:
                next_non_terminal = 1.0 - last_dones
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_values = self.values[step + 1]

            # Expand for broadcasting
            next_non_terminal = next_non_terminal[:, np.newaxis]

            delta = (
                self.rewards[step]
                + self.gamma * next_values * next_non_terminal
                - self.values[step]
            )

            last_gae_lam = (
                delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            )
            self.advantages[step] = last_gae_lam

        self.returns[: self.pos] = self.advantages[: self.pos] + self.values[: self.pos]
        self.generator_ready = True

    def flatten_and_get_samples(
        self, batch_size: int, normalize_advantage: bool = True
    ) -> Generator[RolloutBatchSamples, None, None]:
        """
        Flatten across envs and time, then generate batches.

        Total samples = buffer_size * num_envs
        """
        assert self.generator_ready, "Must compute returns first"

        total_size = self.pos * self.num_envs

        # Flatten: (time, envs, ...) -> (time * envs, ...)
        def flatten(arr):
            return arr[: self.pos].reshape(-1, *arr.shape[2:])

        flat_global_states = flatten(self.global_states)
        flat_observations = flatten(self.observations)
        flat_roles = flatten(self.roles)
        flat_c_steer = flatten(self.c_steer)
        flat_c_accel = flatten(self.c_accel)
        flat_log_probs = flatten(self.log_probs)
        flat_role_log_probs = flatten(self.role_log_probs)
        flat_latent_log_probs = flatten(self.latent_log_probs)
        flat_advantages = flatten(self.advantages)
        flat_returns = flatten(self.returns)
        flat_values = flatten(self.values)
        flat_pred_roles = flatten(self.predecessor_roles)
        flat_pred_latents = flatten(self.predecessor_latents)

        # Normalize advantages
        if normalize_advantage:
            flat_advantages = (flat_advantages - flat_advantages.mean()) / (
                flat_advantages.std() + 1e-8
            )

        # Generate random batches
        indices = np.random.permutation(total_size)

        start_idx = 0
        while start_idx < total_size:
            batch_idx = indices[start_idx : start_idx + batch_size]

            yield RolloutBatchSamples(
                global_states=torch.tensor(
                    flat_global_states[batch_idx], device=self.device
                ),
                observations=torch.tensor(
                    flat_observations[batch_idx], device=self.device
                ),
                roles=torch.tensor(flat_roles[batch_idx], device=self.device),
                c_steer=torch.tensor(flat_c_steer[batch_idx], device=self.device),
                c_accel=torch.tensor(flat_c_accel[batch_idx], device=self.device),
                old_log_probs=torch.tensor(
                    flat_log_probs[batch_idx], device=self.device
                ),
                old_role_log_probs=torch.tensor(
                    flat_role_log_probs[batch_idx], device=self.device
                ),
                old_latent_log_probs=torch.tensor(
                    flat_latent_log_probs[batch_idx], device=self.device
                ),
                advantages=torch.tensor(flat_advantages[batch_idx], device=self.device),
                returns=torch.tensor(flat_returns[batch_idx], device=self.device),
                values=torch.tensor(flat_values[batch_idx], device=self.device),
                predecessor_roles=torch.tensor(
                    flat_pred_roles[batch_idx], device=self.device
                ),
                predecessor_latents=torch.tensor(
                    flat_pred_latents[batch_idx], device=self.device
                ),
            )

            start_idx += batch_size


if __name__ == "__main__":
    # Test buffer
    buffer_size = 100
    num_agents = 5
    global_state_dim = 100
    obs_dim = 7

    buffer = RolloutBuffer(
        buffer_size=buffer_size,
        num_agents=num_agents,
        global_state_dim=global_state_dim,
        obs_dim=obs_dim,
    )

    print("RolloutBuffer Test")
    print("=" * 50)

    # Add some transitions
    for i in range(50):
        buffer.add(
            global_state=np.random.randn(global_state_dim),
            observations=np.random.randn(num_agents, obs_dim),
            roles=np.random.randint(0, 9, size=(num_agents,)),
            c_steer=np.random.rand(num_agents),
            c_accel=np.random.rand(num_agents),
            log_probs=np.random.randn(num_agents),
            role_log_probs=np.random.randn(num_agents),
            latent_log_probs=np.random.randn(num_agents),
            rewards=np.random.randn(num_agents),
            values=np.random.randn(num_agents),
            done=i == 49,
        )

    print(f"Buffer size: {buffer.size()}")

    # Compute returns
    last_values = np.random.randn(num_agents)
    buffer.compute_returns_and_advantages(last_values, last_done=True)
    print("Computed returns and advantages")

    # Test batch generation
    batch_size = 16
    num_batches = 0
    for batch in buffer.get_samples(batch_size):
        num_batches += 1
        if num_batches == 1:
            print(f"\nBatch shapes:")
            print(f"  global_states: {batch.global_states.shape}")
            print(f"  observations: {batch.observations.shape}")
            print(f"  roles: {batch.roles.shape}")
            print(f"  c_steer: {batch.c_steer.shape}")
            print(f"  advantages: {batch.advantages.shape}")
            print(f"  predecessor_roles: {batch.predecessor_roles.shape}")
            print(f"  predecessor_latents: {batch.predecessor_latents.shape}")

    print(f"\nTotal batches generated: {num_batches}")
    print("All tests passed!")
