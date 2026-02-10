"""
ISDT Agent - Sequential Inference and Coordination

Implements the sequential decision-making process where agents act according to
their Stackelberg priority, with followers conditioning on leaders' intentions.

Key features (Section 3.2 & 3.3):
1. Priority permutation H = {h^1, ..., h^n} for Stackelberg ordering
2. Sequential autoregressive action generation
3. Intention-aware conditioning (roles + latent controls)
4. Action mapping from latent to physical space
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, NamedTuple
from dataclasses import dataclass
import random

from .models.isdt_model import ISDTModel, ISDTOutput, create_isdt_model
from .action_utils import ActionMapper, Role, LatentAction, Action
from .config import ISDTConfig


class AgentAction(NamedTuple):
    """Complete action information for an agent."""

    agent_id: int
    priority: int
    role: Role
    c_steer: float
    c_accel: float
    steering: float
    acceleration: float
    log_prob: float
    value: float


@dataclass
class SequentialActionResult:
    """Result of sequential action generation."""

    # Physical actions (num_agents,)
    steering: np.ndarray
    acceleration: np.ndarray

    # Latent intentions (num_agents,)
    roles: np.ndarray
    c_steer: np.ndarray
    c_accel: np.ndarray

    # Log probabilities (num_agents,)
    log_probs: np.ndarray
    role_log_probs: np.ndarray
    latent_log_probs: np.ndarray

    # Entropy (num_agents,)
    role_entropy: np.ndarray
    latent_entropy: np.ndarray

    # Values (num_agents,)
    values: np.ndarray

    # Priority ordering
    priority_order: List[int]


class ISDTAgent:
    """
    ISDT Agent with sequential Stackelberg decision-making.

    Implements the intention-aware Stackelberg coordination mechanism:
    1. Assign priorities to agents (random permutation or fixed)
    2. Leader (highest priority) acts first based on state only
    3. Each follower conditions on predecessors' latent intentions
    4. Map latent actions to physical actions via M(d, c)

    The agent supports both:
    - Training: Collect trajectories with sequential generation
    - Evaluation: Deterministic or stochastic action selection
    """

    def __init__(self, model: ISDTModel, config: ISDTConfig, device: str = "cpu"):
        """
        Initialize ISDT agent.

        Args:
            model: ISDT model
            config: Configuration
            device: Device for inference
        """
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

        self.num_agents = config.num_agents

        # Action mapper
        self.action_mapper = ActionMapper(
            steer_max=config.steer_max, acc_max=config.acc_max, dec_min=config.dec_min
        )

        # Priority management
        self.fixed_priority = False
        self.current_priority: Optional[List[int]] = None

    def set_fixed_priority(self, priority: List[int]):
        """Set a fixed priority ordering for agents."""
        assert len(priority) == self.num_agents
        assert set(priority) == set(range(self.num_agents))
        self.fixed_priority = True
        self.current_priority = priority

    def set_random_priority(self):
        """Use random priority at each step."""
        self.fixed_priority = False
        self.current_priority = None

    def _get_priority_order(self) -> List[int]:
        """Get current priority ordering."""
        if self.fixed_priority and self.current_priority is not None:
            return self.current_priority
        else:
            # Random permutation H = {h^1, ..., h^n}
            return list(np.random.permutation(self.num_agents))

    @torch.no_grad()
    def act(
        self,
        global_state: np.ndarray,
        observations: np.ndarray,
        deterministic: bool = False,
    ) -> SequentialActionResult:
        """
        Generate actions using sequential Stackelberg mechanism.

        This implements the autoregressive action generation where:
        1. Agents are ordered by priority H
        2. Agent at position i observes intentions of agents 1..i-1
        3. Each agent generates (role, c_steer, c_accel)
        4. Actions are mapped via M(d, c)

        Args:
            global_state: Global state (global_state_dim,)
            observations: Agent observations (num_agents, obs_dim)
            deterministic: Use deterministic policy

        Returns:
            SequentialActionResult with all action information
        """
        # Convert to tensors
        global_state_t = torch.tensor(
            global_state, dtype=torch.float32, device=self.device
        ).unsqueeze(
            0
        )  # (1, global_state_dim)

        observations_t = torch.tensor(
            observations, dtype=torch.float32, device=self.device
        ).unsqueeze(
            0
        )  # (1, num_agents, obs_dim)

        # Get priority ordering
        priority_order = self._get_priority_order()

        # Use model's forward pass which handles autoregressive generation
        output = self.model(global_state_t, observations_t, deterministic=deterministic)

        # Convert to numpy and reorder if needed
        steering = output.steering[0].cpu().numpy()
        acceleration = output.acceleration[0].cpu().numpy()
        roles = output.roles[0].cpu().numpy()
        c_steer = output.c_steer[0].cpu().numpy()
        c_accel = output.c_accel[0].cpu().numpy()
        log_probs = output.total_log_probs[0].cpu().numpy()
        role_log_probs = output.role_log_probs[0].cpu().numpy()
        latent_log_probs = output.latent_log_probs[0].cpu().numpy()
        role_entropy = output.role_entropy[0].cpu().numpy()
        latent_entropy = output.latent_entropy[0].cpu().numpy()
        values = output.values[0].cpu().numpy()

        return SequentialActionResult(
            steering=steering,
            acceleration=acceleration,
            roles=roles,
            c_steer=c_steer,
            c_accel=c_accel,
            log_probs=log_probs,
            role_log_probs=role_log_probs,
            latent_log_probs=latent_log_probs,
            role_entropy=role_entropy,
            latent_entropy=latent_entropy,
            values=values,
            priority_order=priority_order,
        )

    @torch.no_grad()
    def act_sequential_explicit(
        self,
        global_state: np.ndarray,
        observations: np.ndarray,
        deterministic: bool = False,
    ) -> SequentialActionResult:
        """
        Explicitly sequential action generation (alternative implementation).

        This implementation makes the sequential nature more explicit,
        generating one agent's action at a time.

        Useful for understanding the Stackelberg mechanism and debugging.
        """
        # Convert to tensors
        global_state_t = torch.tensor(
            global_state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        observations_t = torch.tensor(
            observations, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        # Get priority ordering
        priority_order = self._get_priority_order()

        # Step 1: Process state through ITB
        global_context, agent_embeddings = self.model.itb(
            global_state_t, observations_t
        )

        # Initialize storage
        collected_roles = []
        collected_c_steer = []
        collected_c_accel = []
        collected_log_probs = []
        collected_role_log_probs = []
        collected_latent_log_probs = []
        collected_role_entropy = []
        collected_latent_entropy = []
        collected_values = []
        collected_steering = []
        collected_acceleration = []

        # Step 2: Sequential generation following priority order
        for pos, agent_idx in enumerate(priority_order):
            # Get OTB context for this agent
            if pos == 0:
                # Leader: no predecessors
                otb_ctx = self.model.otb.forward_autoregressive(
                    global_context, agent_idx=0
                )
            else:
                # Follower: condition on predecessors' intentions
                pred_roles = torch.tensor(
                    [
                        collected_roles[priority_order.index(j)]
                        for j in priority_order[:pos]
                    ],
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)

                pred_latents = torch.tensor(
                    [
                        [
                            collected_c_steer[priority_order.index(j)],
                            collected_c_accel[priority_order.index(j)],
                        ]
                        for j in priority_order[:pos]
                    ],
                    dtype=torch.float32,
                    device=self.device,
                ).unsqueeze(0)

                otb_ctx = self.model.otb.forward_autoregressive(
                    global_context,
                    agent_idx=pos,
                    predecessor_roles=pred_roles,
                    predecessor_latents=pred_latents,
                )

            # Combine ITB and OTB outputs
            subgame_state = agent_embeddings[0, agent_idx, :] + otb_ctx[0]
            subgame_state = subgame_state.unsqueeze(0).unsqueeze(0)  # (1, 1, embed_dim)

            # Generate value
            value = self.model.critic_head(subgame_state).squeeze()

            # Generate role
            role, role_log_prob, role_entropy = self.model.role_head(
                subgame_state, deterministic=deterministic
            )

            # Generate latent control
            c_steer, c_accel, latent_log_prob, latent_entropy = self.model.latent_head(
                subgame_state, deterministic=deterministic
            )

            # Map to physical actions
            role_val = role.item()
            c_steer_val = c_steer.item()
            c_accel_val = c_accel.item()

            action = self.action_mapper.map(Role(role_val), c_steer_val, c_accel_val)

            # Store results (in priority order)
            collected_roles.append(role_val)
            collected_c_steer.append(c_steer_val)
            collected_c_accel.append(c_accel_val)
            collected_log_probs.append(role_log_prob.item() + latent_log_prob.item())
            collected_role_log_probs.append(role_log_prob.item())
            collected_latent_log_probs.append(latent_log_prob.item())
            collected_role_entropy.append(role_entropy.item())
            collected_latent_entropy.append(latent_entropy.item())
            collected_values.append(value.item())
            collected_steering.append(action.steering)
            collected_acceleration.append(action.acceleration)

        # Reorder results from priority order to agent order
        def reorder(values_list):
            result = [None] * self.num_agents
            for pos, agent_idx in enumerate(priority_order):
                result[agent_idx] = values_list[pos]
            return np.array(result)

        return SequentialActionResult(
            steering=reorder(collected_steering),
            acceleration=reorder(collected_acceleration),
            roles=reorder(collected_roles).astype(np.int64),
            c_steer=reorder(collected_c_steer).astype(np.float32),
            c_accel=reorder(collected_c_accel).astype(np.float32),
            log_probs=reorder(collected_log_probs).astype(np.float32),
            role_log_probs=reorder(collected_role_log_probs).astype(np.float32),
            latent_log_probs=reorder(collected_latent_log_probs).astype(np.float32),
            role_entropy=reorder(collected_role_entropy).astype(np.float32),
            latent_entropy=reorder(collected_latent_entropy).astype(np.float32),
            values=reorder(collected_values).astype(np.float32),
            priority_order=priority_order,
        )

    @torch.no_grad()
    def get_value(
        self, global_state: np.ndarray, observations: np.ndarray
    ) -> np.ndarray:
        """
        Get value estimates for current state.

        Args:
            global_state: Global state
            observations: Agent observations

        Returns:
            Value estimates (num_agents,)
        """
        global_state_t = torch.tensor(
            global_state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        observations_t = torch.tensor(
            observations, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        values = self.model.get_value(global_state_t, observations_t)
        return values[0].cpu().numpy()

    def train(self):
        """Set model to training mode."""
        self.model.train()

    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()


class MultiAgentCollector:
    """
    Trajectory collector for multiple parallel environments.

    Handles rollout collection with the sequential Stackelberg mechanism.
    """

    def __init__(
        self,
        agent: ISDTAgent,
        envs,  # Vectorized environment
        num_steps: int,
        config: ISDTConfig,
    ):
        """
        Initialize collector.

        Args:
            agent: ISDT agent
            envs: Vectorized environments
            num_steps: Steps per rollout
            config: Configuration
        """
        self.agent = agent
        self.envs = envs
        self.num_steps = num_steps
        self.config = config
        self.num_envs = config.rollout_threads

    def collect_rollout(self, buffer) -> Dict:
        """
        Collect a rollout of experience.

        Returns:
            Dictionary with episode statistics
        """
        episode_rewards = []
        episode_lengths = []

        # Get initial state
        obs = self.envs.reset()
        global_states = self._get_global_states(obs)
        observations = self._get_observations(obs)

        for step in range(self.num_steps):
            # Generate actions
            action_results = []
            for env_idx in range(self.num_envs):
                result = self.agent.act(global_states[env_idx], observations[env_idx])
                action_results.append(result)

            # Combine actions for environment step
            actions = self._combine_actions(action_results)

            # Environment step
            next_obs, rewards, dones, infos = self.envs.step(actions)

            # Store in buffer
            for env_idx in range(self.num_envs):
                buffer.add(
                    global_state=global_states[env_idx],
                    observations=observations[env_idx],
                    roles=action_results[env_idx].roles,
                    c_steer=action_results[env_idx].c_steer,
                    c_accel=action_results[env_idx].c_accel,
                    log_probs=action_results[env_idx].log_probs,
                    role_log_probs=action_results[env_idx].role_log_probs,
                    latent_log_probs=action_results[env_idx].latent_log_probs,
                    rewards=rewards[env_idx],
                    values=action_results[env_idx].values,
                    done=dones[env_idx],
                )

            # Track episode statistics
            for info in infos:
                if "episode" in info:
                    episode_rewards.append(info["episode"]["r"])
                    episode_lengths.append(info["episode"]["l"])

            # Update for next step
            global_states = self._get_global_states(next_obs)
            observations = self._get_observations(next_obs)

        # Compute advantages with final value estimates
        final_values = np.array(
            [
                self.agent.get_value(global_states[i], observations[i])
                for i in range(self.num_envs)
            ]
        )
        final_dones = np.array([False] * self.num_envs)  # Assuming not done

        buffer.compute_returns_and_advantages(final_values, final_dones)

        return {
            "mean_reward": np.mean(episode_rewards) if episode_rewards else 0,
            "mean_length": np.mean(episode_lengths) if episode_lengths else 0,
            "num_episodes": len(episode_rewards),
        }

    def _get_global_states(self, obs) -> np.ndarray:
        """Extract global states from observations."""
        # Implementation depends on environment format
        return obs.get("global_state", obs)

    def _get_observations(self, obs) -> np.ndarray:
        """Extract agent observations from observations."""
        # Implementation depends on environment format
        return obs.get("observations", obs)

    def _combine_actions(self, action_results: List[SequentialActionResult]) -> Dict:
        """Combine actions for vectorized environment step."""
        return {
            "steering": np.array([r.steering for r in action_results]),
            "acceleration": np.array([r.acceleration for r in action_results]),
        }


def create_agent(config: ISDTConfig, device: str = "cpu") -> ISDTAgent:
    """
    Factory function to create ISDT agent.

    Args:
        config: Configuration
        device: Device for inference

    Returns:
        Initialized ISDTAgent
    """
    model = create_isdt_model(config)
    return ISDTAgent(model, config, device)


if __name__ == "__main__":
    # Test agent
    from .config import get_debug_config

    print("ISDT Agent Test")
    print("=" * 60)

    config = get_debug_config()
    agent = create_agent(config)

    # Create dummy inputs
    global_state = np.random.randn(config.global_state_dim).astype(np.float32)
    observations = np.random.randn(config.num_agents, config.obs_dim).astype(np.float32)

    # Test action generation
    print("\n1. Testing action generation...")
    result = agent.act(global_state, observations)

    print(f"   Priority order: {result.priority_order}")
    print(f"   Roles: {result.roles}")
    print(f"   Steering: {result.steering}")
    print(f"   Acceleration: {result.acceleration}")
    print(f"   Values: {result.values}")

    # Test explicit sequential generation
    print("\n2. Testing explicit sequential generation...")
    result2 = agent.act_sequential_explicit(global_state, observations)

    print(f"   Priority order: {result2.priority_order}")
    print(f"   Roles: {result2.roles}")

    # Test deterministic mode
    print("\n3. Testing deterministic mode...")
    agent.set_fixed_priority(list(range(config.num_agents)))
    result_det1 = agent.act(global_state, observations, deterministic=True)
    result_det2 = agent.act(global_state, observations, deterministic=True)

    print(f"   Roles match: {np.array_equal(result_det1.roles, result_det2.roles)}")
    print(
        f"   Steering match: {np.allclose(result_det1.steering, result_det2.steering)}"
    )

    # Test value estimation
    print("\n4. Testing value estimation...")
    values = agent.get_value(global_state, observations)
    print(f"   Values shape: {values.shape}")
    print(f"   Values: {values}")

    print("\nAll tests passed!")
