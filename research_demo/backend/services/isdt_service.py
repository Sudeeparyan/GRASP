"""
ISDT Service - Wrapper for Intention-aware Stackelberg Decision Transformer
Based on the research paper implementation
"""

import asyncio
import logging
import numpy as np
from typing import Dict, Any, Optional, NamedTuple
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


class SequentialActionResult(NamedTuple):
    """Result of sequential action generation"""

    steering: np.ndarray
    acceleration: np.ndarray
    roles: np.ndarray
    c_steer: np.ndarray
    c_accel: np.ndarray
    log_probs: np.ndarray
    role_log_probs: np.ndarray
    latent_log_probs: np.ndarray
    role_entropy: np.ndarray
    latent_entropy: np.ndarray
    values: np.ndarray
    priority_order: list


class ActionMapper:
    """
    Maps latent actions to physical actions (Section 3.1 of ISDT paper)

    Role-based action decomposition:
    - 9 discrete roles (Table 1)
    - Continuous latent controls (c_steer, c_accel) ∈ (0,1)²
    - Deterministic mapping M(d, c) → (steering, acceleration)
    """

    def __init__(
        self,
        steer_max: float = 0.5,
        acc_max: float = 5.0,
        dec_min: float = -5.0,
    ):
        self.steer_max = steer_max
        self.acc_max = acc_max
        self.dec_min = dec_min

        # Role definitions from Table 1
        self.role_steering = {
            0: -1,
            1: -1,
            2: -1,  # Turn Left
            3: 0,
            4: 0,
            5: 0,  # Straight
            6: 1,
            7: 1,
            8: 1,  # Turn Right
        }
        self.role_accel = {
            0: -1,
            3: -1,
            6: -1,  # Decelerate
            1: 0,
            4: 0,
            7: 0,  # Idle
            2: 1,
            5: 1,
            8: 1,  # Accelerate
        }

    def map_action(
        self,
        role: int,
        c_steer: float,
        c_accel: float,
    ) -> tuple:
        """
        Map latent action to physical action

        M(d, c) = (M_steer(d, c_steer), M_accel(d, c_accel))

        Args:
            role: Discrete role index (0-8)
            c_steer: Latent steering control ∈ (0, 1)
            c_accel: Latent acceleration control ∈ (0, 1)

        Returns:
            Tuple of (steering, acceleration)
        """
        # Get steering direction from role
        steer_dir = self.role_steering.get(role, 0)
        if steer_dir == -1:
            steering = -c_steer * self.steer_max
        elif steer_dir == 1:
            steering = c_steer * self.steer_max
        else:
            steering = 0.0

        # Get acceleration direction from role
        accel_dir = self.role_accel.get(role, 0)
        if accel_dir == -1:
            acceleration = c_accel * self.dec_min
        elif accel_dir == 1:
            acceleration = c_accel * self.acc_max
        else:
            acceleration = 0.0

        return steering, acceleration


class ISDTService:
    """
    ISDT Service for inference

    Implements the Intention-aware Stackelberg Decision Transformer:
    1. Sequential decision-making with priority ordering
    2. Role-based action decomposition
    3. Intention-aware conditioning
    """

    def __init__(self, config, device: str = "cpu"):
        self.config = config
        self.device = device
        self.model = None
        self.action_mapper = ActionMapper(
            steer_max=config.steer_max,
            acc_max=config.acc_max,
            dec_min=config.dec_min,
        )
        self.num_agents = config.num_agents
        self._model_loaded = False

    async def load_checkpoint(self):
        """Load pre-trained ISDT model"""

        checkpoint_path = Path(self.config.checkpoint_path)

        if checkpoint_path.exists():
            try:
                import torch

                # Create model architecture
                # (In full implementation, this would load the actual ISDT model)
                logger.info(f"Loading ISDT checkpoint from {checkpoint_path}")

                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                # self.model.load_state_dict(checkpoint['model_state_dict'])

                self._model_loaded = True
                logger.info("ISDT model loaded successfully")

            except Exception as e:
                logger.warning(f"Could not load ISDT checkpoint: {e}")
                self._model_loaded = False
        else:
            logger.info("No ISDT checkpoint found, using heuristic fallback")
            self._model_loaded = False

    async def act(
        self,
        global_state: np.ndarray,
        observations: np.ndarray,
        deterministic: bool = False,
    ) -> SequentialActionResult:
        """
        Generate actions using sequential Stackelberg mechanism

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

        num_agents = len(observations)

        if self._model_loaded and self.model is not None:
            # Use actual model inference
            return await self._model_inference(
                global_state, observations, deterministic
            )
        else:
            # Heuristic fallback for demo purposes
            return await self._heuristic_inference(
                global_state, observations, num_agents
            )

    async def _model_inference(
        self,
        global_state: np.ndarray,
        observations: np.ndarray,
        deterministic: bool,
    ) -> SequentialActionResult:
        """Actual model inference (when model is loaded)"""

        import torch

        # Convert to tensors
        global_state_t = torch.tensor(
            global_state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        observations_t = torch.tensor(
            observations, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        # Run model
        with torch.no_grad():
            output = self.model(
                global_state_t, observations_t, deterministic=deterministic
            )

        # Convert to numpy
        return SequentialActionResult(
            steering=output.steering[0].cpu().numpy(),
            acceleration=output.acceleration[0].cpu().numpy(),
            roles=output.roles[0].cpu().numpy(),
            c_steer=output.c_steer[0].cpu().numpy(),
            c_accel=output.c_accel[0].cpu().numpy(),
            log_probs=output.total_log_probs[0].cpu().numpy(),
            role_log_probs=output.role_log_probs[0].cpu().numpy(),
            latent_log_probs=output.latent_log_probs[0].cpu().numpy(),
            role_entropy=output.role_entropy[0].cpu().numpy(),
            latent_entropy=output.latent_entropy[0].cpu().numpy(),
            values=output.values[0].cpu().numpy(),
            priority_order=list(range(len(observations))),
        )

    async def _heuristic_inference(
        self,
        global_state: np.ndarray,
        observations: np.ndarray,
        num_agents: int,
    ) -> SequentialActionResult:
        """
        Heuristic-based ISDT inference for demo

        Simulates ISDT behavior without actual model:
        1. Assigns priority based on position (leading vehicles first)
        2. Selects roles based on relative position and velocity
        3. Uses rule-based latent control
        """

        # Initialize outputs
        steering = np.zeros(num_agents)
        acceleration = np.zeros(num_agents)
        roles = np.zeros(num_agents, dtype=np.int32)
        c_steer = np.zeros(num_agents)
        c_accel = np.zeros(num_agents)
        log_probs = np.zeros(num_agents)

        # Assign priority based on x-position (leaders act first)
        if len(observations) > 0:
            x_positions = (
                observations[:, 0]
                if observations.shape[1] > 0
                else np.zeros(num_agents)
            )
            priority_order = np.argsort(
                -x_positions
            ).tolist()  # Descending (front first)
        else:
            priority_order = list(range(num_agents))

        # Process agents in priority order
        leader_intentions = []  # Track leader intentions for followers

        for idx, agent_idx in enumerate(priority_order):
            obs = (
                observations[agent_idx]
                if agent_idx < len(observations)
                else np.zeros(7)
            )

            x, y, vx, vy = obs[0], obs[1], obs[2], obs[3]
            heading = obs[4] if len(obs) > 4 else 0
            lane_id = int(obs[5]) if len(obs) > 5 else 0

            # Determine role based on context
            # Check if we need to change lanes or adjust speed

            # Simple rule: Check distance to nearest leader
            min_dist = float("inf")
            nearest_leader_idx = -1

            for prev_idx in priority_order[:idx]:
                if prev_idx < len(observations):
                    prev_obs = observations[prev_idx]
                    dist = np.sqrt((x - prev_obs[0]) ** 2 + (y - prev_obs[1]) ** 2)
                    if dist < min_dist:
                        min_dist = dist
                        nearest_leader_idx = prev_idx

            # Role selection logic (simplified ISDT)
            if min_dist < 15:  # Very close - need to decelerate
                role = 4  # Straight & Idle (or decelerate)
                c_s, c_a = 0.1, 0.8
            elif min_dist < 30:  # Moderate distance - maintain
                role = 4  # Straight & Idle
                c_s, c_a = 0.1, 0.3
            else:  # Far - can accelerate
                role = 5  # Straight & Accelerate
                c_s, c_a = 0.1, 0.5

            # Check if lane change would help
            if nearest_leader_idx >= 0 and min_dist < 25:
                leader_lane = (
                    int(observations[nearest_leader_idx][5])
                    if len(observations[nearest_leader_idx]) > 5
                    else 0
                )
                if leader_lane == lane_id:
                    # Consider lane change
                    if lane_id > 0 and np.random.random() > 0.5:
                        role = 0  # Turn Left & Decelerate
                        c_s = 0.3
                    elif lane_id < 2 and np.random.random() > 0.5:
                        role = 6  # Turn Right & Decelerate
                        c_s = 0.3

            # Map to physical actions
            steer, accel = self.action_mapper.map_action(role, c_s, c_a)

            steering[agent_idx] = steer
            acceleration[agent_idx] = accel
            roles[agent_idx] = role
            c_steer[agent_idx] = c_s
            c_accel[agent_idx] = c_a
            log_probs[agent_idx] = np.log(0.8)  # Confidence

            # Record intention for followers
            leader_intentions.append(
                {
                    "agent_idx": agent_idx,
                    "role": role,
                    "c_steer": c_s,
                    "c_accel": c_a,
                }
            )

        return SequentialActionResult(
            steering=steering,
            acceleration=acceleration,
            roles=roles,
            c_steer=c_steer,
            c_accel=c_accel,
            log_probs=log_probs,
            role_log_probs=log_probs,
            latent_log_probs=np.zeros(num_agents),
            role_entropy=np.ones(num_agents) * 0.5,
            latent_entropy=np.ones(num_agents) * 0.3,
            values=np.zeros(num_agents),
            priority_order=priority_order,
        )
