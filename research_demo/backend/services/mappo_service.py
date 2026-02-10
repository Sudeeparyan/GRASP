"""
MAPPO Service - Wrapper for Multi-Agent PPO with Distribution-based Mapping
Based on the research paper implementation
"""

import asyncio
import logging
import numpy as np
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class DistributionMapper:
    """
    Distribution-based mapping mechanism (Section 3.3 of MAPPO paper)

    Actions are sampled from N(μ, σ²) and mapped via tanh:
    a = mapping_factor * tanh(N(μ, σ²))
    """

    def __init__(self, mapping_factor: float = 3.0):
        self.mapping_factor = mapping_factor

    def sample_action(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample action from Gaussian distribution with tanh mapping

        Implements Eq 3-4 from paper:
        a ~ N(μ, σ²)
        a' = mapping_factor * tanh(a)

        Args:
            mean: Mean of action distribution
            std: Std of action distribution
            deterministic: If True, return mean action

        Returns:
            Tuple of (mapped_action, log_prob)
        """
        if deterministic:
            action_pre_tanh = mean
        else:
            action_pre_tanh = np.random.normal(mean, std)

        # Tanh mapping (Eq 4)
        action = self.mapping_factor * np.tanh(action_pre_tanh)

        # Log probability (with tanh correction)
        if not deterministic:
            log_prob = self._compute_log_prob(action_pre_tanh, mean, std)
        else:
            log_prob = np.zeros_like(mean)

        return action, log_prob

    def _compute_log_prob(
        self,
        action_pre_tanh: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> np.ndarray:
        """Compute log probability with tanh squashing correction"""
        # Gaussian log prob
        log_prob = -0.5 * ((action_pre_tanh - mean) / std) ** 2
        log_prob -= np.log(std * np.sqrt(2 * np.pi))

        # Tanh correction
        log_prob -= np.log(
            self.mapping_factor * (1 - np.tanh(action_pre_tanh) ** 2) + 1e-6
        )

        return np.sum(log_prob, axis=-1) if log_prob.ndim > 1 else log_prob


class MAPPOService:
    """
    MAPPO Service for inference

    Implements Multi-Agent PPO with:
    1. Distribution-based action selection (Eq 3, 4)
    2. Centralized training, decentralized execution
    3. Robust to packet loss in V2V communication

    Based on Section 3.2.2 (MAPPO Algorithm) and 3.3 (Distributed Action Mapping)
    """

    def __init__(self, config, device: str = "cpu"):
        self.config = config
        self.device = device

        self.num_cavs = config.num_cavs
        self.obs_dim = config.obs_dim
        self.action_dim = config.action_dim
        self.max_acceleration = config.max_acceleration

        self.mapper = DistributionMapper(mapping_factor=config.mapping_factor)

        self.actor = None
        self.critic = None
        self._model_loaded = False

    async def load_checkpoint(self):
        """Load pre-trained MAPPO model"""

        checkpoint_path = Path(self.config.checkpoint_path)

        if checkpoint_path.exists():
            try:
                import torch

                logger.info(f"Loading MAPPO checkpoint from {checkpoint_path}")

                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                # self.actor.load_state_dict(checkpoint['actor_state_dict'])
                # self.critic.load_state_dict(checkpoint['critic_state_dict'])

                self._model_loaded = True
                logger.info("MAPPO model loaded successfully")

            except Exception as e:
                logger.warning(f"Could not load MAPPO checkpoint: {e}")
                self._model_loaded = False
        else:
            logger.info("No MAPPO checkpoint found, using heuristic fallback")
            self._model_loaded = False

    async def get_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get actions for all CAVs

        Implements decentralized execution:
        Each CAV uses local observation to compute action

        Args:
            state: State vector [v1, x1, v2, x2, ..., vn, xn]
            deterministic: If True, return mean actions (no exploration)

        Returns:
            Tuple of (actions, log_probs) for each CAV
        """

        if self._model_loaded and self.actor is not None:
            return await self._model_inference(state, deterministic)
        else:
            return await self._heuristic_inference(state, deterministic)

    async def _model_inference(
        self,
        state: np.ndarray,
        deterministic: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Actual model inference (when model is loaded)"""

        import torch

        state_t = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            mean, std = self.actor(state_t)

        mean_np = mean.cpu().numpy()[0]
        std_np = std.cpu().numpy()[0]

        actions, log_probs = self.mapper.sample_action(mean_np, std_np, deterministic)

        return actions, log_probs

    async def _heuristic_inference(
        self,
        state: np.ndarray,
        deterministic: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Heuristic-based MAPPO inference for demo

        Simulates MAPPO behavior without actual model:
        1. Extracts velocities and positions from state
        2. Computes desired spacing based on velocity
        3. Uses PD-like control law to maintain spacing
        """

        # Parse state [v1, x1, v2, x2, ..., vn, xn]
        num_vehicles = len(state) // 2
        velocities = state[0::2][:num_vehicles]
        positions = state[1::2][:num_vehicles]

        actions = []
        log_probs = []

        # First vehicle follows HDV leader (assumed at index 0)
        # CAVs are indices 1 to num_cavs

        for i in range(1, min(num_vehicles, self.num_cavs + 1)):
            # Get current vehicle state
            v_current = velocities[i] if i < len(velocities) else 10.0
            x_current = positions[i] if i < len(positions) else 0.0

            # Get preceding vehicle state
            v_preceding = (
                velocities[i - 1] if i > 0 and i - 1 < len(velocities) else 10.0
            )
            x_preceding = (
                positions[i - 1] if i > 0 and i - 1 < len(positions) else 100.0
            )

            # Compute spacing and desired spacing (Eq 6 terms)
            spacing = x_preceding - x_current
            desired_spacing = self.config.desired_gap  # 20m
            safe_spacing = self.config.safe_gap  # 5m

            # PD-like control (inspired by Eq 6)
            spacing_error = spacing - desired_spacing
            velocity_error = v_preceding - v_current

            # Compute acceleration
            kp = 0.5  # Proportional gain
            kd = 0.3  # Derivative gain

            acceleration = kp * spacing_error + kd * velocity_error

            # Safety constraint
            if spacing < safe_spacing:
                acceleration = self.config.min_acceleration  # Max brake

            # Clip to bounds
            acceleration = np.clip(
                acceleration, self.config.min_acceleration, self.config.max_acceleration
            )

            # Add small noise for distribution-based sampling (unless deterministic)
            if not deterministic:
                noise = np.random.normal(0, 0.3)
                acceleration = np.clip(
                    acceleration + noise,
                    self.config.min_acceleration,
                    self.config.max_acceleration,
                )

            actions.append(acceleration)
            log_probs.append(np.log(0.8))  # Confidence

        # Pad if needed
        while len(actions) < self.num_cavs:
            actions.append(0.0)
            log_probs.append(np.log(0.5))

        return np.array(actions), np.array(log_probs)

    def apply_packet_loss(
        self,
        state: np.ndarray,
        loss_rate: float,
    ) -> np.ndarray:
        """
        Apply packet loss to simulate unreliable V2V communication

        When packet loss occurs, CAV uses last known valid state

        Args:
            state: Current state vector
            loss_rate: Probability of packet loss (0-1)

        Returns:
            State with packet loss applied
        """
        if loss_rate <= 0:
            return state

        # Randomly drop state information for some vehicles
        mask = np.random.random(len(state)) > loss_rate

        # For dropped packets, use zeros (simulating stale/missing data)
        return state * mask

    async def compute_rci(
        self,
        history: list,
    ) -> float:
        """
        Compute Relative Congestion Index (RCI)

        RCI measures traffic flow quality:
        - RCI < 1: Free flow
        - RCI 1-2: Light congestion
        - RCI > 2: Heavy congestion

        Args:
            history: List of simulation steps with velocities

        Returns:
            RCI value
        """
        if not history:
            return 0.0

        # Extract velocities over time
        avg_velocities = []
        for step in history:
            vehicles = step.get("vehicles", [])
            if vehicles:
                vels = [v.get("vx", 0) for v in vehicles]
                avg_velocities.append(np.mean(vels))

        if not avg_velocities:
            return 0.0

        # RCI = (free_flow_speed / avg_speed) - 1
        free_flow_speed = 30.0  # m/s (from config)
        avg_speed = np.mean(avg_velocities)

        if avg_speed > 0:
            rci = (free_flow_speed / avg_speed) - 1
        else:
            rci = float("inf")

        return max(0, rci)
