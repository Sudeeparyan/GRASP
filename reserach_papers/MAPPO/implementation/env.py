"""
CAV Platoon Environment with Packet Loss Simulation
Gymnasium wrapper for SUMO simulation

Based on:
- Section 3.1: Environment Model (packet loss logic)
- Section 3.2.1: State, Action, Reward definitions
- Section 4.1: Evaluation Scenario

Key features:
- Sample and Hold packet loss mechanism (Section 3.1)
- Reward function from Equation 6
- State representation from Equation 1
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any, List
import os
import sys

# Try to import SUMO libraries
SUMO_AVAILABLE = False
try:
    import traci
    import sumolib

    SUMO_AVAILABLE = True
except ImportError:
    print("Warning: SUMO/TraCI not available. Using mock simulation.")

from config import Config, get_config


class PacketLossSimulator:
    """
    Implements the 'Sample and Hold' packet loss mechanism from Section 3.1

    When packet loss occurs, the agent sees the last successfully received state vector.
    This simulates realistic V2V communication where information may be outdated.
    """

    def __init__(self, num_vehicles: int, packet_loss_rate: float = 0.1):
        """
        Initialize packet loss simulator

        Args:
            num_vehicles: Total number of vehicles in platoon
            packet_loss_rate: Probability of packet loss (0.1, 0.3, 0.5 per Section 4.3)
        """
        self.num_vehicles = num_vehicles
        self.packet_loss_rate = packet_loss_rate

        # Buffer to store last valid state for each vehicle (Section 3.1)
        # Format: [velocity, position] for each vehicle
        self.last_valid_states: Dict[str, np.ndarray] = {}

    def set_packet_loss_rate(self, rate: float):
        """Update packet loss rate"""
        self.packet_loss_rate = rate

    def initialize_states(self, vehicle_states: Dict[str, np.ndarray]):
        """
        Initialize last valid states with current data

        Args:
            vehicle_states: Dict mapping vehicle_id to [velocity, position]
        """
        for veh_id, state in vehicle_states.items():
            self.last_valid_states[veh_id] = state.copy()

    def apply_packet_loss(
        self, current_states: Dict[str, np.ndarray], receiving_vehicle: str
    ) -> Dict[str, np.ndarray]:
        """
        Apply packet loss to incoming state information

        From Section 3.1:
        "If the state vector for vehicle i is represented as v_i = [v_{i,1}, v_{i,2}, ..., v_{i,N}],
        where each v_{i,j} is the state information from vehicle i-j, the vector updates
        based on the last successfully received data before a packet loss occurs."

        Args:
            current_states: Current true states of all vehicles
            receiving_vehicle: Vehicle ID that is receiving the data

        Returns:
            Dict of states after applying packet loss (may contain stale data)
        """
        observed_states = {}

        for veh_id, true_state in current_states.items():
            # Determine if packet is lost (random per Section 3.1)
            if np.random.random() < self.packet_loss_rate:
                # Packet lost: use last valid state (Sample and Hold)
                if veh_id in self.last_valid_states:
                    observed_states[veh_id] = self.last_valid_states[veh_id].copy()
                else:
                    # First time, use current state
                    observed_states[veh_id] = true_state.copy()
                    self.last_valid_states[veh_id] = true_state.copy()
            else:
                # Packet received successfully: update last valid state
                observed_states[veh_id] = true_state.copy()
                self.last_valid_states[veh_id] = true_state.copy()

        return observed_states

    def reset(self):
        """Reset packet loss simulator state"""
        self.last_valid_states.clear()


class CAVPlatoonEnv(gym.Env):
    """
    Gymnasium environment for CAV platoon longitudinal control

    Based on:
    - Section 3.1: Environment Model
    - Section 3.2.1: DRL Design (state, action, reward)
    - Section 4.1: Evaluation Scenario

    Features:
    - Mixed traffic: HDVs (Krauss model) + CAVs (RL controlled)
    - Packet loss simulation with Sample-and-Hold
    - Reward function from Equation 6
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        config: Optional[Config] = None,
        use_sumo: bool = True,
        render_mode: Optional[str] = None,
        packet_loss_rate: float = 0.1,
    ):
        """
        Initialize CAV Platoon Environment

        Args:
            config: Configuration object
            use_sumo: Whether to use real SUMO simulation
            render_mode: Rendering mode
            packet_loss_rate: Packet loss rate for V2V communication
        """
        super().__init__()

        self.config = config if config else get_config()
        self.use_sumo = use_sumo and SUMO_AVAILABLE
        self.render_mode = render_mode

        # Environment parameters from config
        self.num_cavs = self.config.env.num_cavs
        self.num_hdvs = self.config.env.num_hdvs
        self.total_vehicles = self.config.env.total_vehicles
        self.max_velocity = self.config.env.max_velocity
        self.min_velocity = self.config.env.min_velocity
        self.max_acceleration = self.config.env.max_acceleration
        self.min_acceleration = self.config.env.min_acceleration
        self.step_size = self.config.env.step_size
        self.max_steps = self.config.env.total_steps

        # Reward function parameters (Eq 6)
        self.w1 = self.config.reward.w1  # Weight for distance deviation
        self.w2 = self.config.reward.w2  # Weight for safety violation
        self.desired_gap = self.config.env.desired_gap
        self.safe_gap = self.config.env.safe_gap

        # Packet loss simulator (Section 3.1)
        self.packet_loss = PacketLossSimulator(self.total_vehicles, packet_loss_rate)

        # Vehicle IDs
        self.hdv_ids = ["vehx"]  # Leader HDV
        self.cav_ids = [f"veh{i}" for i in range(self.num_cavs)]  # CAV followers
        self.all_vehicle_ids = self.hdv_ids + self.cav_ids

        # Define observation space (Eq 1)
        # State: [v_1, x_1, v_2, x_2, ..., v_n, x_n] for all vehicles
        # Per vehicle: velocity (0-30 m/s), position (0-10000 m)
        obs_dim = self.total_vehicles * 2  # velocity + position per vehicle
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0] * self.total_vehicles, dtype=np.float32),
            high=np.array(
                [self.max_velocity, 10000.0] * self.total_vehicles, dtype=np.float32
            ),
            dtype=np.float32,
        )

        # Define action space for CAVs (Eq 2)
        # Action: acceleration for each CAV in [-3, 3] m/s²
        self.action_space = spaces.Box(
            low=np.array([self.min_acceleration] * self.num_cavs, dtype=np.float32),
            high=np.array([self.max_acceleration] * self.num_cavs, dtype=np.float32),
            dtype=np.float32,
        )

        # Simulation state
        self.current_step = 0
        self.sumo_running = False
        self.sumo_connection_label = "default"

        # State tracking
        self.vehicle_states: Dict[str, np.ndarray] = {}  # True states
        self.observed_states: Dict[str, np.ndarray] = {}  # After packet loss

        # History for metrics
        self.velocity_history: List[Dict[str, float]] = []
        self.acceleration_history: List[Dict[str, float]] = []
        self.spacing_history: List[Dict[str, float]] = []
        self.reward_history: List[float] = []

    def _get_sumo_binary(self) -> str:
        """Get SUMO binary path"""
        if "SUMO_HOME" in os.environ:
            if self.render_mode == "human":
                return os.path.join(os.environ["SUMO_HOME"], "bin", "sumo-gui")
            else:
                return os.path.join(os.environ["SUMO_HOME"], "bin", "sumo")
        else:
            return "sumo-gui" if self.render_mode == "human" else "sumo"

    def _start_sumo(self):
        """Start SUMO simulation"""
        if not self.use_sumo:
            return

        sumo_binary = self._get_sumo_binary()
        sumo_config = os.path.join(
            self.config.env.sumo_config_path, "simulation.sumocfg"
        )

        sumo_cmd = [
            sumo_binary,
            "-c",
            sumo_config,
            "--step-length",
            str(self.step_size),
            "--collision.action",
            "warn",
            "--time-to-teleport",
            "-1",
        ]

        traci.start(sumo_cmd, label=self.sumo_connection_label)
        self.sumo_running = True

    def _stop_sumo(self):
        """Stop SUMO simulation"""
        if self.sumo_running and self.use_sumo:
            try:
                traci.close()
            except:
                pass
            self.sumo_running = False

    def _get_vehicle_state(self, veh_id: str) -> np.ndarray:
        """Get current state [velocity, position] for a vehicle"""
        if self.use_sumo and self.sumo_running:
            velocity = traci.vehicle.getSpeed(veh_id)
            position = traci.vehicle.getPosition(veh_id)[0]  # x position
            return np.array([velocity, position], dtype=np.float32)
        else:
            # Mock state for testing without SUMO
            return self.vehicle_states.get(
                veh_id,
                np.array([self.config.env.initial_velocity, 0.0], dtype=np.float32),
            )

    def _get_all_vehicle_states(self) -> Dict[str, np.ndarray]:
        """Get states for all vehicles"""
        states = {}
        for veh_id in self.all_vehicle_ids:
            states[veh_id] = self._get_vehicle_state(veh_id)
        return states

    def _apply_actions(self, actions: np.ndarray):
        """
        Apply acceleration actions to CAVs

        Args:
            actions: Array of accelerations for each CAV
        """
        if self.use_sumo and self.sumo_running:
            for i, cav_id in enumerate(self.cav_ids):
                # Get current velocity
                current_vel = traci.vehicle.getSpeed(cav_id)
                # Calculate new velocity based on acceleration
                new_vel = current_vel + actions[i] * self.step_size
                # Clip to valid range
                new_vel = np.clip(new_vel, self.min_velocity, self.max_velocity)
                # Apply to SUMO
                traci.vehicle.setSpeed(cav_id, new_vel)
        else:
            # Mock application for testing
            for i, cav_id in enumerate(self.cav_ids):
                if cav_id in self.vehicle_states:
                    current_vel = self.vehicle_states[cav_id][0]
                    new_vel = current_vel + actions[i] * self.step_size
                    new_vel = np.clip(new_vel, self.min_velocity, self.max_velocity)
                    # Update position based on velocity
                    new_pos = self.vehicle_states[cav_id][1] + new_vel * self.step_size
                    self.vehicle_states[cav_id] = np.array(
                        [new_vel, new_pos], dtype=np.float32
                    )

    def _compute_spacing(self, cav_id: str) -> float:
        """
        Compute distance to preceding vehicle for a CAV (using observed states)

        Args:
            cav_id: Vehicle ID

        Returns:
            Distance to preceding vehicle (d_i^t in Eq 6)
        """
        cav_idx = self.cav_ids.index(cav_id)

        # Get position of this CAV
        cav_pos = self.observed_states[cav_id][1]

        # Get position of preceding vehicle
        if cav_idx == 0:
            # First CAV follows the HDV leader
            preceding_id = self.hdv_ids[0]
        else:
            # Other CAVs follow the CAV ahead
            preceding_id = self.cav_ids[cav_idx - 1]

        preceding_pos = self.observed_states[preceding_id][1]

        # Distance is the difference (preceding is ahead, so higher position)
        spacing = preceding_pos - cav_pos

        return spacing

    def _compute_true_spacing(self, cav_id: str) -> float:
        """
        Compute true distance to preceding vehicle (using actual states, not observed)
        Used for collision detection.

        Args:
            cav_id: Vehicle ID

        Returns:
            True distance to preceding vehicle
        """
        cav_idx = self.cav_ids.index(cav_id)

        # Get true position of this CAV
        cav_pos = self.vehicle_states[cav_id][1]

        # Get true position of preceding vehicle
        if cav_idx == 0:
            preceding_id = self.hdv_ids[0]
        else:
            preceding_id = self.cav_ids[cav_idx - 1]

        preceding_pos = self.vehicle_states[preceding_id][1]

        return preceding_pos - cav_pos

    def _compute_reward(self) -> float:
        """
        Compute reward using Equation 6 from the paper

        r(s_i^t) = Σ(-w1 * |d_i^t - d_desired| - w2 * max(0, d_safe - d_i^t))

        The original paper equation shows:
        r(s_i^t) = Σ(w1 * |d_i^t - d_desired| - w2 * max(0, d_safe - d_i^t))

        However, for reward maximization, we negate the distance term:
        - First term: penalty for deviation from desired spacing (negative)
        - Second term: penalty for unsafe spacing violation (negative)

        Both components are penalties that should be minimized, so reward is negative.

        Returns:
            Total reward for all CAVs
        """
        total_reward = 0.0

        for cav_id in self.cav_ids:
            # Get spacing to preceding vehicle
            d_i = self._compute_spacing(cav_id)

            # Distance deviation penalty (Eq 6 - first term)
            # We want to minimize |d_i - d_desired|, so this contributes negatively
            distance_penalty = self.w1 * abs(d_i - self.desired_gap)

            # Safety violation penalty (Eq 6 - second term)
            # Only applies when d_i < d_safe (vehicle too close)
            safety_penalty = self.w2 * max(0, self.safe_gap - d_i)

            # Reward = negative of penalties (maximize reward = minimize penalties)
            cav_reward = -(distance_penalty + safety_penalty)
            total_reward += cav_reward

        return total_reward

    def _state_to_observation(self) -> np.ndarray:
        """
        Convert vehicle states to observation array (Eq 1)

        State format: [v_1, x_1, v_2, x_2, ..., v_n, x_n]

        Returns:
            Flattened observation array
        """
        obs = []
        # Add HDV state first (leader)
        for hdv_id in self.hdv_ids:
            state = self.observed_states.get(hdv_id, np.zeros(2))
            obs.extend(state)
        # Add CAV states
        for cav_id in self.cav_ids:
            state = self.observed_states.get(cav_id, np.zeros(2))
            obs.extend(state)

        return np.array(obs, dtype=np.float32)

    def _record_metrics(self, actions: np.ndarray, reward: float):
        """Record metrics for visualization"""
        # Velocity
        velocities = {
            veh_id: self.vehicle_states[veh_id][0] for veh_id in self.all_vehicle_ids
        }
        self.velocity_history.append(velocities)

        # Acceleration (from actions for CAVs)
        accelerations = {}
        for i, cav_id in enumerate(self.cav_ids):
            accelerations[cav_id] = actions[i]
        self.acceleration_history.append(accelerations)

        # Spacing - use TRUE spacing for metrics (collision detection)
        spacings = {}
        for cav_id in self.cav_ids:
            spacings[cav_id] = self._compute_true_spacing(cav_id)
        self.spacing_history.append(spacings)

        # Reward
        self.reward_history.append(reward)

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment

        Args:
            seed: Random seed
            options: Additional options

        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        # Stop existing simulation
        self._stop_sumo()

        # Reset state tracking
        self.current_step = 0
        self.vehicle_states.clear()
        self.observed_states.clear()
        self.packet_loss.reset()

        # Clear history
        self.velocity_history.clear()
        self.acceleration_history.clear()
        self.spacing_history.clear()
        self.reward_history.clear()

        if self.use_sumo:
            # Start new SUMO simulation
            self._start_sumo()
            # Run a few steps to initialize
            for _ in range(10):
                traci.simulationStep()
            # Get initial states
            self.vehicle_states = self._get_all_vehicle_states()
        else:
            # Initialize mock states based on Section 4.1
            initial_vel = self.config.env.initial_velocity
            initial_gap = self.config.env.initial_gap

            # HDV leader position
            leader_pos = (self.num_cavs + 1) * initial_gap + 100
            self.vehicle_states[self.hdv_ids[0]] = np.array(
                [initial_vel, leader_pos], dtype=np.float32
            )

            # CAV positions (following)
            for i, cav_id in enumerate(self.cav_ids):
                pos = leader_pos - (i + 1) * initial_gap
                self.vehicle_states[cav_id] = np.array(
                    [initial_vel, pos], dtype=np.float32
                )

        # Initialize packet loss with current states
        self.packet_loss.initialize_states(self.vehicle_states)

        # Apply packet loss for initial observation
        self.observed_states = self.packet_loss.apply_packet_loss(
            self.vehicle_states, self.cav_ids[0]  # From perspective of first CAV
        )

        observation = self._state_to_observation()
        info = {
            "step": self.current_step,
            "vehicle_states": self.vehicle_states.copy(),
            "packet_loss_rate": self.packet_loss.packet_loss_rate,
        }

        return observation, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one environment step

        Args:
            action: Acceleration values for each CAV

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Clip actions to valid range
        action = np.clip(action, self.min_acceleration, self.max_acceleration)

        # Apply actions to CAVs
        self._apply_actions(action)

        # Advance simulation
        if self.use_sumo and self.sumo_running:
            traci.simulationStep()
            # Update HDV state (it moves automatically via Krauss model)
            self.vehicle_states = self._get_all_vehicle_states()
        else:
            # Mock HDV behavior (simple random acceleration like Krauss)
            hdv_id = self.hdv_ids[0]
            hdv_state = self.vehicle_states[hdv_id]
            # Add random acceleration (sigma=0.7 behavior)
            hdv_accel = np.random.normal(0, self.config.env.hdv_sigma)
            hdv_accel = np.clip(hdv_accel, self.min_acceleration, self.max_acceleration)
            new_hdv_vel = hdv_state[0] + hdv_accel * self.step_size
            new_hdv_vel = np.clip(new_hdv_vel, self.min_velocity, self.max_velocity)
            new_hdv_pos = hdv_state[1] + new_hdv_vel * self.step_size
            self.vehicle_states[hdv_id] = np.array(
                [new_hdv_vel, new_hdv_pos], dtype=np.float32
            )

        self.current_step += 1

        # Apply packet loss to observations (Section 3.1)
        self.observed_states = self.packet_loss.apply_packet_loss(
            self.vehicle_states, self.cav_ids[0]
        )

        # Compute reward (Eq 6)
        reward = self._compute_reward()

        # Record metrics
        self._record_metrics(action, reward)

        # Check termination
        terminated = False
        truncated = self.current_step >= self.max_steps

        # Check for collision using TRUE spacing (not observed)
        # A collision occurs when true spacing is negative (vehicles overlapped)
        for cav_id in self.cav_ids:
            true_spacing = self._compute_true_spacing(cav_id)
            if true_spacing < 0:  # Actual collision
                terminated = True
                reward -= 1000  # Large penalty for collision
                break

        observation = self._state_to_observation()
        info = {
            "step": self.current_step,
            "vehicle_states": self.vehicle_states.copy(),
            "observed_states": self.observed_states.copy(),
            "spacings": {cav: self._compute_spacing(cav) for cav in self.cav_ids},
            "true_spacings": {
                cav: self._compute_true_spacing(cav) for cav in self.cav_ids
            },
            "reward": reward,
        }

        return observation, reward, terminated, truncated, info

    def get_individual_observations(self) -> Dict[str, np.ndarray]:
        """
        Get individual observations for each CAV agent
        Used for decentralized execution in MAPPO

        Returns:
            Dict mapping CAV ID to its local observation
        """
        observations = {}
        for cav_id in self.cav_ids:
            # Local observation includes this CAV's state and observed states of others
            observations[cav_id] = self._state_to_observation()
        return observations

    def get_global_state(self) -> np.ndarray:
        """
        Get global state for centralized critic in MAPPO

        Returns:
            Full state vector including all true states
        """
        state = []
        for veh_id in self.all_vehicle_ids:
            state.extend(self.vehicle_states.get(veh_id, np.zeros(2)))
        return np.array(state, dtype=np.float32)

    def set_packet_loss_rate(self, rate: float):
        """Update packet loss rate for experiments"""
        self.packet_loss.set_packet_loss_rate(rate)

    def render(self):
        """Render the environment"""
        if self.render_mode == "human" and self.use_sumo:
            # SUMO-GUI handles rendering
            pass
        elif self.render_mode == "rgb_array":
            # Return an image representation
            # TODO: Implement matplotlib-based rendering
            pass

    def close(self):
        """Clean up resources"""
        self._stop_sumo()

    def get_metrics(self) -> Dict[str, Any]:
        """Get recorded metrics for analysis"""
        return {
            "velocity_history": self.velocity_history,
            "acceleration_history": self.acceleration_history,
            "spacing_history": self.spacing_history,
            "reward_history": self.reward_history,
            "total_reward": sum(self.reward_history),
        }


# Factory function for easy environment creation
def make_cav_env(
    packet_loss_rate: float = 0.1,
    use_sumo: bool = True,
    render_mode: Optional[str] = None,
    config: Optional[Config] = None,
) -> CAVPlatoonEnv:
    """
    Create a CAV platoon environment

    Args:
        packet_loss_rate: Packet loss rate (0.1, 0.3, 0.5)
        use_sumo: Whether to use SUMO simulation
        render_mode: Rendering mode
        config: Configuration object

    Returns:
        CAVPlatoonEnv instance
    """
    return CAVPlatoonEnv(
        config=config,
        use_sumo=use_sumo,
        render_mode=render_mode,
        packet_loss_rate=packet_loss_rate,
    )


if __name__ == "__main__":
    # Test environment
    print("Testing CAV Platoon Environment...")

    # Create environment (mock mode for testing)
    env = make_cav_env(packet_loss_rate=0.1, use_sumo=False)

    # Reset
    obs, info = env.reset(seed=42)
    print(f"Initial observation shape: {obs.shape}")
    print(f"Initial observation: {obs}")

    # Run a few steps
    total_reward = 0
    for i in range(10):
        # Random actions
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"Step {i+1}: reward={reward:.2f}, spacings={info['spacings']}")

        if terminated or truncated:
            break

    print(f"\nTotal reward: {total_reward:.2f}")
    env.close()
