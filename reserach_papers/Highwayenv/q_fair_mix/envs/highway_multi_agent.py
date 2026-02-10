"""
Multi-Agent Highway Environment Wrapper
Implements the environment for twin-vehicles cooperative driving as described in:
"Multi-Agent RL-Based Decision Making for Twin-Vehicles Cooperative Driving"
"""

import gymnasium as gym
import highway_env
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import deque


class MultiAgentHighwayEnv:
    """
    Wrapper for highway-env to support 2 cooperative agents.

    Paper Reference:
    - Section IV.A: Problem Presentation
    - State Space: Hybrid observation (occupancy grid + vehicle state)
    - Action Space: {Left, Right, Lane-keeping}
    - Reward: R = R_v + R_lc + R_cor (Equations 5-8)
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Environment configuration dictionary
        """
        self.config = config
        self.num_agents = config["num_agents"]
        self.num_lanes = config["num_lanes"]

        # Create base highway environment
        self.env = gym.make("highway-v0", render_mode="rgb_array")

        # Configure environment
        self._configure_env()

        # Observation parameters
        self.grid_width = config["occupancy_grid"]["width"]
        self.grid_height = config["occupancy_grid"]["height"]
        self.cell_size = config["occupancy_grid"]["cell_size"]
        self.vehicle_state_dim = config["vehicle_state_dim"]

        # Reward parameters (Equations 5-8)
        self.alpha = config["reward"]["alpha"]  # Speed reward weight
        self.beta = config["reward"]["beta"]  # Lane change penalty
        self.sigma = config["reward"]["sigma"]  # Coordination weight
        self.expected_speed = config["reward"]["expected_speed"]
        self.max_speed = config["reward"]["max_speed"]
        self.expected_gap = config["reward"]["expected_gap"]

        # Track previous actions for lane change detection
        self.prev_actions = [2, 2]  # Start with IDLE (lane-keeping)

    def _configure_env(self):
        """Configure highway-env for multi-agent scenario"""
        self.env.config.update(
            {
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 15,
                    "features": ["presence", "x", "y", "vx", "vy", "heading"],
                    "absolute": False,
                    "normalize": False,
                },
                "action": {
                    "type": "DiscreteMetaAction",
                },
                "lanes_count": self.num_lanes,
                "vehicles_count": 50,  # Dense traffic
                "duration": 40,
                "vehicles_density": 2.0,
                "collision_reward": -1.0,
                "right_lane_reward": 0.0,
                "high_speed_reward": 0.0,
                "reward_speed_range": [20, 30],
                "offroad_terminal": True,
                "simulation_frequency": 15,
                "policy_frequency": 5,
            }
        )

    def reset(self) -> Tuple[Dict[int, np.ndarray], Dict]:
        """
        Reset environment for new episode.

        Returns:
            observations: Dict mapping agent_id to hybrid observation
            info: Additional information
        """
        obs, info = self.env.reset()

        # Get controlled vehicles (first 2 vehicles)
        self.controlled_vehicles = self.env.unwrapped.road.vehicles[: self.num_agents]

        # Reset previous actions
        self.prev_actions = [2, 2]  # IDLE

        # Create hybrid observations for each agent
        observations = {}
        for agent_id in range(self.num_agents):
            observations[agent_id] = self._get_hybrid_observation(agent_id)

        return observations, info

    def step(self, actions: Dict[int, int]) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        """
        Execute one step with joint actions.

        Args:
            actions: Dict mapping agent_id to action (0: Left, 1: Right, 2: Idle)

        Returns:
            observations: Next observations for each agent
            rewards: Rewards for each agent
            dones: Done flags
            truncated: Truncation flags
            infos: Additional information
        """
        # Convert actions to highway-env format
        # In highway-env: 0=LANE_LEFT, 1=IDLE, 2=LANE_RIGHT, 3=FASTER, 4=SLOWER
        # Our actions: 0=LANE_LEFT, 1=LANE_RIGHT, 2=IDLE
        action_mapping = {0: 0, 1: 2, 2: 1}  # Map to highway-env actions

        # Execute actions for both vehicles
        # Highway-env only supports single agent, so we need to hack this
        action_list = [action_mapping[actions[i]] for i in range(self.num_agents)]

        # Store velocities before step for reward calculation
        prev_velocities = [v.velocity for v in self.controlled_vehicles]
        prev_positions = [v.position for v in self.controlled_vehicles]

        # Execute primary agent action
        obs, _, terminated, truncated, info = self.env.step(action_list[0])

        # Manually execute second agent action (hack for multi-agent)
        if len(self.controlled_vehicles) > 1:
            second_vehicle = self.controlled_vehicles[1]
            if action_list[1] == 0:  # LANE_LEFT
                second_vehicle.target_lane_index = max(0, second_vehicle.lane_index - 1)
            elif action_list[1] == 2:  # LANE_RIGHT
                second_vehicle.target_lane_index = min(
                    self.num_lanes - 1, second_vehicle.lane_index + 1
                )

        # Get new observations
        observations = {}
        for agent_id in range(self.num_agents):
            observations[agent_id] = self._get_hybrid_observation(agent_id)

        # Calculate custom rewards (Equations 5-8)
        rewards = self._calculate_rewards(actions, prev_velocities, prev_positions)

        # Check collisions and termination
        dones = {}
        truncateds = {}
        infos = {}

        for agent_id in range(self.num_agents):
            vehicle = self.controlled_vehicles[agent_id]
            dones[agent_id] = terminated or vehicle.crashed
            truncateds[agent_id] = truncated
            infos[agent_id] = {"crashed": vehicle.crashed}

        # Update previous actions
        self.prev_actions = [actions[i] for i in range(self.num_agents)]

        return observations, rewards, dones, truncateds, infos

    def _get_hybrid_observation(self, agent_id: int) -> Dict[str, np.ndarray]:
        """
        Create hybrid observation for an agent.

        Paper Reference: Section IV.A.1 - State Space
        - Occupancy Grid: 2D matrix with collision times
        - Vehicle State: (x, y, vx, vy, delta_heading)

        Args:
            agent_id: ID of the agent (0 or 1)

        Returns:
            Dictionary with 'grid' and 'state' keys
        """
        vehicle = self.controlled_vehicles[agent_id]

        # 1. Create Occupancy Grid (Figure 2 from paper)
        occupancy_grid = self._create_occupancy_grid(vehicle)

        # 2. Get vehicle state vector
        # Relative to agent's own state
        coop_vehicle_idx = 1 - agent_id  # The other cooperative vehicle
        coop_vehicle = self.controlled_vehicles[coop_vehicle_idx]

        # State: (x, y, vx, vy, delta_heading)
        relative_x = coop_vehicle.position[0] - vehicle.position[0]
        relative_y = coop_vehicle.position[1] - vehicle.position[1]
        relative_vx = coop_vehicle.velocity[0] - vehicle.velocity[0]
        relative_vy = coop_vehicle.velocity[1] - vehicle.velocity[1]
        delta_heading = coop_vehicle.heading - vehicle.heading

        vehicle_state = np.array(
            [relative_x, relative_y, relative_vx, relative_vy, delta_heading],
            dtype=np.float32,
        )

        return {"grid": occupancy_grid, "state": vehicle_state}

    def _create_occupancy_grid(self, vehicle) -> np.ndarray:
        """
        Create occupancy grid around the vehicle.

        Paper Reference: Figure 2 - "Local observations in the form of occupied grid map"
        - Grid cells occupied by vehicles: collision time value
        - Empty cells: value of 1

        Args:
            vehicle: The ego vehicle

        Returns:
            2D numpy array of shape (grid_height, grid_width)
        """
        grid = np.ones((self.grid_height, self.grid_width), dtype=np.float32)

        # Get all nearby vehicles
        nearby_vehicles = self.env.unwrapped.road.close_vehicles_to(
            vehicle, distance=self.grid_width * self.cell_size / 2
        )

        # Vehicle position in world coordinates
        ego_x, ego_y = vehicle.position

        # Fill grid with collision times
        for v in nearby_vehicles:
            if v is vehicle:
                continue  # Skip ego vehicle

            # Relative position
            rel_x = v.position[0] - ego_x
            rel_y = v.position[1] - ego_y

            # Convert to grid coordinates
            grid_x = int((rel_x / self.cell_size) + self.grid_width / 2)
            grid_y = int((rel_y / self.cell_size) + self.grid_height / 2)

            # Check bounds
            if 0 <= grid_x < self.grid_width and 0 <= grid_y < self.grid_height:
                # Calculate collision time (simplified)
                # Time = distance / relative_velocity
                rel_velocity = np.linalg.norm(v.velocity - vehicle.velocity)
                distance = np.linalg.norm([rel_x, rel_y])

                if rel_velocity > 0.1:
                    collision_time = distance / rel_velocity
                    # Normalize to [0, 1] range (assuming max time horizon of 10s)
                    grid[grid_y, grid_x] = min(1.0, collision_time / 10.0)
                else:
                    grid[grid_y, grid_x] = 0.5  # Stationary vehicle

        return grid

    def _calculate_rewards(
        self,
        actions: Dict[int, int],
        prev_velocities: List[np.ndarray],
        prev_positions: List[np.ndarray],
    ) -> Dict[int, float]:
        """
        Calculate reward for each agent.

        Paper Reference: Equations 5-8
        R = R_v + R_lc + R_cor

        Args:
            actions: Current actions
            prev_velocities: Velocities before action
            prev_positions: Positions before action

        Returns:
            Dictionary mapping agent_id to reward
        """
        rewards = {}

        # Get current velocities
        velocities = [np.linalg.norm(v.velocity) for v in self.controlled_vehicles]
        avg_velocity = np.mean(velocities)

        # Get lane information
        lanes = [v.lane_index for v in self.controlled_vehicles]
        lane_std = np.std(lanes)

        # Get gap between vehicles
        positions = [v.position for v in self.controlled_vehicles]
        gap = np.linalg.norm(positions[0] - positions[1])
        normalized_gap = abs(gap - self.expected_gap) / self.expected_gap

        for agent_id in range(self.num_agents):
            # R_v: Speed reward (Equation 6)
            R_v = self.alpha * (avg_velocity - self.expected_speed)

            # R_lc: Lane change penalty (Equation 7)
            R_lc = 0.0
            if actions[agent_id] != 2:  # Not IDLE (lane change)
                R_lc = self.beta * (velocities[agent_id] / self.max_speed)

            # R_cor: Coordination reward (Equation 8)
            # Penalize if not in same lane or not at expected gap
            R_cor = self.sigma * (lane_std + normalized_gap)

            # Total reward (Equation 5)
            total_reward = R_v + R_lc + R_cor

            # Add collision penalty
            if self.controlled_vehicles[agent_id].crashed:
                total_reward -= 1.0

            rewards[agent_id] = float(total_reward)

        return rewards

    def render(self):
        """Render the environment"""
        return self.env.render()

    def close(self):
        """Close the environment"""
        self.env.close()

    @property
    def action_space(self):
        """Action space for each agent: {0: Left, 1: Right, 2: Idle}"""
        return gym.spaces.Discrete(3)

    @property
    def observation_space(self):
        """Hybrid observation space"""
        return gym.spaces.Dict(
            {
                "grid": gym.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.grid_height, self.grid_width),
                    dtype=np.float32,
                ),
                "state": gym.spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.vehicle_state_dim,),
                    dtype=np.float32,
                ),
            }
        )
