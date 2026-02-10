"""
Highway On-Ramp Merging (HORM) Environment - Section 4.1

High-fidelity simulation of a V2I-enabled highway merging scenario.

Features (as described in Section 4.1):
- Roadside Unit (RSU) for centralized coordination
- Mixed traffic with CAVs (controlled) and HDVs (rule-based)
- Kinematic bicycle model for CAVs
- IDM/MOBIL for HDVs
- Multi-level difficulty (merging levels 1-3)

The environment provides:
- Global state: Kinematics of all vehicles
- Local observations: Per-agent neighborhood information
- Multi-agent rewards: Based on velocity, safety, and efficiency
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import random

from .vehicle_models import (
    VehicleState,
    KinematicBicycleModel,
    IDMController,
    MOBILController,
    HDVController,
)


@dataclass
class Vehicle:
    """Complete vehicle representation."""

    id: int
    state: VehicleState
    is_cav: bool  # True for CAV, False for HDV
    on_ramp: bool  # True if on the on-ramp
    merged: bool = False  # True if successfully merged
    controller: Optional[HDVController] = None

    def __hash__(self):
        return hash(self.id)


@dataclass
class RoadConfig:
    """Road geometry configuration."""

    num_lanes: int = 3
    lane_width: float = 4.0
    road_length: float = 500.0

    # On-ramp configuration
    ramp_start: float = 100.0
    ramp_length: float = 100.0
    merge_zone_start: float = 200.0
    merge_zone_end: float = 300.0

    # Spawn zones
    main_spawn_x: float = 0.0
    ramp_spawn_x: float = 100.0


class HighwayMergingEnv(gym.Env):
    """
    Highway On-Ramp Merging Environment for ISDT training.

    This environment simulates a V2I-enabled highway merging scenario where
    a roadside unit (RSU) coordinates CAVs while HDVs follow human-like models.

    The environment supports three difficulty levels (merging levels) that
    increase traffic density, making coordination more challenging.

    Observation Space:
    - Global state: All vehicle kinematics (for RSU/centralized control)
    - Local observations: Per-agent view of nearby vehicles

    Action Space:
    - Steering: [-steer_max, steer_max]
    - Acceleration: [dec_min, acc_max]

    Reward (Section 4.1):
    - Positive: High velocity
    - Negative: Collisions, time on ramp, unsafe headway, lane deviation
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(
        self,
        num_cavs: int = 5,
        num_hdvs: int = 5,
        merging_level: int = 1,
        episode_length: int = 200,
        dt: float = 0.1,
        steer_max: float = 0.5,
        acc_max: float = 5.0,
        dec_min: float = -5.0,
        speed_limit: float = 30.0,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize environment.

        Args:
            num_cavs: Number of CAVs (controlled agents)
            num_hdvs: Number of HDVs (rule-based vehicles)
            merging_level: Difficulty level (1, 2, or 3)
            episode_length: Maximum steps per episode
            dt: Simulation timestep
            steer_max: Maximum steering angle
            acc_max: Maximum acceleration
            dec_min: Maximum deceleration (negative)
            speed_limit: Speed limit
            render_mode: Rendering mode
            seed: Random seed
        """
        super().__init__()

        self.num_cavs = num_cavs
        self.num_hdvs = num_hdvs
        self.merging_level = merging_level
        self.episode_length = episode_length
        self.dt = dt
        self.steer_max = steer_max
        self.acc_max = acc_max
        self.dec_min = dec_min
        self.speed_limit = speed_limit
        self.render_mode = render_mode

        # Road configuration
        self.road = RoadConfig()

        # Vehicle models
        self.bicycle_model = KinematicBicycleModel(
            max_steering=steer_max,
            max_acceleration=acc_max,
            max_deceleration=dec_min,
            max_speed=speed_limit * 1.2,
        )

        # Traffic density based on merging level
        self.traffic_density = {
            1: 0.1,  # Low density
            2: 0.2,  # Medium density
            3: 0.3,  # High density
        }[merging_level]

        # Observation and action dimensions
        self.obs_dim = 7  # [x, y, vx, vy, heading, lane, on_ramp]
        self.max_vehicles = num_cavs + num_hdvs + 10  # Extra for spawning
        self.global_state_dim = self.max_vehicles * self.obs_dim

        # Define spaces
        # Action space: (steering, acceleration) per agent
        self.action_space = spaces.Box(
            low=np.array(
                [[dec_min, -steer_max]] * num_cavs, dtype=np.float32
            ).flatten(),
            high=np.array(
                [[acc_max, steer_max]] * num_cavs, dtype=np.float32
            ).flatten(),
            dtype=np.float32,
        )

        # Observation space
        self.observation_space = spaces.Dict(
            {
                "global_state": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.global_state_dim,),
                    dtype=np.float32,
                ),
                "observations": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(num_cavs, self.obs_dim * 5),
                    dtype=np.float32,  # Self + 4 neighbors
                ),
            }
        )

        # Reward weights (Section 4.1)
        self.reward_weights = {
            "velocity": 1.0,
            "collision": -100.0,
            "ramp_time": -0.1,
            "headway": -1.0,
            "lane_center": -0.1,
            "merge_bonus": 10.0,
        }

        # Initialize state
        self.vehicles: List[Vehicle] = []
        self.cavs: List[Vehicle] = []
        self.hdvs: List[Vehicle] = []
        self.step_count = 0

        if seed is not None:
            self.seed(seed)

    def seed(self, seed: int):
        """Set random seed."""
        np.random.seed(seed)
        random.seed(seed)

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[Dict, Dict]:
        """
        Reset environment to initial state.

        Returns:
            Tuple of (observation, info)
        """
        if seed is not None:
            self.seed(seed)

        self.step_count = 0
        self.vehicles = []
        self.cavs = []
        self.hdvs = []

        # Spawn CAVs (some on main road, some on ramp)
        num_ramp_cavs = max(1, self.num_cavs // 2)
        num_main_cavs = self.num_cavs - num_ramp_cavs

        vehicle_id = 0

        # Spawn CAVs on main road
        for i in range(num_main_cavs):
            lane = np.random.randint(0, self.road.num_lanes)
            x = np.random.uniform(50, 150)
            y = self._lane_to_y(lane)
            speed = np.random.uniform(20, 28)

            state = VehicleState(
                x=x, y=y, vx=speed, vy=0, heading=0, length=4.5, width=1.8, lane=lane
            )
            vehicle = Vehicle(id=vehicle_id, state=state, is_cav=True, on_ramp=False)
            self.vehicles.append(vehicle)
            self.cavs.append(vehicle)
            vehicle_id += 1

        # Spawn CAVs on ramp
        for i in range(num_ramp_cavs):
            x = np.random.uniform(
                self.road.ramp_start, self.road.ramp_start + self.road.ramp_length * 0.5
            )
            y = self._lane_to_y(-1)  # Ramp lane
            speed = np.random.uniform(18, 25)

            state = VehicleState(
                x=x, y=y, vx=speed, vy=0, heading=0, length=4.5, width=1.8, lane=-1
            )
            vehicle = Vehicle(id=vehicle_id, state=state, is_cav=True, on_ramp=True)
            self.vehicles.append(vehicle)
            self.cavs.append(vehicle)
            vehicle_id += 1

        # Spawn HDVs on main road
        for i in range(self.num_hdvs):
            lane = np.random.randint(0, self.road.num_lanes)
            x = np.random.uniform(0, 200)
            y = self._lane_to_y(lane)
            speed = np.random.uniform(22, 30)

            state = VehicleState(
                x=x, y=y, vx=speed, vy=0, heading=0, length=4.5, width=1.8, lane=lane
            )
            controller = HDVController()
            vehicle = Vehicle(
                id=vehicle_id,
                state=state,
                is_cav=False,
                on_ramp=False,
                controller=controller,
            )
            self.vehicles.append(vehicle)
            self.hdvs.append(vehicle)
            vehicle_id += 1

        obs = self._get_observation()
        info = {"step": 0, "collisions": 0, "merges": 0}

        return obs, info

    def step(self, actions: np.ndarray) -> Tuple[Dict, np.ndarray, bool, bool, Dict]:
        """
        Execute one environment step.

        Args:
            actions: Actions for CAVs, shape (num_cavs, 2) or flattened

        Returns:
            Tuple of (observation, rewards, terminated, truncated, info)
        """
        self.step_count += 1

        # Reshape actions if flattened
        if actions.ndim == 1:
            actions = actions.reshape(self.num_cavs, 2)

        # Apply actions to CAVs
        for i, cav in enumerate(self.cavs):
            acceleration = actions[i, 0]
            steering = actions[i, 1]

            new_state = self.bicycle_model.step(
                cav.state, steering, acceleration, self.dt
            )

            # Handle lane changes and merging
            new_state = self._update_lane(cav, new_state)
            cav.state = new_state

        # Update HDVs using IDM/MOBIL
        all_states = [v.state for v in self.vehicles]
        for hdv in self.hdvs:
            accel, target_lane = hdv.controller.step(
                hdv.state, all_states, self.road.num_lanes, self.dt
            )

            # Simple lane change model
            if target_lane != hdv.state.lane:
                # Gradual steering towards target lane
                target_y = self._lane_to_y(target_lane)
                steering = np.clip(
                    (target_y - hdv.state.y) * 0.1, -self.steer_max, self.steer_max
                )
            else:
                # Stay centered in lane
                target_y = self._lane_to_y(hdv.state.lane)
                steering = np.clip(
                    (target_y - hdv.state.y) * 0.05,
                    -self.steer_max * 0.5,
                    self.steer_max * 0.5,
                )

            new_state = self.bicycle_model.step(hdv.state, steering, accel, self.dt)
            new_state = self._update_lane(hdv, new_state)
            hdv.state = new_state

        # Check collisions and compute rewards
        collisions = self._check_collisions()
        rewards = self._compute_rewards(collisions)

        # Spawn new vehicles (traffic generation)
        self._maybe_spawn_vehicles()

        # Remove vehicles that have exited
        self._remove_exited_vehicles()

        # Check termination
        terminated = any(c > 0 for c in collisions)  # End on collision
        truncated = self.step_count >= self.episode_length

        obs = self._get_observation()

        info = {
            "step": self.step_count,
            "collisions": sum(collisions),
            "merges": sum(1 for cav in self.cavs if cav.merged),
            "avg_speed": np.mean([cav.state.speed for cav in self.cavs]),
        }

        return obs, rewards, terminated, truncated, info

    def _get_observation(self) -> Dict:
        """
        Get current observation.

        Returns global state and per-agent local observations.
        """
        # Global state: all vehicle kinematics
        global_state = np.zeros(self.global_state_dim, dtype=np.float32)

        for i, vehicle in enumerate(self.vehicles):
            if i >= self.max_vehicles:
                break
            state = vehicle.state
            start_idx = i * self.obs_dim
            global_state[start_idx : start_idx + self.obs_dim] = [
                state.x / self.road.road_length,  # Normalize
                state.y / (self.road.num_lanes * self.road.lane_width),
                state.vx / self.speed_limit,
                state.vy / self.speed_limit,
                state.heading / np.pi,
                state.lane / self.road.num_lanes,
                float(vehicle.on_ramp),
            ]

        # Per-agent local observations
        observations = np.zeros((self.num_cavs, self.obs_dim * 5), dtype=np.float32)

        for i, cav in enumerate(self.cavs):
            # Self observation
            obs_self = self._get_vehicle_obs(cav)

            # Find 4 nearest neighbors
            neighbors = self._get_nearest_neighbors(cav, 4)

            observations[i, : self.obs_dim] = obs_self
            for j, neighbor in enumerate(neighbors):
                if neighbor is not None:
                    start = (j + 1) * self.obs_dim
                    observations[i, start : start + self.obs_dim] = (
                        self._get_vehicle_obs(neighbor)
                    )

        return {"global_state": global_state, "observations": observations}

    def _get_vehicle_obs(self, vehicle: Vehicle) -> np.ndarray:
        """Get normalized observation for a vehicle."""
        state = vehicle.state
        return np.array(
            [
                state.x / self.road.road_length,
                state.y / (self.road.num_lanes * self.road.lane_width),
                state.vx / self.speed_limit,
                state.vy / self.speed_limit,
                state.heading / np.pi,
                state.lane / self.road.num_lanes,
                float(vehicle.on_ramp),
            ],
            dtype=np.float32,
        )

    def _get_nearest_neighbors(self, ego: Vehicle, n: int) -> List[Optional[Vehicle]]:
        """Find n nearest vehicles to ego."""
        distances = []
        for v in self.vehicles:
            if v.id != ego.id:
                dist = np.sqrt(
                    (v.state.x - ego.state.x) ** 2 + (v.state.y - ego.state.y) ** 2
                )
                distances.append((dist, v))

        distances.sort(key=lambda x: x[0])

        result = [
            d[1] if i < len(distances) else None for i, d in enumerate(distances[:n])
        ]
        result.extend([None] * (n - len(result)))

        return result

    def _compute_rewards(self, collisions: List[int]) -> np.ndarray:
        """
        Compute rewards for each CAV.

        Reward structure (Section 4.1):
        - Velocity: Reward for maintaining high speed
        - Collision: Large penalty for collisions
        - Ramp time: Penalty for time spent on ramp
        - Headway: Penalty for unsafe following distance
        - Lane center: Penalty for deviation from lane center
        - Merge bonus: Reward for successful merge
        """
        rewards = np.zeros(self.num_cavs, dtype=np.float32)

        for i, cav in enumerate(self.cavs):
            state = cav.state

            # Velocity reward
            velocity_reward = (state.speed / self.speed_limit) * self.reward_weights[
                "velocity"
            ]

            # Collision penalty
            collision_penalty = collisions[i] * self.reward_weights["collision"]

            # Ramp time penalty
            ramp_penalty = 0
            if cav.on_ramp:
                ramp_penalty = self.reward_weights["ramp_time"]

            # Headway penalty
            headway_penalty = 0
            min_headway = self._get_min_headway(cav)
            if min_headway is not None and min_headway < 1.0:  # Less than 1 second
                headway_penalty = (1.0 - min_headway) * self.reward_weights["headway"]

            # Lane center penalty
            lane_center_penalty = 0
            if not cav.on_ramp:
                target_y = self._lane_to_y(state.lane)
                deviation = abs(state.y - target_y)
                lane_center_penalty = deviation * self.reward_weights["lane_center"]

            # Merge bonus
            merge_bonus = 0
            if cav.on_ramp and not cav.merged:
                # Check if just merged
                if state.lane >= 0:  # On main road
                    cav.merged = True
                    cav.on_ramp = False
                    merge_bonus = self.reward_weights["merge_bonus"]

            rewards[i] = (
                velocity_reward
                + collision_penalty
                + ramp_penalty
                + headway_penalty
                + lane_center_penalty
                + merge_bonus
            )

        return rewards

    def _get_min_headway(self, ego: Vehicle) -> Optional[float]:
        """Get minimum time headway to leading vehicle."""
        min_gap = float("inf")
        for v in self.vehicles:
            if v.id != ego.id and v.state.lane == ego.state.lane:
                if v.state.x > ego.state.x:
                    gap = v.state.x - ego.state.x - v.state.length
                    if gap < min_gap:
                        min_gap = gap

        if min_gap < float("inf") and ego.state.speed > 0:
            return min_gap / ego.state.speed
        return None

    def _check_collisions(self) -> List[int]:
        """Check for collisions involving CAVs."""
        collisions = [0] * self.num_cavs

        for i, cav in enumerate(self.cavs):
            for v in self.vehicles:
                if v.id != cav.id:
                    if self._vehicles_collide(cav, v):
                        collisions[i] = 1
                        break

        return collisions

    def _vehicles_collide(self, v1: Vehicle, v2: Vehicle) -> bool:
        """Check if two vehicles are colliding (simple box check)."""
        dx = abs(v1.state.x - v2.state.x)
        dy = abs(v1.state.y - v2.state.y)

        min_dx = (v1.state.length + v2.state.length) / 2
        min_dy = (v1.state.width + v2.state.width) / 2

        return dx < min_dx and dy < min_dy

    def _lane_to_y(self, lane: int) -> float:
        """Convert lane index to y position."""
        if lane < 0:  # On-ramp
            return -self.road.lane_width  # Below main road
        return (lane + 0.5) * self.road.lane_width

    def _update_lane(self, vehicle: Vehicle, state: VehicleState) -> VehicleState:
        """Update vehicle's lane based on y position."""
        if vehicle.on_ramp:
            # Check if merging into main road
            if state.x >= self.road.merge_zone_start and state.y > 0:
                state.lane = 0  # Merge into rightmost lane
                vehicle.on_ramp = False
            else:
                state.lane = -1
        else:
            # Determine lane from y position
            state.lane = int(state.y / self.road.lane_width)
            state.lane = np.clip(state.lane, 0, self.road.num_lanes - 1)

        return state

    def _maybe_spawn_vehicles(self):
        """Spawn new vehicles based on traffic density."""
        if np.random.random() < self.traffic_density * self.dt:
            # Spawn HDV on main road
            lane = np.random.randint(0, self.road.num_lanes)
            y = self._lane_to_y(lane)
            speed = np.random.uniform(22, 30)

            # Check if spawn location is clear
            spawn_clear = all(
                v.state.x > 20 or abs(v.state.y - y) > self.road.lane_width
                for v in self.vehicles
            )

            if spawn_clear and len(self.hdvs) < self.num_hdvs + 5:
                state = VehicleState(
                    x=0,
                    y=y,
                    vx=speed,
                    vy=0,
                    heading=0,
                    length=4.5,
                    width=1.8,
                    lane=lane,
                )
                vehicle = Vehicle(
                    id=len(self.vehicles) + 1000,
                    state=state,
                    is_cav=False,
                    on_ramp=False,
                    controller=HDVController(),
                )
                self.vehicles.append(vehicle)
                self.hdvs.append(vehicle)

    def _remove_exited_vehicles(self):
        """Remove vehicles that have exited the simulation area."""
        self.vehicles = [v for v in self.vehicles if v.state.x < self.road.road_length]
        self.hdvs = [v for v in self.hdvs if v in self.vehicles]
        # Keep CAVs even if they exit (for consistent agent count)

    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            self._render_text()
        return None

    def _render_text(self):
        """Simple text-based rendering."""
        print(f"\n=== Step {self.step_count} ===")
        print(f"CAVs: {len(self.cavs)}, HDVs: {len(self.hdvs)}")
        for cav in self.cavs:
            s = cav.state
            status = "RAMP" if cav.on_ramp else f"L{s.lane}"
            print(
                f"  CAV {cav.id}: x={s.x:.1f}, y={s.y:.1f}, "
                f"v={s.speed:.1f}, {status}"
            )


def make_highway_merging_env(config=None, **kwargs) -> HighwayMergingEnv:
    """Factory function to create environment."""
    if config is not None:
        return HighwayMergingEnv(
            num_cavs=config.num_agents,
            num_hdvs=config.max_hdvs,
            merging_level=config.merging_level,
            episode_length=config.episode_length,
            dt=config.dt,
            steer_max=config.steer_max,
            acc_max=config.acc_max,
            dec_min=config.dec_min,
            speed_limit=config.speed_limit,
        )
    return HighwayMergingEnv(**kwargs)


if __name__ == "__main__":
    print("Highway Merging Environment Test")
    print("=" * 60)

    env = HighwayMergingEnv(num_cavs=3, num_hdvs=3, merging_level=1)

    obs, info = env.reset()
    print(f"\nInitial state:")
    print(f"  Global state shape: {obs['global_state'].shape}")
    print(f"  Observations shape: {obs['observations'].shape}")

    # Run a few steps
    print("\nRunning simulation...")
    total_reward = 0
    for step in range(20):
        # Random actions
        actions = np.random.uniform(
            [env.dec_min, -env.steer_max],
            [env.acc_max, env.steer_max],
            size=(env.num_cavs, 2),
        ).astype(np.float32)

        obs, rewards, terminated, truncated, info = env.step(actions)
        total_reward += rewards.sum()

        if step % 10 == 0:
            print(
                f"  Step {step}: avg_reward={rewards.mean():.2f}, "
                f"avg_speed={info['avg_speed']:.1f}"
            )

        if terminated:
            print(f"  Episode terminated at step {step}")
            break

    print(f"\nTotal reward: {total_reward:.2f}")
    print("Environment test completed!")
