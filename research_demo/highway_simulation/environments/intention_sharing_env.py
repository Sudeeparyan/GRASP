"""
Intention-Sharing Environment Wrapper for HighwayEnv
Extends HighwayEnv with V2V communication and intention broadcasting
"""

import numpy as np
import gymnasium as gym
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
import logging
import sys
import os

# Add highway_env to path if needed
highway_env_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "ADK",
    "HighwayEnv-master",
    "HighwayEnv-master",
)
if os.path.exists(highway_env_path):
    sys.path.insert(0, highway_env_path)

import highway_env
from highway_env.envs import HighwayEnv
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.behavior import IDMVehicle

logger = logging.getLogger(__name__)


@dataclass
class IntentionMessage:
    """V2V Intention broadcast message"""

    vehicle_id: str
    timestamp: float
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    heading: float
    intended_action: str  # "accelerate", "brake", "maintain", "lane_left", "lane_right"
    target_lane: Optional[int] = None
    confidence: float = 1.0
    predicted_trajectory: List[Tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "timestamp": self.timestamp,
            "position": {"x": self.position[0], "y": self.position[1]},
            "velocity": {"vx": self.velocity[0], "vy": self.velocity[1]},
            "heading": self.heading,
            "intended_action": self.intended_action,
            "target_lane": self.target_lane,
            "confidence": self.confidence,
            "predicted_trajectory": [
                {"x": p[0], "y": p[1]} for p in self.predicted_trajectory
            ],
        }


@dataclass
class SafetyMetrics:
    """Safety metrics for simulation comparison"""

    collisions: int = 0
    near_misses: int = 0
    emergency_brakes: int = 0
    successful_avoidances: int = 0
    min_ttc: float = float("inf")  # Minimum Time-to-Collision observed
    min_distance: float = float("inf")  # Minimum distance to other vehicle
    avg_safety_margin: float = 0.0
    collision_risk_events: int = 0  # Times TTC < 2 seconds

    def collision_rate(self, total_steps: int) -> float:
        """Calculate collision rate per 100 steps"""
        return (self.collisions / max(total_steps, 1)) * 100

    def safety_score(self) -> float:
        """Calculate overall safety score (0-100)"""
        if self.collisions > 0:
            return 0.0
        score = 100.0
        score -= self.near_misses * 5
        score -= self.collision_risk_events * 2
        score += self.successful_avoidances * 3
        return max(0.0, min(100.0, score))


@dataclass
class CAVehicle:
    """Connected Autonomous Vehicle state"""

    id: str
    vehicle_ref: Any  # Reference to HighwayEnv vehicle object
    is_controlled: bool = True
    is_ai_controlled: bool = True  # New: distinguishes AI vs rule-based
    intention_history: deque = field(default_factory=lambda: deque(maxlen=10))
    received_intentions: Dict[str, IntentionMessage] = field(default_factory=dict)
    last_decision: Optional[Dict] = None
    collision_avoided: int = 0  # Track successful collision avoidances

    @property
    def position(self) -> Tuple[float, float]:
        return (self.vehicle_ref.position[0], self.vehicle_ref.position[1])

    @property
    def velocity(self) -> Tuple[float, float]:
        return (self.vehicle_ref.velocity[0], self.vehicle_ref.velocity[1])

    @property
    def heading(self) -> float:
        return self.vehicle_ref.heading

    @property
    def lane_index(self) -> int:
        return (
            self.vehicle_ref.lane_index[2]
            if hasattr(self.vehicle_ref, "lane_index")
            else 0
        )

    @property
    def speed(self) -> float:
        return self.vehicle_ref.speed

    def get_state_dict(self) -> Dict[str, Any]:
        """Get vehicle state as dictionary for LLM prompt"""
        return {
            "id": self.id,
            "x": float(self.position[0]),
            "y": float(self.position[1]),
            "vx": float(self.velocity[0]),
            "vy": float(self.velocity[1]),
            "heading": float(self.heading),
            "speed": float(self.speed),
            "lane_id": self.lane_index,
            "type": "CAV" if self.is_controlled else "HDV",
        }


class IntentionSharingEnv:
    """
    HighwayEnv wrapper with Intention Sharing capabilities

    Features:
    - Wraps standard HighwayEnv scenarios
    - Adds V2V intention broadcasting
    - Tracks CAVs (Connected Autonomous Vehicles) separately
    - Provides LLM-compatible state representations
    """

    def __init__(
        self,
        env_name: str = "highway-v0",
        env_config: Optional[Dict[str, Any]] = None,
        num_cavs: int = 4,
        intention_sharing: bool = True,
        packet_loss_rate: float = 0.0,
        communication_range: float = 100.0,
        render_mode: str = "human",
        ai_control: bool = True,  # NEW: Enable AI decision-making
        aggressive_hdv: bool = False,  # NEW: Make HDVs more aggressive
    ):
        """
        Initialize the intention-sharing environment

        Args:
            env_name: HighwayEnv environment name
            env_config: Custom environment configuration
            num_cavs: Number of CAVs to control
            intention_sharing: Enable V2V intention broadcasting
            packet_loss_rate: Simulated packet loss (0.0 to 1.0)
            communication_range: V2V communication range in meters
            render_mode: "human", "rgb_array", or None
            ai_control: Enable AI-based decision making (True) or rule-based (False)
            aggressive_hdv: Make human-driven vehicles more aggressive
        """
        self.env_name = env_name
        self.num_cavs = num_cavs
        self.ai_control = ai_control
        self.aggressive_hdv = aggressive_hdv
        self.intention_sharing = intention_sharing
        self.packet_loss_rate = packet_loss_rate
        self.communication_range = communication_range
        self.render_mode = render_mode

        # Create base environment
        self.env = gym.make(env_name, render_mode=render_mode)

        # Apply custom config if provided
        if env_config:
            self.env.unwrapped.configure(env_config)

        # CAV tracking
        self.cavs: Dict[str, CAVehicle] = {}
        self.current_time: float = 0.0
        self.step_count: int = 0

        # Intention buffer (for broadcasting)
        self.intention_buffer: Dict[str, IntentionMessage] = {}

        # Metrics
        self.collision_count: int = 0
        self.near_miss_count: int = 0
        self.total_distance: float = 0.0

        # Enhanced safety metrics
        self.safety_metrics = SafetyMetrics()
        self.collision_risk_threshold = 2.0  # TTC threshold in seconds
        self.near_miss_threshold = 1.5  # TTC threshold for near-miss
        self.critical_distance = 5.0  # meters

        logger.info(
            f"IntentionSharingEnv created: {env_name}, CAVs={num_cavs}, AI={ai_control}"
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, Any], Dict]:
        """Reset environment and initialize CAVs"""

        obs, info = self.env.reset(seed=seed)

        # Reset tracking
        self.cavs.clear()
        self.intention_buffer.clear()
        self.current_time = 0.0
        self.step_count = 0
        self.collision_count = 0
        self.near_miss_count = 0
        self.total_distance = 0.0
        self.safety_metrics = SafetyMetrics()  # Reset safety metrics

        # Get vehicles from environment
        road = self.env.unwrapped.road
        vehicles = road.vehicles

        # Designate CAVs (ego + first N-1 controlled vehicles)
        for i, vehicle in enumerate(vehicles[: self.num_cavs]):
            cav_id = f"CAV_{i}"
            self.cavs[cav_id] = CAVehicle(
                id=cav_id,
                vehicle_ref=vehicle,
                is_controlled=True,
                is_ai_controlled=self.ai_control,  # Track if AI-controlled
            )

        # Configure aggressive HDVs if enabled
        if self.aggressive_hdv:
            self._configure_aggressive_hdvs()

        # Return enhanced observation
        enhanced_obs = self._get_enhanced_observation()

        return enhanced_obs, info

    def step(
        self, actions: Dict[str, Dict[str, float]]
    ) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute actions and step simulation

        Args:
            actions: Dict mapping vehicle_id to action dict:
                     {"steering": float, "acceleration": float}

        Returns:
            observation, reward, terminated, truncated, info
        """

        # Apply actions to CAVs
        for cav_id, action in actions.items():
            if cav_id in self.cavs:
                cav = self.cavs[cav_id]
                self._apply_action(cav, action)

        # Get ego action for HighwayEnv (first CAV)
        ego_action = self._get_ego_action(actions)

        # Step the environment
        obs, reward, terminated, truncated, info = self.env.step(ego_action)

        # Update timing
        dt = 1.0 / self.env.unwrapped.config.get("simulation_frequency", 15)
        self.current_time += dt
        self.step_count += 1

        # Update CAV references (vehicles may have been recreated)
        self._update_cav_references()

        # Broadcast intentions if enabled
        if self.intention_sharing:
            self._broadcast_intentions()

        # Check for collisions/near-misses
        self._check_safety_events()

        # Track distance
        for cav in self.cavs.values():
            self.total_distance += cav.speed * dt

        # Get enhanced observation
        enhanced_obs = self._get_enhanced_observation()

        # Add metrics to info
        info["metrics"] = {
            "collision_count": self.collision_count,
            "near_miss_count": self.near_miss_count,
            "total_distance": self.total_distance,
            "avg_speed": self._get_average_speed(),
            "ai_control": self.ai_control,
            "intention_sharing": self.intention_sharing,
            "safety_score": self.safety_metrics.safety_score(),
            "min_ttc": (
                self.safety_metrics.min_ttc
                if self.safety_metrics.min_ttc != float("inf")
                else None
            ),
            "min_distance": (
                self.safety_metrics.min_distance
                if self.safety_metrics.min_distance != float("inf")
                else None
            ),
            "collision_risk_events": self.safety_metrics.collision_risk_events,
            "successful_avoidances": self.safety_metrics.successful_avoidances,
        }

        return enhanced_obs, reward, terminated, truncated, info

    def _get_ego_action(self, actions: Dict[str, Dict[str, float]]) -> np.ndarray:
        """Convert first CAV action to HighwayEnv format"""

        if "CAV_0" in actions:
            action = actions["CAV_0"]
            return np.array(
                [action.get("steering", 0.0), action.get("acceleration", 0.0)]
            )

        return np.array([0.0, 0.0])

    def _apply_action(self, cav: CAVehicle, action: Dict[str, float]):
        """Apply action to a CAV"""

        vehicle = cav.vehicle_ref

        # HighwayEnv vehicles have different control interfaces
        if hasattr(vehicle, "act"):
            # For controlled vehicles
            steering = action.get("steering", 0.0)
            acceleration = action.get("acceleration", 0.0)
            vehicle.act(np.array([steering, acceleration]))

    def _update_cav_references(self):
        """Update CAV vehicle references after environment step"""

        road = self.env.unwrapped.road
        vehicles = road.vehicles

        for i, (cav_id, cav) in enumerate(list(self.cavs.items())):
            if i < len(vehicles):
                cav.vehicle_ref = vehicles[i]
            else:
                # Vehicle was removed (crashed)
                del self.cavs[cav_id]

    def _broadcast_intentions(self):
        """Broadcast intentions between CAVs with simulated packet loss"""

        for sender_id, sender_cav in self.cavs.items():
            if sender_cav.last_decision is None:
                continue

            # Create intention message
            intention = IntentionMessage(
                vehicle_id=sender_id,
                timestamp=self.current_time,
                position=sender_cav.position,
                velocity=sender_cav.velocity,
                heading=sender_cav.heading,
                intended_action=sender_cav.last_decision.get("action", "maintain"),
                target_lane=sender_cav.last_decision.get("target_lane"),
                confidence=sender_cav.last_decision.get("confidence", 1.0),
            )

            # Store in buffer
            self.intention_buffer[sender_id] = intention

            # Broadcast to other CAVs
            for receiver_id, receiver_cav in self.cavs.items():
                if receiver_id == sender_id:
                    continue

                # Check communication range
                dist = np.sqrt(
                    (sender_cav.position[0] - receiver_cav.position[0]) ** 2
                    + (sender_cav.position[1] - receiver_cav.position[1]) ** 2
                )

                if dist > self.communication_range:
                    continue

                # Simulate packet loss
                if np.random.random() < self.packet_loss_rate:
                    continue

                # Deliver intention
                receiver_cav.received_intentions[sender_id] = intention

    def _configure_aggressive_hdvs(self):
        """Configure HDVs to be more aggressive (for demonstrating AI value)"""
        road = self.env.unwrapped.road
        for i, vehicle in enumerate(road.vehicles[self.num_cavs :]):
            # Make HDVs more aggressive by increasing their desired speed
            # and reducing their time headway (following distance)
            if hasattr(vehicle, "COMFORT_ACC_MAX"):
                vehicle.COMFORT_ACC_MAX = 5.0  # Increased acceleration
            if hasattr(vehicle, "COMFORT_ACC_MIN"):
                vehicle.COMFORT_ACC_MIN = -6.0  # Harder braking
            if hasattr(vehicle, "TIME_WANTED"):
                vehicle.TIME_WANTED = 0.8  # Shorter following time (more aggressive)
            if hasattr(vehicle, "target_speed"):
                vehicle.target_speed = vehicle.target_speed * 1.2  # 20% faster

    def _check_safety_events(self):
        """Check for collisions and near-misses with enhanced tracking"""

        # Check if environment reports crash
        if self.env.unwrapped.vehicle.crashed:
            self.collision_count += 1
            self.safety_metrics.collisions += 1
            logger.warning(f"COLLISION DETECTED at step {self.step_count}!")

        # Get all vehicles for comprehensive safety check
        road = self.env.unwrapped.road
        all_vehicles = road.vehicles

        # Check safety metrics for all CAVs against all vehicles
        for cav in self.cavs.values():
            for other_vehicle in all_vehicles:
                if other_vehicle == cav.vehicle_ref:
                    continue

                # Calculate distance
                dx = other_vehicle.position[0] - cav.position[0]
                dy = other_vehicle.position[1] - cav.position[1]
                dist = np.sqrt(dx**2 + dy**2)

                # Update minimum distance
                if dist < self.safety_metrics.min_distance:
                    self.safety_metrics.min_distance = dist

                # Check for critical distance
                if dist < self.critical_distance:
                    # Compute TTC
                    dvx = other_vehicle.velocity[0] - cav.velocity[0]
                    dvy = other_vehicle.velocity[1] - cav.velocity[1]
                    relative_speed = np.sqrt(dvx**2 + dvy**2)

                    if relative_speed > 0.1:
                        # Check if approaching
                        closing_speed = -(dx * dvx + dy * dvy) / dist
                        if closing_speed > 0:
                            ttc = dist / closing_speed

                            # Update minimum TTC
                            if ttc < self.safety_metrics.min_ttc:
                                self.safety_metrics.min_ttc = ttc

                            # Check for collision risk
                            if ttc < self.collision_risk_threshold:
                                self.safety_metrics.collision_risk_events += 1

                                # Near miss if TTC very low but no collision
                                if ttc < self.near_miss_threshold:
                                    self.near_miss_count += 1
                                    self.safety_metrics.near_misses += 1
                                    logger.warning(
                                        f"NEAR MISS: {cav.id}, TTC={ttc:.2f}s, dist={dist:.1f}m"
                                    )

                                # Check if AI successfully avoided
                                if self.ai_control and cav.last_decision:
                                    action = cav.last_decision.get("action", "")
                                    if action in [
                                        "brake",
                                        "hard_brake",
                                        "lane_left",
                                        "lane_right",
                                    ]:
                                        self.safety_metrics.successful_avoidances += 1
                                        cav.collision_avoided += 1

    def _compute_ttc(self, cav1: CAVehicle, cav2: CAVehicle) -> Optional[float]:
        """Compute Time-To-Collision between two vehicles"""

        dx = cav2.position[0] - cav1.position[0]
        dy = cav2.position[1] - cav1.position[1]
        dvx = cav2.velocity[0] - cav1.velocity[0]
        dvy = cav2.velocity[1] - cav1.velocity[1]

        # Relative velocity towards each other
        dist = np.sqrt(dx**2 + dy**2)
        if dist < 0.1:
            return 0.0

        relative_vel = (dx * dvx + dy * dvy) / dist

        if relative_vel >= 0:
            return None  # Moving apart

        return -dist / relative_vel

    def _get_average_speed(self) -> float:
        """Get average speed of all CAVs"""
        if not self.cavs:
            return 0.0
        return sum(cav.speed for cav in self.cavs.values()) / len(self.cavs)

    def _get_enhanced_observation(self) -> Dict[str, Any]:
        """Get observation with intention information"""

        # Get all vehicle states
        vehicles_state = []
        for cav in self.cavs.values():
            state = cav.get_state_dict()

            # Add received intentions
            if self.intention_sharing:
                state["received_intentions"] = [
                    intent.to_dict() for intent in cav.received_intentions.values()
                ]

            vehicles_state.append(state)

        # Add HDV states (non-CAV vehicles)
        road = self.env.unwrapped.road
        for i, vehicle in enumerate(road.vehicles[self.num_cavs :]):
            hdv_state = {
                "id": f"HDV_{i}",
                "x": float(vehicle.position[0]),
                "y": float(vehicle.position[1]),
                "vx": float(vehicle.velocity[0]),
                "vy": float(vehicle.velocity[1]),
                "heading": float(vehicle.heading),
                "speed": float(vehicle.speed),
                "lane_id": (
                    vehicle.lane_index[2] if hasattr(vehicle, "lane_index") else 0
                ),
                "type": "HDV",
            }
            vehicles_state.append(hdv_state)

        # Get ego position safely
        cav_0 = self.cavs.get("CAV_0")
        ego_pos = cav_0.position if cav_0 is not None else None

        return {
            "timestamp": self.current_time,
            "vehicles": vehicles_state,
            "ego_position": ego_pos,
            "scenario": self.env_name,
            "intention_sharing_enabled": self.intention_sharing,
        }

    def get_llm_state(self) -> Dict[str, Any]:
        """
        Get state formatted for LLM decision-making
        Compatible with existing research_demo backend
        """

        obs = self._get_enhanced_observation()

        return {
            "vehicles": obs["vehicles"],
            "scenario": obs["scenario"],
            "timestamp": obs["timestamp"],
            "traffic_light": "OFF",  # HighwayEnv doesn't have traffic lights by default
        }

    def set_cav_decision(self, cav_id: str, decision: Dict[str, Any]):
        """Store decision for a CAV (for intention broadcasting)"""
        if cav_id in self.cavs:
            self.cavs[cav_id].last_decision = decision

    def render(self):
        """Render the environment"""
        return self.env.render()

    def close(self):
        """Close the environment"""
        self.env.close()

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space
