"""
Simulation Configuration for HighwayEnv Integration
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from enum import Enum
import os


class SimScenario(str, Enum):
    """Available simulation scenarios"""

    HIGHWAY = "highway"
    HIGHWAY_MERGE = "highway-merge"
    INTERSECTION = "intersection"
    ROUNDABOUT = "roundabout"
    PARKING = "parking"


class VehicleType(str, Enum):
    """Vehicle types in simulation"""

    CAV = "CAV"  # Connected Autonomous Vehicle
    HDV = "HDV"  # Human-Driven Vehicle
    EGO = "EGO"  # Ego vehicle (main agent)


@dataclass
class ScenarioConfig:
    """Configuration for a specific scenario"""

    name: str
    env_name: str
    num_lanes: int = 4
    vehicles_count: int = 10
    duration: float = 40.0  # seconds
    simulation_frequency: int = 15  # Hz
    policy_frequency: int = 5  # Hz (decision rate)

    # HighwayEnv specific config
    env_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationConfig:
    """Main simulation configuration"""

    # Scenario
    scenario: SimScenario = SimScenario.HIGHWAY_MERGE

    # Vehicles
    num_cavs: int = 4  # Number of CAVs to control
    num_hdvs: int = 6  # Number of human-driven vehicles

    # Intention Sharing
    intention_sharing: bool = True
    broadcast_interval: float = 0.2  # seconds
    packet_loss_rate: float = 0.0  # 0.0 to 1.0
    communication_range: float = 100.0  # meters

    # AI Control
    ai_control: bool = True  # Enable AI decision-making
    aggressive_hdv: bool = False  # Make HDVs more aggressive (for testing)

    # LLM Configuration
    llm_model: str = "gemini-2.0-flash"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 1024
    decision_timeout: float = 2.0  # seconds

    # Simulation parameters
    render_mode: str = "human"  # "human", "rgb_array", None
    max_steps: int = 200
    seed: Optional[int] = 42

    # Metrics collection
    collect_metrics: bool = True
    log_decisions: bool = True
    save_trajectory: bool = True

    # Paths
    output_dir: str = "./outputs"

    def get_env_config(self) -> Dict[str, Any]:
        """Get HighwayEnv configuration dict"""
        return get_scenario_config(self.scenario).env_config


def get_scenario_config(scenario: SimScenario) -> ScenarioConfig:
    """Get configuration for a specific scenario"""

    configs = {
        SimScenario.HIGHWAY: ScenarioConfig(
            name="Highway Driving",
            env_name="highway-v0",
            num_lanes=4,
            vehicles_count=15,
            duration=60.0,
            env_config={
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 10,
                    "features": ["x", "y", "vx", "vy", "heading", "presence"],
                    "absolute": True,
                    "order": "sorted",
                },
                "action": {
                    "type": "ContinuousAction",
                    "longitudinal": True,
                    "lateral": True,
                    "acceleration_range": [-5, 5],
                    "steering_range": [-0.5, 0.5],
                },
                "lanes_count": 4,
                "vehicles_count": 15,
                "duration": 60,
                "initial_spacing": 2,
                "collision_reward": -10,
                "right_lane_reward": 0.1,
                "high_speed_reward": 0.4,
                "lane_change_reward": 0,
                "reward_speed_range": [20, 30],
                "normalize_reward": True,
                "simulation_frequency": 15,
                "policy_frequency": 5,
                "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
                "render_agent": True,
            },
        ),
        SimScenario.HIGHWAY_MERGE: ScenarioConfig(
            name="Highway Merge",
            env_name="merge-v0",
            num_lanes=3,
            vehicles_count=10,
            duration=40.0,
            env_config={
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 8,
                    "features": ["x", "y", "vx", "vy", "heading", "presence"],
                    "absolute": True,
                    "order": "sorted",
                },
                "action": {
                    "type": "ContinuousAction",
                    "longitudinal": True,
                    "lateral": True,
                    "acceleration_range": [-5, 5],
                    "steering_range": [-0.5, 0.5],
                },
                "lanes_count": 3,
                "vehicles_count": 10,
                "duration": 40,
                "collision_reward": -10,
                "merging_speed_reward": -0.5,
                "high_speed_reward": 0.4,
                "simulation_frequency": 15,
                "policy_frequency": 5,
            },
        ),
        SimScenario.INTERSECTION: ScenarioConfig(
            name="Intersection",
            env_name="intersection-v0",
            num_lanes=2,
            vehicles_count=8,
            duration=30.0,
            env_config={
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 10,
                    "features": ["x", "y", "vx", "vy", "heading", "presence"],
                    "absolute": True,
                    "order": "sorted",
                },
                "action": {
                    "type": "ContinuousAction",
                    "longitudinal": True,
                    "lateral": True,
                    "acceleration_range": [-5, 5],
                    "steering_range": [-0.5, 0.5],
                },
                "duration": 30,
                "initial_vehicle_count": 8,
                "collision_reward": -10,
                "arrived_reward": 1,
                "normalize_reward": True,
                "simulation_frequency": 15,
                "policy_frequency": 5,
            },
        ),
        SimScenario.ROUNDABOUT: ScenarioConfig(
            name="Roundabout",
            env_name="roundabout-v0",
            num_lanes=2,
            vehicles_count=8,
            duration=40.0,
            env_config={
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 10,
                    "features": ["x", "y", "vx", "vy", "heading", "presence"],
                    "absolute": True,
                    "order": "sorted",
                },
                "action": {
                    "type": "ContinuousAction",
                    "longitudinal": True,
                    "lateral": True,
                    "acceleration_range": [-5, 5],
                    "steering_range": [-0.5, 0.5],
                },
                "duration": 40,
                "vehicles_count": 8,
                "collision_reward": -10,
                "high_speed_reward": 0.2,
                "simulation_frequency": 15,
                "policy_frequency": 5,
            },
        ),
    }

    return configs.get(scenario, configs[SimScenario.HIGHWAY_MERGE])


# API Keys (loaded from environment)
def load_api_keys() -> Dict[str, Optional[str]]:
    """Load API keys from environment variables"""
    from dotenv import load_dotenv

    # Try to load from parent backend .env
    backend_env = os.path.join(os.path.dirname(__file__), "..", "..", "backend", ".env")
    if os.path.exists(backend_env):
        load_dotenv(backend_env)

    return {
        "google": os.getenv("GOOGLE_API_KEY"),
        "openai": os.getenv("OPENAI_API_KEY"),
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
    }
