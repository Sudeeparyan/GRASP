"""
GRASP Demo — Highway-Env Environment Wrappers
Creates and configures highway-env environments for each of the 8 GRASP scenarios.
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import gymnasium as gym
import highway_env  # noqa: F401 — registers highway-env environments with gymnasium
import numpy as np
from config import SCENARIOS, ENV_CONFIGS


def make_env(scenario_id, render_mode="rgb_array"):
    """
    Create a highway-env Gymnasium environment for the given GRASP scenario.

    Args:
        scenario_id: 1-8, matching SCENARIOS in config.py
        render_mode: 'rgb_array' for offscreen, 'human' for pygame window

    Returns:
        Configured Gymnasium environment
    """
    scenario = None
    for s in SCENARIOS:
        if s["id"] == scenario_id:
            scenario = s
            break

    if scenario is None:
        raise ValueError(f"Unknown scenario ID: {scenario_id}")

    env_name = scenario["env"]
    base_config = ENV_CONFIGS.get(env_name, {}).copy()

    # Deep-copy observation dict to avoid mutation
    if "observation" in base_config:
        base_config["observation"] = base_config["observation"].copy()

    # Scenario-specific overrides
    if scenario_id == 1:  # 2-Car Intersection
        base_config["initial_vehicle_count"] = 2
        base_config["spawn_probability"] = 0.3
        base_config["duration"] = 40

    elif scenario_id == 2:  # 3-Car Intersection
        base_config["initial_vehicle_count"] = 3
        base_config["spawn_probability"] = 0.4
        base_config["duration"] = 45

    elif scenario_id == 3:  # 4-Car Coordinated
        base_config["initial_vehicle_count"] = 4
        base_config["spawn_probability"] = 0.6
        base_config["duration"] = 50

    elif scenario_id == 4:  # Highway Merge
        base_config["duration"] = 40

    elif scenario_id == 5:  # T-Junction (Roundabout env)
        base_config["duration"] = 45

    elif scenario_id == 6:  # Pedestrian Crossing (Intersection env)
        base_config["initial_vehicle_count"] = 2
        base_config["spawn_probability"] = 0.3
        base_config["duration"] = 40

    elif scenario_id == 7:  # Aggressive Driver (Highway env)
        base_config["vehicles_count"] = 20
        base_config["duration"] = 60
        base_config["lanes_count"] = 4

    elif scenario_id == 8:  # Emergency Response (Highway env)
        base_config["vehicles_count"] = 18
        base_config["duration"] = 60
        base_config["lanes_count"] = 4

    # Remove keys that don't apply to certain envs
    if env_name == "highway-v0":
        for key in ["initial_vehicle_count", "spawn_probability", "destination"]:
            base_config.pop(key, None)
    elif env_name == "merge-v0":
        for key in ["initial_vehicle_count", "spawn_probability", "destination",
                     "lanes_count", "vehicles_count"]:
            base_config.pop(key, None)
    elif env_name == "roundabout-v0":
        for key in ["initial_vehicle_count", "spawn_probability", "destination",
                     "lanes_count", "vehicles_count"]:
            base_config.pop(key, None)

    if render_mode == "rgb_array":
        base_config["offscreen_rendering"] = True

    env = gym.make(env_name, render_mode=render_mode, config=base_config)
    return env


def get_scenario_info(scenario_id):
    """Get metadata about a scenario."""
    for s in SCENARIOS:
        if s["id"] == scenario_id:
            return s
    return None


def get_action_space_info(env):
    """Get human-readable action names from the environment."""
    try:
        actions = env.unwrapped.action_type.actions_indexes
        return {v: k for k, v in actions.items()}
    except Exception:
        return {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}


def get_vehicle_states(env):
    """Extract all vehicle states from the environment."""
    vehicles = []
    try:
        road = env.unwrapped.road
        if road is None:
            return vehicles
        for v in road.vehicles:
            vehicles.append({
                "id": id(v),
                "x": float(v.position[0]),
                "y": float(v.position[1]),
                "vx": float(v.velocity[0]) if hasattr(v.velocity, '__len__') else float(v.speed * np.cos(v.heading)),
                "vy": float(v.velocity[1]) if hasattr(v.velocity, '__len__') else float(v.speed * np.sin(v.heading)),
                "speed": float(v.speed),
                "heading": float(v.heading),
                "crashed": bool(v.crashed),
                "is_ego": v == env.unwrapped.vehicle,
            })
    except Exception:
        pass
    return vehicles
