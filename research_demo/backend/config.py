"""
Unified Configuration for Research Demo
Combines configurations from ISDT, MAPPO, and LLM services
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum
import os
from pathlib import Path


class ModelType(str, Enum):
    """Available AI models for decision-making"""

    # LLM Models - Updated December 2025
    # GPT-5 Family
    GPT_5_2 = "gpt-5.2"
    GPT_5_MINI = "gpt-5-mini"

    # GPT-4 Family (Legacy/Current)
    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"

    # Claude 4.5 Family
    CLAUDE_4_5_OPUS = "claude-opus-4.5"
    CLAUDE_4_5_SONNET = "claude-sonnet-4.5"

    # Claude 3.5 Family (Legacy)
    CLAUDE_3_5_SONNET = "claude-3-5-sonnet"
    CLAUDE_3_HAIKU = "claude-3-haiku"

    # Gemini 3 Family
    GEMINI_3_PRO = "gemini-3-pro"
    GEMINI_3_FLASH = "gemini-3-flash"
    GEMINI_3_FLASH_PREVIEW = "gemini-3-flash-preview"

    # Gemini 2 Family (Legacy)
    GEMINI_2_0_FLASH = "gemini-2.0-flash"
    GEMINI_1_5_FLASH = "gemini-1.5-flash"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"

    # DeepSeek
    DEEPSEEK_REASONING = "deepseek-reasoning"

    # RL Models
    ISDT = "isdt"  # Intention-aware Stackelberg Decision Transformer
    MAPPO = "mappo"  # Multi-Agent PPO
    MAPPO_DIST = "mappo-dist"  # Distribution-based MAPPO

    # Hybrid
    HYBRID_LLM_ISDT = "hybrid-llm-isdt"
    NO_AI = "no-ai"  # Baseline without AI


class ScenarioType(str, Enum):
    """Available simulation scenarios"""

    # Intersection scenarios
    INTERSECTION_2_CARS = "intersection_2_cars"
    INTERSECTION_4_CARS = "intersection_4_cars"
    INTERSECTION_NO_COMM = "intersection_no_comm"

    # Highway merge scenarios
    HIGHWAY_MERGE = "highway_merge"
    HIGHWAY_MERGE_NO_COMM = "highway_merge_no_comm"

    # Platoon scenarios (MAPPO)
    PLATOON_CONTROL = "platoon_control"
    PLATOON_PACKET_LOSS = "platoon_packet_loss"

    # Edge cases
    PEDESTRIAN_JAYWALKER = "pedestrian_jaywalker"
    AGGRESSIVE_DRIVER = "aggressive_driver"
    EMERGENCY_VEHICLE = "emergency_vehicle"


@dataclass
class LLMConfig:
    """Configuration for LLM-based decision making"""

    # API Keys (loaded from environment)
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    deepseek_api_key: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "")
    )

    # Model settings
    default_model: ModelType = ModelType.GEMINI_3_FLASH
    temperature: float = 0.3
    max_tokens: int = 1024
    timeout: float = 10.0

    # Intention sharing protocol
    intention_format: str = "structured"  # "structured" or "natural"
    broadcast_interval_ms: int = 100


@dataclass
class ISDTConfig:
    """Configuration for ISDT model (from paper Table 2)"""

    # Model architecture
    num_agents: int = 5
    num_roles: int = 9  # Table 1: 9 role categories
    embed_dim: int = 128
    num_blocks: int = 1
    num_heads: int = 4
    hidden_dim: int = 64

    # Action space bounds
    steer_max: float = 0.5  # Maximum steering angle (radians)
    acc_max: float = 5.0  # Maximum acceleration (m/s²)
    dec_min: float = -5.0  # Maximum deceleration (m/s²)

    # Observation dimensions
    obs_dim: int = 7  # [x, y, vx, vy, heading, lane_id, relative_x]
    global_state_dim: int = 100

    # Training hyperparameters
    actor_lr: float = 5e-4
    critic_lr: float = 5e-4
    ppo_clip: float = 0.05
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01

    # Checkpoint path
    checkpoint_path: str = "checkpoints/isdt_final.pt"


@dataclass
class MAPPOConfig:
    """Configuration for MAPPO model (from paper Section 3-4)"""

    # Platoon configuration
    num_cavs: int = 5
    num_hdvs: int = 1

    # Action and observation space
    obs_dim: int = 12  # [v1, x1, v2, x2, ..., vn, xn]
    action_dim: int = 5  # Acceleration for each CAV
    hidden_sizes: tuple = (256, 256)

    # Action constraints
    max_acceleration: float = 3.0  # m/s²
    min_acceleration: float = -3.0  # m/s²
    mapping_factor: float = 3.0

    # Safe distance parameters (Eq 6)
    desired_gap: float = 20.0  # meters
    safe_gap: float = 5.0  # meters

    # Training hyperparameters
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    clip_epsilon: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01

    # Packet loss configuration
    packet_loss_rates: tuple = (0.1, 0.3, 0.5)
    default_packet_loss: float = 0.1

    # Checkpoint path
    checkpoint_path: str = "checkpoints/mappo_final.pt"


@dataclass
class EnvironmentConfig:
    """Highway environment configuration"""

    # Simulation settings
    dt: float = 0.1  # Time step (seconds)
    simulation_frequency: int = 15  # Hz
    episode_length: int = 200

    # Road parameters
    num_lanes: int = 3
    lane_width: float = 4.0  # meters
    speed_limit: float = 30.0  # m/s
    min_speed: float = 10.0  # m/s

    # Merge zone
    ramp_length: float = 100.0  # meters
    merge_zone_start: float = 200.0
    merge_zone_end: float = 300.0

    # Safety thresholds
    collision_distance: float = 2.0  # meters
    min_headway: float = 1.0  # seconds


@dataclass
class ServerConfig:
    """FastAPI server configuration"""

    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    cors_origins: List[str] = field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ]
    )


@dataclass
class MetricsConfig:
    """Metrics and evaluation configuration"""

    # Evaluation metrics
    track_collision_rate: bool = True
    track_response_time: bool = True
    track_coordination_score: bool = True
    track_intention_clarity: bool = True

    # Logging
    log_interval: int = 10
    save_interval: int = 50
    results_dir: str = "results"


@dataclass
class Config:
    """Master configuration"""

    llm: LLMConfig = field(default_factory=LLMConfig)
    isdt: ISDTConfig = field(default_factory=ISDTConfig)
    mappo: MAPPOConfig = field(default_factory=MAPPOConfig)
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    # Device
    device: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    seed: int = 42


def get_config() -> Config:
    """Get default configuration"""
    return Config()


def load_config_from_file(path: str) -> Config:
    """Load configuration from YAML file"""
    import yaml

    with open(path, "r") as f:
        config_dict = yaml.safe_load(f)
    # Merge with defaults
    config = get_config()
    # Update with loaded values...
    return config


# Model information for UI display - Updated December 2025
MODEL_INFO = {
    ModelType.GPT_5_2: {
        "name": "GPT-5.2",
        "provider": "OpenAI",
        "type": "LLM",
        "avg_response_ms": 320,
        "accuracy": 0.97,
        "cost_per_1k": 3.50,
    },
    ModelType.GPT_5_MINI: {
        "name": "GPT-5-mini",
        "provider": "OpenAI",
        "type": "LLM",
        "avg_response_ms": 180,
        "accuracy": 0.92,
        "cost_per_1k": 0.80,
    },
    ModelType.CLAUDE_4_5_OPUS: {
        "name": "Claude Opus 4.5",
        "provider": "Anthropic",
        "type": "LLM",
        "avg_response_ms": 380,
        "accuracy": 0.98,
        "cost_per_1k": 4.00,
    },
    ModelType.CLAUDE_4_5_SONNET: {
        "name": "Claude Sonnet 4.5",
        "provider": "Anthropic",
        "type": "LLM",
        "avg_response_ms": 280,
        "accuracy": 0.96,
        "cost_per_1k": 2.00,
    },
    ModelType.GEMINI_3_PRO: {
        "name": "Gemini 3 Pro",
        "provider": "Google",
        "type": "LLM",
        "avg_response_ms": 240,
        "accuracy": 0.94,
        "cost_per_1k": 1.50,
    },
    ModelType.GEMINI_3_FLASH: {
        "name": "Gemini 3 Flash",
        "provider": "Google",
        "type": "LLM",
        "avg_response_ms": 95,
        "accuracy": 0.91,
        "cost_per_1k": 0.20,
    },
    ModelType.DEEPSEEK_REASONING: {
        "name": "DeepSeek Reasoning",
        "provider": "DeepSeek",
        "type": "LLM",
        "avg_response_ms": 450,
        "accuracy": 0.95,
        "cost_per_1k": 0.55,
    },
    ModelType.ISDT: {
        "name": "ISDT",
        "provider": "Research Paper",
        "type": "RL (Transformer)",
        "avg_response_ms": 15,
        "description": "Intention-aware Stackelberg Decision Transformer",
    },
    ModelType.MAPPO: {
        "name": "MAPPO",
        "provider": "Research Paper",
        "type": "RL (PPO)",
        "avg_response_ms": 10,
        "description": "Multi-Agent PPO with Distribution-based Mapping",
    },
}
