"""
MAPPO CAV Longitudinal Control Implementation
=============================================

Implementation of: "Multi-Agent Deep Reinforcement Learning for Longitudinal Control
of CAVs in Mixed Traffic Environments with Unreliable Communication"

Authors: Shuncheng Cai, Melanie Bouroche
Institution: Trinity College Dublin

Key Features:
- Distribution-based MAPPO algorithm (Section 3.2)
- Packet loss simulation with Sample-and-Hold (Section 3.1)
- Reward function for safe spacing (Eq 6)
- Baseline implementations: Dist-PPO, Value-PPO

Modules:
- config.py: Configuration management
- env.py: SUMO environment wrapper with packet loss
- networks.py: Neural network architectures
- agents.py: MAPPO and baseline agent implementations
- metrics.py: RCI and evaluation metrics
- visualization.py: Figure generation (Figures 2-5)
- main.py: Training and evaluation entry point
"""

from .config import Config, get_config
from .env import CAVPlatoonEnv, make_cav_env, PacketLossSimulator
from .networks import (
    DistributionActor,
    ValueActor,
    Critic,
    LocalCritic,
    create_mappo_networks,
    create_dist_ppo_networks,
    create_value_ppo_networks,
)
from .agents import MAPPOAgent, DistributionPPOAgent, ValuePPOAgent, create_agent
from .metrics import (
    EpisodeMetrics,
    ExperimentMetrics,
    compute_rci,
    aggregate_experiment_metrics,
    generate_rci_table,
)

__version__ = "1.0.0"
__author__ = "Implementation based on Cai & Bouroche (2024)"

__all__ = [
    # Config
    "Config",
    "get_config",
    # Environment
    "CAVPlatoonEnv",
    "make_cav_env",
    "PacketLossSimulator",
    # Networks
    "DistributionActor",
    "ValueActor",
    "Critic",
    "LocalCritic",
    "create_mappo_networks",
    "create_dist_ppo_networks",
    "create_value_ppo_networks",
    # Agents
    "MAPPOAgent",
    "DistributionPPOAgent",
    "ValuePPOAgent",
    "create_agent",
    # Metrics
    "EpisodeMetrics",
    "ExperimentMetrics",
    "compute_rci",
    "aggregate_experiment_metrics",
    "generate_rci_table",
]
