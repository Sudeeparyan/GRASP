"""
Highway Simulation Package
Integrates HighwayEnv with LLM-based intention sharing
"""

from .config import SimulationConfig, SimScenario, get_scenario_config
from .environments import IntentionSharingEnv, CAVehicle
from .agents import LLMDecisionAgent, IntentionSharingLLMAgent
from .utils import SimulationMetrics, MetricsRecorder

__version__ = "1.0.0"
__all__ = [
    "SimulationConfig",
    "SimScenario",
    "get_scenario_config",
    "IntentionSharingEnv",
    "CAVehicle",
    "LLMDecisionAgent",
    "IntentionSharingLLMAgent",
    "SimulationMetrics",
    "MetricsRecorder",
]
