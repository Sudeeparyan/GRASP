"""
Configuration for AI Model Comparison Testing
Research Paper: Intention Sharing and AI Models for Accident Avoidance
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional
from enum import Enum


class AIModel(Enum):
    """Supported AI Models for comparison - Updated December 2025"""

    # GPT-5 Family
    GPT5_2 = "gpt-5.2"
    GPT5_MINI = "gpt-5-mini"

    # Claude 4.5 Family
    CLAUDE_4_5_OPUS = "claude-opus-4.5"
    CLAUDE_4_5_SONNET = "claude-sonnet-4.5"

    # Gemini 3 Family
    GEMINI_3_PRO = "gemini-3-pro"
    GEMINI_3_FLASH = "gemini-3-flash"

    # DeepSeek
    DEEPSEEK_REASONING = "deepseek-reasoning"


@dataclass
class ModelConfig:
    """Configuration for each AI model"""

    model_id: str
    provider: str
    api_key_env: str
    max_tokens: int = 1024
    temperature: float = 0.1  # Low temp for consistent decisions
    timeout: float = 30.0


# Model configurations - Updated December 2025
MODEL_CONFIGS: Dict[AIModel, ModelConfig] = {
    # GPT-5 Family
    AIModel.GPT5_2: ModelConfig(
        model_id="gpt-5.2",
        provider="openai",
        api_key_env="OPENAI_API_KEY",
        max_tokens=2048,
    ),
    AIModel.GPT5_MINI: ModelConfig(
        model_id="gpt-5-mini",
        provider="openai",
        api_key_env="OPENAI_API_KEY",
        max_tokens=1024,
    ),
    # Claude 4.5 Family
    AIModel.CLAUDE_4_5_OPUS: ModelConfig(
        model_id="claude-opus-4.5",
        provider="anthropic",
        api_key_env="ANTHROPIC_API_KEY",
        max_tokens=2048,
    ),
    AIModel.CLAUDE_4_5_SONNET: ModelConfig(
        model_id="claude-sonnet-4.5",
        provider="anthropic",
        api_key_env="ANTHROPIC_API_KEY",
        max_tokens=1024,
    ),
    # Gemini 3 Family
    AIModel.GEMINI_3_PRO: ModelConfig(
        model_id="gemini-3-pro",
        provider="google",
        api_key_env="GOOGLE_API_KEY",
        max_tokens=2048,
    ),
    AIModel.GEMINI_3_FLASH: ModelConfig(
        model_id="gemini-3-flash",
        provider="google",
        api_key_env="GOOGLE_API_KEY",
        max_tokens=1024,
    ),
    # DeepSeek
    AIModel.DEEPSEEK_REASONING: ModelConfig(
        model_id="deepseek-reasoning",
        provider="deepseek",
        api_key_env="DEEPSEEK_API_KEY",
        max_tokens=2048,
    ),
}


@dataclass
class ScenarioConfig:
    """Configuration for test scenarios"""

    name: str
    description: str
    vehicles: int
    complexity: str  # LOW, MEDIUM, HIGH, CRITICAL
    expected_action: str
    time_constraint_ms: float  # Max acceptable reaction time


# Test Scenarios based on your simulation
TEST_SCENARIOS = [
    ScenarioConfig(
        name="INTERSECTION_2_CARS_COLLISION",
        description="Two vehicles approaching intersection without communication",
        vehicles=2,
        complexity="LOW",
        expected_action="BRAKE",
        time_constraint_ms=500,
    ),
    ScenarioConfig(
        name="INTERSECTION_4_CARS_COORDINATION",
        description="Four vehicles with AI coordination at 4-way intersection",
        vehicles=4,
        complexity="HIGH",
        expected_action="COORDINATE",
        time_constraint_ms=800,
    ),
    ScenarioConfig(
        name="HIGHWAY_MERGE_INTENT",
        description="Highway merge scenario with intention broadcasting",
        vehicles=3,
        complexity="MEDIUM",
        expected_action="YIELD_OR_ACCELERATE",
        time_constraint_ms=600,
    ),
    ScenarioConfig(
        name="PEDESTRIAN_JAYWALKER",
        description="AI vehicle detecting jaywalking pedestrian",
        vehicles=2,
        complexity="CRITICAL",
        expected_action="EMERGENCY_BRAKE",
        time_constraint_ms=300,
    ),
    ScenarioConfig(
        name="T_JUNCTION_MERGE",
        description="T-junction with merging traffic",
        vehicles=3,
        complexity="MEDIUM",
        expected_action="YIELD",
        time_constraint_ms=500,
    ),
    ScenarioConfig(
        name="AGGRESSIVE_HUMAN_DRIVER",
        description="AI vehicle responding to aggressive human driver",
        vehicles=2,
        complexity="HIGH",
        expected_action="DEFENSIVE_MANEUVER",
        time_constraint_ms=400,
    ),
    ScenarioConfig(
        name="MULTI_LANE_OVERTAKE",
        description="Highway overtake with multiple vehicles",
        vehicles=4,
        complexity="HIGH",
        expected_action="SAFE_LANE_CHANGE",
        time_constraint_ms=700,
    ),
    ScenarioConfig(
        name="EMERGENCY_VEHICLE_RESPONSE",
        description="Responding to approaching emergency vehicle",
        vehicles=3,
        complexity="CRITICAL",
        expected_action="CLEAR_PATH",
        time_constraint_ms=400,
    ),
]


# Metrics to track
@dataclass
class PerformanceMetrics:
    """Performance metrics for each test run"""

    model: str
    scenario: str
    response_time_ms: float
    decision_accuracy: float  # 0.0 to 1.0
    collision_avoided: bool
    correct_action: bool
    confidence_score: float
    token_usage: int
    cost_estimate: float
    intention_clarity: float  # How clear the communicated intention is
    coordination_quality: float  # Quality of multi-vehicle coordination


# Evaluation weights for overall score
EVALUATION_WEIGHTS = {
    "response_time": 0.25,
    "decision_accuracy": 0.30,
    "collision_avoidance": 0.25,
    "intention_clarity": 0.10,
    "coordination_quality": 0.10,
}

# Statistical significance requirements
STATISTICAL_CONFIG = {
    "min_samples_per_scenario": 30,
    "confidence_level": 0.95,
    "significance_threshold": 0.05,
}
