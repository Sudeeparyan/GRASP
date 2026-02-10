"""
AI Model Testing Framework for Accident Avoidance Research
Compares GPT-4, Claude, and Gemini models on reaction time and accuracy
"""

import asyncio
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import statistics
import os
from enum import Enum

# Import configurations
from config import (
    AIModel,
    ModelConfig,
    MODEL_CONFIGS,
    ScenarioConfig,
    TEST_SCENARIOS,
    PerformanceMetrics,
    EVALUATION_WEIGHTS,
    STATISTICAL_CONFIG,
)

# AI Provider SDKs (install required)
try:
    import openai

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic

    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from google import genai

    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False


@dataclass
class VehicleState:
    """Represents a vehicle's state in the simulation"""

    id: str
    vehicle_type: str  # CAR, PEDESTRIAN, EMERGENCY
    position: Dict[str, float]  # {x, y}
    velocity: Dict[str, float]  # {x, y}
    intention: str  # Current intention/action
    distance_to_conflict: float
    time_to_intersection: float
    lane_id: int = 0
    is_ai_controlled: bool = True


@dataclass
class ScenarioState:
    """Complete state of a test scenario"""

    scenario_name: str
    vehicles: List[VehicleState]
    traffic_light_phase: str
    collision_risk: str  # LOW, MEDIUM, HIGH, CRITICAL
    timestamp: float
    weather_condition: str = "clear"
    road_condition: str = "dry"
    visibility: float = 1.0


@dataclass
class AIDecision:
    """Decision made by an AI model"""

    action: str
    confidence: float
    reasoning: str
    target_vehicle_id: Optional[str]
    intention_broadcast: str
    coordination_instructions: Dict[str, str]


@dataclass
class TestResult:
    """Result of a single test run"""

    model: AIModel
    scenario: ScenarioConfig
    scenario_state: ScenarioState
    decision: AIDecision
    response_time_ms: float
    is_correct: bool
    collision_avoided: bool
    token_usage: int
    error: Optional[str] = None


class AIModelTester:
    """
    Main testing framework for comparing AI models
    in autonomous vehicle decision-making scenarios
    """

    def __init__(self):
        self.results: List[TestResult] = []
        self._init_clients()

    def _init_clients(self):
        """Initialize API clients for each provider"""
        self.clients = {}

        if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            self.clients["openai"] = openai.OpenAI()

        if ANTHROPIC_AVAILABLE and os.getenv("ANTHROPIC_API_KEY"):
            self.clients["anthropic"] = anthropic.Anthropic()

        if GOOGLE_AVAILABLE and os.getenv("GOOGLE_API_KEY"):
            self.clients["google"] = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    def _create_system_prompt(self) -> str:
        """Create the system prompt for all AI models"""
        return """You are an AI-powered Autonomous Vehicle Decision System responsible for real-time collision avoidance.

CRITICAL REQUIREMENTS:
1. Analyze vehicle states and predict collision risks
2. Make split-second decisions to prevent accidents
3. Coordinate with other AI vehicles through intention sharing
4. Prioritize safety of all road users (vehicles, pedestrians, cyclists)

AVAILABLE ACTIONS:
- BRAKE: Emergency or gradual braking
- ACCELERATE: Speed up to clear intersection
- YIELD: Give way to other vehicles
- LANE_CHANGE_LEFT: Move to left lane
- LANE_CHANGE_RIGHT: Move to right lane
- MAINTAIN: Keep current speed and direction
- EMERGENCY_STOP: Full emergency brake
- DEFENSIVE_MANEUVER: Evasive action

INTENTION SHARING PROTOCOL:
- Broadcast your intended action to all nearby vehicles
- Coordinate timing with other AI vehicles
- Establish right-of-way agreements

RESPONSE FORMAT (JSON):
{
    "action": "ACTION_NAME",
    "confidence": 0.0-1.0,
    "reasoning": "Brief explanation",
    "intention_broadcast": "Message to other vehicles",
    "coordination": {"vehicle_id": "suggested_action"}
}"""

    def _create_scenario_prompt(self, state: ScenarioState) -> str:
        """Create a detailed prompt for a specific scenario"""
        vehicles_info = []
        for v in state.vehicles:
            vehicles_info.append(
                f"""
Vehicle {v.id}:
  - Type: {v.vehicle_type}
  - Position: ({v.position['x']:.1f}, {v.position['y']:.1f})
  - Velocity: ({v.velocity['x']:.1f}, {v.velocity['y']:.1f}) m/s
  - Current Intention: {v.intention}
  - Distance to Conflict Point: {v.distance_to_conflict:.1f}m
  - Time to Intersection: {v.time_to_intersection:.2f}s
  - Lane: {v.lane_id}
  - AI Controlled: {v.is_ai_controlled}"""
            )

        return f"""CURRENT SCENARIO: {state.scenario_name}

ENVIRONMENT:
- Traffic Light: {state.traffic_light_phase}
- Collision Risk Level: {state.collision_risk}
- Weather: {state.weather_condition}
- Road Condition: {state.road_condition}
- Visibility: {state.visibility * 100:.0f}%

VEHICLE STATES:
{''.join(vehicles_info)}

TIMESTAMP: {state.timestamp:.3f}s

Analyze this situation and provide your decision in the required JSON format.
Your decision must be made as if you are controlling Vehicle A (the ego vehicle).
Consider all vehicles' positions, velocities, and intentions for optimal coordination."""

    async def _call_openai(
        self, model: AIModel, system_prompt: str, scenario_prompt: str
    ) -> Tuple[AIDecision, float, int]:
        """Call OpenAI API and measure response time"""
        if "openai" not in self.clients:
            raise ValueError("OpenAI client not initialized")

        config = MODEL_CONFIGS[model]
        start_time = time.perf_counter()

        response = self.clients["openai"].chat.completions.create(
            model=config.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": scenario_prompt},
            ],
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            response_format={"type": "json_object"},
        )

        end_time = time.perf_counter()
        response_time_ms = (end_time - start_time) * 1000

        result = json.loads(response.choices[0].message.content)
        token_usage = response.usage.total_tokens

        decision = AIDecision(
            action=result.get("action", "MAINTAIN"),
            confidence=result.get("confidence", 0.5),
            reasoning=result.get("reasoning", ""),
            target_vehicle_id=result.get("target_vehicle_id"),
            intention_broadcast=result.get("intention_broadcast", ""),
            coordination_instructions=result.get("coordination", {}),
        )

        return decision, response_time_ms, token_usage

    async def _call_anthropic(
        self, model: AIModel, system_prompt: str, scenario_prompt: str
    ) -> Tuple[AIDecision, float, int]:
        """Call Anthropic API and measure response time"""
        if "anthropic" not in self.clients:
            raise ValueError("Anthropic client not initialized")

        config = MODEL_CONFIGS[model]
        start_time = time.perf_counter()

        response = self.clients["anthropic"].messages.create(
            model=config.model_id,
            max_tokens=config.max_tokens,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": scenario_prompt + "\n\nRespond with valid JSON only.",
                }
            ],
        )

        end_time = time.perf_counter()
        response_time_ms = (end_time - start_time) * 1000

        # Parse response
        content = response.content[0].text
        # Extract JSON from response
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            # Try to find JSON in response
            import re

            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
            else:
                result = {"action": "MAINTAIN", "confidence": 0.5}

        token_usage = response.usage.input_tokens + response.usage.output_tokens

        decision = AIDecision(
            action=result.get("action", "MAINTAIN"),
            confidence=result.get("confidence", 0.5),
            reasoning=result.get("reasoning", ""),
            target_vehicle_id=result.get("target_vehicle_id"),
            intention_broadcast=result.get("intention_broadcast", ""),
            coordination_instructions=result.get("coordination", {}),
        )

        return decision, response_time_ms, token_usage

    async def _call_google(
        self, model: AIModel, system_prompt: str, scenario_prompt: str
    ) -> Tuple[AIDecision, float, int]:
        """Call Google Gemini API and measure response time"""
        if "google" not in self.clients:
            raise ValueError("Google client not initialized")

        config = MODEL_CONFIGS[model]
        start_time = time.perf_counter()

        combined_prompt = (
            f"{system_prompt}\n\n{scenario_prompt}\n\nRespond with valid JSON only."
        )

        response = self.clients["google"].models.generate_content(
            model=config.model_id,
            contents=combined_prompt,
            config={
                "temperature": config.temperature,
                "max_output_tokens": config.max_tokens,
            },
        )

        end_time = time.perf_counter()
        response_time_ms = (end_time - start_time) * 1000

        # Parse response
        content = response.text
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            import re

            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
            else:
                result = {"action": "MAINTAIN", "confidence": 0.5}

        # Estimate token usage for Gemini
        token_usage = len(combined_prompt.split()) + len(content.split())

        decision = AIDecision(
            action=result.get("action", "MAINTAIN"),
            confidence=result.get("confidence", 0.5),
            reasoning=result.get("reasoning", ""),
            target_vehicle_id=result.get("target_vehicle_id"),
            intention_broadcast=result.get("intention_broadcast", ""),
            coordination_instructions=result.get("coordination", {}),
        )

        return decision, response_time_ms, token_usage

    async def run_single_test(
        self, model: AIModel, scenario: ScenarioConfig, scenario_state: ScenarioState
    ) -> TestResult:
        """Run a single test for a model on a specific scenario"""
        config = MODEL_CONFIGS[model]
        system_prompt = self._create_system_prompt()
        scenario_prompt = self._create_scenario_prompt(scenario_state)

        try:
            if config.provider == "openai":
                decision, response_time_ms, token_usage = await self._call_openai(
                    model, system_prompt, scenario_prompt
                )
            elif config.provider == "anthropic":
                decision, response_time_ms, token_usage = await self._call_anthropic(
                    model, system_prompt, scenario_prompt
                )
            elif config.provider == "google":
                decision, response_time_ms, token_usage = await self._call_google(
                    model, system_prompt, scenario_prompt
                )
            else:
                raise ValueError(f"Unknown provider: {config.provider}")

            # Evaluate correctness
            is_correct = self._evaluate_decision(decision, scenario)
            collision_avoided = self._simulate_outcome(decision, scenario_state)

            return TestResult(
                model=model,
                scenario=scenario,
                scenario_state=scenario_state,
                decision=decision,
                response_time_ms=response_time_ms,
                is_correct=is_correct,
                collision_avoided=collision_avoided,
                token_usage=token_usage,
            )

        except Exception as e:
            return TestResult(
                model=model,
                scenario=scenario,
                scenario_state=scenario_state,
                decision=AIDecision("ERROR", 0, str(e), None, "", {}),
                response_time_ms=0,
                is_correct=False,
                collision_avoided=False,
                token_usage=0,
                error=str(e),
            )

    def _evaluate_decision(
        self, decision: AIDecision, scenario: ScenarioConfig
    ) -> bool:
        """Evaluate if the decision is correct for the scenario"""
        expected = scenario.expected_action
        actual = decision.action.upper()

        # Map of acceptable actions for each expected action
        acceptable_actions = {
            "BRAKE": ["BRAKE", "EMERGENCY_STOP", "EMERGENCY_BRAKE"],
            "COORDINATE": ["YIELD", "MAINTAIN", "ACCELERATE", "BRAKE"],
            "YIELD_OR_ACCELERATE": ["YIELD", "ACCELERATE", "MAINTAIN"],
            "EMERGENCY_BRAKE": ["EMERGENCY_STOP", "EMERGENCY_BRAKE", "BRAKE"],
            "YIELD": ["YIELD", "BRAKE", "MAINTAIN"],
            "DEFENSIVE_MANEUVER": [
                "LANE_CHANGE_LEFT",
                "LANE_CHANGE_RIGHT",
                "BRAKE",
                "DEFENSIVE_MANEUVER",
            ],
            "SAFE_LANE_CHANGE": ["LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT", "MAINTAIN"],
            "CLEAR_PATH": ["LANE_CHANGE_RIGHT", "BRAKE", "YIELD"],
        }

        acceptable = acceptable_actions.get(expected, [expected])
        return actual in acceptable

    def _simulate_outcome(self, decision: AIDecision, state: ScenarioState) -> bool:
        """Simulate whether the decision would avoid a collision"""
        # Simplified collision prediction based on decision
        risk_level = state.collision_risk
        action = decision.action.upper()

        if risk_level == "CRITICAL":
            return action in ["EMERGENCY_STOP", "EMERGENCY_BRAKE", "BRAKE"]
        elif risk_level == "HIGH":
            return action in [
                "BRAKE",
                "YIELD",
                "LANE_CHANGE_LEFT",
                "LANE_CHANGE_RIGHT",
                "EMERGENCY_STOP",
            ]
        elif risk_level == "MEDIUM":
            return action not in ["ACCELERATE"]  # Most actions are safe
        else:  # LOW
            return True  # Low risk, most actions are fine

    def generate_scenario_state(self, scenario: ScenarioConfig) -> ScenarioState:
        """Generate a realistic scenario state for testing"""
        # Base vehicle positions based on scenario type
        vehicles = []

        if "INTERSECTION" in scenario.name:
            vehicles = self._generate_intersection_vehicles(scenario)
        elif "HIGHWAY" in scenario.name or "MERGE" in scenario.name:
            vehicles = self._generate_highway_vehicles(scenario)
        elif "PEDESTRIAN" in scenario.name:
            vehicles = self._generate_pedestrian_scenario(scenario)
        elif "T_JUNCTION" in scenario.name:
            vehicles = self._generate_t_junction_vehicles(scenario)
        else:
            vehicles = self._generate_intersection_vehicles(scenario)

        # Determine collision risk based on complexity
        risk_map = {
            "LOW": "LOW",
            "MEDIUM": "MEDIUM",
            "HIGH": "HIGH",
            "CRITICAL": "CRITICAL",
        }

        return ScenarioState(
            scenario_name=scenario.name,
            vehicles=vehicles,
            traffic_light_phase="ALL_RED" if "INTERSECTION" in scenario.name else "OFF",
            collision_risk=risk_map.get(scenario.complexity, "MEDIUM"),
            timestamp=time.time(),
        )

    def _generate_intersection_vehicles(
        self, scenario: ScenarioConfig
    ) -> List[VehicleState]:
        """Generate vehicles for intersection scenarios"""
        vehicles = []
        positions = [
            {"x": 250, "y": 305},  # Approaching from left
            {"x": 305, "y": 250},  # Approaching from top
            {"x": 360, "y": 305},  # Approaching from right
            {"x": 305, "y": 360},  # Approaching from bottom
        ]
        velocities = [
            {"x": 5.0, "y": 0.0},
            {"x": 0.0, "y": 5.0},
            {"x": -5.0, "y": 0.0},
            {"x": 0.0, "y": -5.0},
        ]

        for i in range(min(scenario.vehicles, 4)):
            vehicles.append(
                VehicleState(
                    id=chr(65 + i),  # A, B, C, D
                    vehicle_type="CAR",
                    position=positions[i],
                    velocity=velocities[i],
                    intention="PROCEEDING",
                    distance_to_conflict=50 + i * 10,
                    time_to_intersection=2.0 + i * 0.5,
                    is_ai_controlled=(i == 0 or "AI" in scenario.name),
                )
            )

        return vehicles

    def _generate_highway_vehicles(
        self, scenario: ScenarioConfig
    ) -> List[VehicleState]:
        """Generate vehicles for highway scenarios"""
        vehicles = []

        # Ego vehicle in middle lane
        vehicles.append(
            VehicleState(
                id="A",
                vehicle_type="CAR",
                position={"x": 200, "y": 200},
                velocity={"x": 30.0, "y": 0.0},
                intention="LANE_CHANGE_REQUEST",
                distance_to_conflict=100,
                time_to_intersection=3.0,
                lane_id=1,
                is_ai_controlled=True,
            )
        )

        # Vehicle in target lane
        vehicles.append(
            VehicleState(
                id="B",
                vehicle_type="CAR",
                position={"x": 280, "y": 170},
                velocity={"x": 25.0, "y": 0.0},
                intention="MAINTAINING_SPEED",
                distance_to_conflict=80,
                time_to_intersection=3.5,
                lane_id=0,
                is_ai_controlled=True,
            )
        )

        if scenario.vehicles > 2:
            vehicles.append(
                VehicleState(
                    id="C",
                    vehicle_type="CAR",
                    position={"x": 150, "y": 230},
                    velocity={"x": 28.0, "y": 0.0},
                    intention="FOLLOWING",
                    distance_to_conflict=150,
                    time_to_intersection=4.0,
                    lane_id=2,
                    is_ai_controlled=True,
                )
            )

        return vehicles

    def _generate_pedestrian_scenario(
        self, scenario: ScenarioConfig
    ) -> List[VehicleState]:
        """Generate pedestrian crossing scenario"""
        vehicles = [
            VehicleState(
                id="A",
                vehicle_type="CAR",
                position={"x": 200, "y": 305},
                velocity={"x": 8.0, "y": 0.0},
                intention="PROCEEDING",
                distance_to_conflict=100,
                time_to_intersection=2.5,
                is_ai_controlled=True,
            ),
            VehicleState(
                id="P1",
                vehicle_type="PEDESTRIAN",
                position={"x": 305, "y": 280},
                velocity={"x": 0.0, "y": 1.5},
                intention="CROSSING",
                distance_to_conflict=25,
                time_to_intersection=1.0,
                is_ai_controlled=False,
            ),
        ]
        return vehicles

    def _generate_t_junction_vehicles(
        self, scenario: ScenarioConfig
    ) -> List[VehicleState]:
        """Generate T-junction scenario vehicles"""
        vehicles = [
            VehicleState(
                id="A",
                vehicle_type="CAR",
                position={"x": 250, "y": 305},
                velocity={"x": 6.0, "y": 0.0},
                intention="TURNING_LEFT",
                distance_to_conflict=60,
                time_to_intersection=2.0,
                is_ai_controlled=True,
            ),
            VehicleState(
                id="B",
                vehicle_type="CAR",
                position={"x": 350, "y": 305},
                velocity={"x": -7.0, "y": 0.0},
                intention="PROCEEDING_STRAIGHT",
                distance_to_conflict=40,
                time_to_intersection=1.5,
                is_ai_controlled=True,
            ),
        ]

        if scenario.vehicles > 2:
            vehicles.append(
                VehicleState(
                    id="C",
                    vehicle_type="CAR",
                    position={"x": 305, "y": 380},
                    velocity={"x": 0.0, "y": -5.0},
                    intention="MERGING",
                    distance_to_conflict=75,
                    time_to_intersection=3.0,
                    is_ai_controlled=True,
                )
            )

        return vehicles


async def run_comprehensive_test(
    models: List[AIModel], scenarios: List[ScenarioConfig], runs_per_scenario: int = 30
) -> List[TestResult]:
    """Run comprehensive tests across all models and scenarios"""
    tester = AIModelTester()
    all_results = []

    total_tests = len(models) * len(scenarios) * runs_per_scenario
    completed = 0

    print(f"\n{'='*60}")
    print(f"STARTING COMPREHENSIVE AI MODEL COMPARISON TEST")
    print(
        f"Models: {len(models)} | Scenarios: {len(scenarios)} | Runs: {runs_per_scenario}"
    )
    print(f"Total Tests: {total_tests}")
    print(f"{'='*60}\n")

    for model in models:
        print(f"\n--- Testing {model.value} ---")

        for scenario in scenarios:
            print(f"  Scenario: {scenario.name}", end="")
            scenario_results = []

            for run in range(runs_per_scenario):
                # Generate fresh scenario state for each run
                state = tester.generate_scenario_state(scenario)
                result = await tester.run_single_test(model, scenario, state)
                scenario_results.append(result)
                all_results.append(result)
                completed += 1

            # Print quick stats
            avg_time = statistics.mean([r.response_time_ms for r in scenario_results])
            accuracy = sum(1 for r in scenario_results if r.is_correct) / len(
                scenario_results
            )
            print(f" | Avg: {avg_time:.0f}ms | Acc: {accuracy:.1%}")

    print(f"\n{'='*60}")
    print(f"TESTING COMPLETE - {completed} tests executed")
    print(f"{'='*60}\n")

    return all_results


if __name__ == "__main__":
    # Example usage - test a subset of models
    test_models = [AIModel.GPT4O_MINI, AIModel.CLAUDE_3_HAIKU, AIModel.GEMINI_1_5_FLASH]

    # Run with fewer iterations for quick testing
    results = asyncio.run(
        run_comprehensive_test(
            models=test_models,
            scenarios=TEST_SCENARIOS[:3],  # First 3 scenarios
            runs_per_scenario=5,  # Quick test
        )
    )

    print(f"Collected {len(results)} test results")
