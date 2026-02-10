"""
Emergency Fallback Service
==========================
Provides pre-scripted demo data when AI/API services fail.
This ensures reliable demo presentations.
"""

import json
import os
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

logger = logging.getLogger(__name__)

# Path to emergency JSON files
EMERGENCY_CODE_DIR = Path(__file__).parent.parent / "emergency_code"


class EmergencyFallbackService:
    """
    Emergency fallback service that provides pre-scripted simulation data.
    Used when AI APIs are unavailable or for reliable demo presentations.
    """

    def __init__(self):
        self.scenarios: Dict[str, Dict[str, Any]] = {}
        self.current_step: Dict[str, int] = {}  # Track current step per scenario/mode
        self._load_all_scenarios()

    def _load_all_scenarios(self):
        """Load all emergency scenario JSON files"""
        try:
            if not EMERGENCY_CODE_DIR.exists():
                logger.warning(
                    f"Emergency code directory not found: {EMERGENCY_CODE_DIR}"
                )
                return

            for json_file in EMERGENCY_CODE_DIR.glob("*.json"):
                try:
                    with open(json_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        scenario_key = f"{data['scenario']}_{data['mode']}"
                        self.scenarios[scenario_key] = data
                        self.current_step[scenario_key] = 0
                        logger.info(f"✅ Loaded emergency scenario: {scenario_key}")
                except Exception as e:
                    logger.error(f"Failed to load {json_file}: {e}")

            logger.info(f"📦 Loaded {len(self.scenarios)} emergency scenarios")
        except Exception as e:
            logger.error(f"Error loading emergency scenarios: {e}")

    def get_available_scenarios(self) -> List[str]:
        """Get list of available emergency scenarios"""
        return list(self.scenarios.keys())

    def reset_scenario(self, scenario: str, with_ai: bool = True):
        """Reset a scenario to step 0"""
        mode = "with_ai" if with_ai else "without_ai"
        scenario_key = f"{scenario}_{mode}"
        if scenario_key in self.current_step:
            self.current_step[scenario_key] = 0
            logger.info(f"Reset scenario: {scenario_key}")

    def get_step_data(
        self, scenario: str, with_ai: bool = True, step: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Get step data for a scenario.

        Args:
            scenario: Scenario name (e.g., 'highway_merge', 'intersection')
            with_ai: Whether to use AI-enabled scenario
            step: Specific step number, or None to get next step

        Returns:
            Step data including vehicles, AI decisions, coordination info
        """
        mode = "with_ai" if with_ai else "without_ai"
        scenario_key = f"{scenario}_{mode}"

        if scenario_key not in self.scenarios:
            # Try alternative naming
            alt_scenario = scenario.replace("_", "-")
            scenario_key = f"{alt_scenario}_{mode}"
            if scenario_key not in self.scenarios:
                logger.warning(f"Scenario not found: {scenario_key}")
                return None

        scenario_data = self.scenarios[scenario_key]
        steps = scenario_data.get("steps", [])

        if not steps:
            return None

        # Determine which step to return
        if step is not None:
            # Find step by step number
            target_step = None
            for s in steps:
                if s["step"] == step:
                    target_step = s
                    break
            if target_step is None:
                # Return closest step
                target_step = min(steps, key=lambda x: abs(x["step"] - step))
            return self._format_step_response(scenario_data, target_step, with_ai)
        else:
            # Auto-advance to next step
            current_idx = self.current_step.get(scenario_key, 0)
            if current_idx >= len(steps):
                current_idx = len(steps) - 1

            step_data = steps[current_idx]
            self.current_step[scenario_key] = current_idx + 1

            return self._format_step_response(scenario_data, step_data, with_ai)

    def _format_step_response(
        self, scenario_data: Dict, step_data: Dict, with_ai: bool
    ) -> Dict[str, Any]:
        """Format step data into API response format"""
        return {
            "scenario": scenario_data.get("scenario"),
            "mode": scenario_data.get("mode"),
            "step": step_data.get("step"),
            "timestamp": step_data.get("timestamp"),
            "vehicles": step_data.get("vehicles", []),
            "ai_decisions": step_data.get("ai_decisions", []),
            "coordination": step_data.get("coordination", {}),
            "collision_event": step_data.get("collision_event"),
            "warning": step_data.get("warning"),
            "log": step_data.get("log"),
            "is_emergency_fallback": True,
        }

    def get_full_scenario(
        self, scenario: str, with_ai: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Get the full scenario data including all steps"""
        mode = "with_ai" if with_ai else "without_ai"
        scenario_key = f"{scenario}_{mode}"

        if scenario_key not in self.scenarios:
            alt_scenario = scenario.replace("_", "-")
            scenario_key = f"{alt_scenario}_{mode}"

        return self.scenarios.get(scenario_key)

    def get_decision(
        self, vehicle_id: str, scenario: str, with_ai: bool = True, step: int = 0
    ) -> Dict[str, Any]:
        """
        Get AI decision for a specific vehicle at a given step.

        Returns a decision in the standard API format.
        """
        step_data = self.get_step_data(scenario, with_ai, step)

        if not step_data:
            # Return default maintain action
            return {
                "vehicle_id": vehicle_id,
                "action": "MAINTAIN_SPEED",
                "steering": 0,
                "acceleration": 0,
                "intention": "MAINTAIN_LANE",
                "confidence": 0.9,
                "reasoning": "Emergency fallback - default action",
                "response_time_ms": 50,
                "model_used": "emergency_fallback",
                "is_emergency_fallback": True,
            }

        # Find decision for the specific vehicle
        ai_decisions = step_data.get("ai_decisions", [])
        for decision in ai_decisions:
            if decision.get("vehicle_id") == vehicle_id:
                return {
                    "vehicle_id": vehicle_id,
                    "action": decision.get("action", "MAINTAIN_SPEED"),
                    "steering": decision.get("steering", 0),
                    "acceleration": decision.get("acceleration", 0),
                    "intention": decision.get("action", "MAINTAIN_LANE"),
                    "confidence": decision.get("confidence", 0.9),
                    "reasoning": decision.get(
                        "reasoning", "Emergency fallback decision"
                    ),
                    "response_time_ms": 45,
                    "model_used": "emergency_fallback",
                    "is_emergency_fallback": True,
                    "coordination_info": step_data.get("coordination", {}),
                }

        # Vehicle not found in decisions, return default
        return {
            "vehicle_id": vehicle_id,
            "action": "MAINTAIN_SPEED",
            "steering": 0,
            "acceleration": 0,
            "intention": "MAINTAIN_LANE",
            "confidence": 0.85,
            "reasoning": "Emergency fallback - vehicle not in decision list",
            "response_time_ms": 40,
            "model_used": "emergency_fallback",
            "is_emergency_fallback": True,
        }

    def get_comparison_results(self, scenario: str) -> Dict[str, Any]:
        """
        Get pre-computed comparison results for AI vs No-AI.
        Perfect for reliable demo presentations.
        """
        with_ai = self.get_full_scenario(scenario, with_ai=True)
        without_ai = self.get_full_scenario(scenario, with_ai=False)

        results = {
            "scenario": scenario,
            "timestamp": "2026-01-09T00:00:00",
            "is_emergency_fallback": True,
            "comparison": {},
        }

        if with_ai:
            results["comparison"]["with_ai"] = {
                "mode": "AI with Intention Sharing",
                "collision": with_ai.get("outcome", {}).get("collision", False),
                "safety_score": with_ai.get("outcome", {}).get("safety_score", 100.0),
                "avg_speed": with_ai.get("outcome", {}).get("avg_speed", 22.5),
                "coordination_events": with_ai.get("outcome", {}).get(
                    "coordination_events", 5
                ),
                "total_steps": with_ai.get("total_steps", 100),
                "summary": with_ai.get("summary", {}),
            }

        if without_ai:
            results["comparison"]["without_ai"] = {
                "mode": "No AI (Baseline)",
                "collision": without_ai.get("outcome", {}).get("collision", True),
                "collision_step": without_ai.get("outcome", {}).get("collision_step"),
                "safety_score": without_ai.get("outcome", {}).get("safety_score", 0.0),
                "avg_speed": without_ai.get("outcome", {}).get("avg_speed", 18.0),
                "coordination_events": 0,
                "total_steps": without_ai.get("total_steps", 50),
                "summary": without_ai.get("summary", {}),
            }

        return results


# Global instance for easy access
_fallback_service: Optional[EmergencyFallbackService] = None


def get_fallback_service() -> EmergencyFallbackService:
    """Get or create the global fallback service instance"""
    global _fallback_service
    if _fallback_service is None:
        _fallback_service = EmergencyFallbackService()
    return _fallback_service


# Helper functions for quick access
def get_emergency_step(scenario: str, with_ai: bool = True, step: int = None):
    """Quick helper to get step data"""
    return get_fallback_service().get_step_data(scenario, with_ai, step)


def get_emergency_decision(
    vehicle_id: str, scenario: str, with_ai: bool = True, step: int = 0
):
    """Quick helper to get decision for a vehicle"""
    return get_fallback_service().get_decision(vehicle_id, scenario, with_ai, step)


def reset_emergency_scenario(scenario: str, with_ai: bool = True):
    """Quick helper to reset scenario"""
    return get_fallback_service().reset_scenario(scenario, with_ai)
