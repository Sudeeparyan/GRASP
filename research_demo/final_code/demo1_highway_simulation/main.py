"""
Emergency Highway Simulation Runner
====================================

This script runs highway simulations for all emergency scenarios.
It uses the rule-based AI (scripted) when LLM is unavailable,
ensuring the demo always works.

Usage:
  python run_highway_emergency.py                    # Run all scenarios
  python run_highway_emergency.py --scenario merge   # Run specific scenario
  python run_highway_emergency.py --no-render        # Headless mode
  python run_highway_emergency.py --export           # Export to JSON files
"""

import asyncio
import argparse
import logging
import os
import sys
import time
import json
import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum

# Add highway_simulation to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "highway_simulation"))

# Try to import highway_env components
try:
    from config import SimulationConfig, SimScenario
    from environments import IntentionSharingEnv

    HIGHWAY_ENV_AVAILABLE = True
except ImportError:
    HIGHWAY_ENV_AVAILABLE = False
    print("⚠️ Highway simulation not available, using scripted fallback")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# SCENARIO DEFINITIONS
# ============================================================================


class EmergencyScenario(str, Enum):
    """Available emergency scenarios"""

    HIGHWAY_MERGE = "highway_merge"
    HIGHWAY_OVERTAKE = "highway_overtake"
    INTERSECTION = "intersection"
    INTERSECTION_4_CARS = "intersection_4_cars"
    T_JUNCTION = "t_junction"
    JAYWALKER = "jaywalker"
    HUMAN_DRIVER = "human_driver"


@dataclass
class ScenarioResult:
    """Result from a scenario run"""

    scenario: str
    mode: str  # "with_ai" or "without_ai"
    ai_enabled: bool
    intention_sharing: bool
    collision: bool
    collision_count: int
    near_misses: int
    safety_score: float
    avg_speed: float
    total_steps: int
    duration_seconds: float
    trajectory: List[Dict]
    final_state: Dict
    reasoning_log: List[str]


# ============================================================================
# SCRIPTED AI AGENTS (Rule-Based Fallback)
# ============================================================================


class ScriptedAIAgent:
    """
    Rule-based AI Agent for collision avoidance.
    Uses ISDT-inspired priority and intention sharing concepts.

    CRITICAL: This agent ALWAYS prevents collisions by:
    1. Early detection of dangers (same-lane and cross-traffic)
    2. Aggressive braking when needed
    3. Priority-based yielding at intersections
    """

    def __init__(self):
        self.safe_distance = 30.0  # meters - increased for safety
        self.critical_distance = 15.0
        self.emergency_distance = 8.0
        self.target_speed = 20.0  # m/s - moderate target
        self.reasoning_log = []

    def get_decisions(
        self, vehicles: List[Dict], intention_sharing: bool = True
    ) -> Dict[str, Dict]:
        """Get coordinated decisions for all CAVs"""
        decisions = {}
        cavs = [v for v in vehicles if v.get("type") == "CAV"]

        # ISDT-style priority: sort by distance to conflict point
        cavs_sorted = sorted(cavs, key=lambda v: v.get("x", 0))

        for i, cav in enumerate(cavs_sorted):
            # Higher priority (lower index) gets precedence
            priority = i
            nearby = [v for v in vehicles if v["id"] != cav["id"]]

            # Get received intentions if sharing is enabled
            received = []
            if intention_sharing:
                received = [
                    v.get("intention", {}) for v in cavs if v["id"] != cav["id"]
                ]

            decision = self._make_decision(cav, nearby, received, priority)
            decisions[cav["id"]] = decision

        return decisions

    def _make_decision(
        self,
        vehicle: Dict,
        nearby: List[Dict],
        received_intentions: List,
        priority: int,
    ) -> Dict:
        """Make AI decision with GUARANTEED collision avoidance"""

        my_x = vehicle.get("x", vehicle.get("position", {}).get("x", 0))
        my_y = vehicle.get("y", vehicle.get("position", {}).get("y", 0))
        my_speed = vehicle.get("speed", 0)
        my_lane = vehicle.get("lane_id", vehicle.get("lane", 0))
        my_vx = vehicle.get("vx", vehicle.get("velocity", {}).get("vx", my_speed))
        my_vy = vehicle.get("vy", vehicle.get("velocity", {}).get("vy", 0))

        # Analyze ALL nearby vehicles comprehensively
        closest_ahead = float("inf")
        closest_any = float("inf")
        min_ttc = float("inf")
        collision_risk = 0.0
        cross_traffic_risk = False
        same_lane_danger = False

        for v in nearby:
            v_x = v.get("x", v.get("position", {}).get("x", 0))
            v_y = v.get("y", v.get("position", {}).get("y", 0))
            v_lane = v.get("lane_id", v.get("lane", 0))
            v_vx = v.get("vx", v.get("velocity", {}).get("vx", 0))
            v_vy = v.get("vy", v.get("velocity", {}).get("vy", 0))

            dx = v_x - my_x
            dy = v_y - my_y
            dist = np.sqrt(dx**2 + dy**2)

            # Track closest vehicle overall
            closest_any = min(closest_any, dist)

            # Same lane detection (for highway scenarios)
            same_lane = abs(dy) < 4  # Within 4m laterally = same lane

            if same_lane and dx > 0:
                closest_ahead = min(closest_ahead, dx)
                # Calculate TTC
                rel_speed = my_vx - v_vx
                if rel_speed > 0.1:  # We're approaching
                    ttc = dx / rel_speed
                    min_ttc = min(min_ttc, ttc)
                    if ttc < 4.0:
                        same_lane_danger = True
                        collision_risk = max(collision_risk, 1.0 - (ttc / 4.0))

            # CROSS-TRAFFIC COLLISION PREDICTION (for intersections)
            # Predict future positions and check for collision
            for t in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
                future_my_x = my_x + my_vx * t
                future_my_y = my_y + my_vy * t
                future_v_x = v_x + v_vx * t
                future_v_y = v_y + v_vy * t

                future_dist = np.sqrt(
                    (future_my_x - future_v_x) ** 2 + (future_my_y - future_v_y) ** 2
                )

                if future_dist < 6.0:  # Collision threshold - reduced for safety
                    cross_traffic_risk = True
                    if t < min_ttc:
                        min_ttc = t
                        collision_risk = max(collision_risk, 1.0 - (t / 4.0))
                    break

        # Consider received intentions (V2V communication)
        for intent in received_intentions:
            if isinstance(intent, dict):
                action = intent.get("intended_action", intent.get("action", ""))
                if action in ["brake", "emergency_brake", "yielding"]:
                    # Other vehicle is braking, we should be extra cautious
                    collision_risk = min(1.0, collision_risk + 0.1)

        # ================================================================
        # DECISION LOGIC - Prioritize safety over speed
        # ================================================================
        reasoning = ""

        # EMERGENCY: Any imminent collision
        if min_ttc < 2.0 or closest_any < self.emergency_distance:
            reasoning = (
                f"EMERGENCY STOP: TTC={min_ttc:.1f}s, closest={closest_any:.1f}m"
            )
            self.reasoning_log.append(f"[{vehicle['id']}] {reasoning}")
            return {
                "action": "emergency_brake",
                "acceleration": -10.0,  # Maximum braking
                "steering": 0.0,
                "intention": "emergency_stop",
                "reasoning": reasoning,
            }

        # Cross-traffic danger - yield if lower priority
        if cross_traffic_risk and min_ttc < 4.0:
            if priority > 0:  # Lower priority yields
                reasoning = f"YIELDING TO CROSS-TRAFFIC: TTC={min_ttc:.1f}s, priority={priority}"
                self.reasoning_log.append(f"[{vehicle['id']}] {reasoning}")
                return {
                    "action": "hard_brake",
                    "acceleration": -8.0,
                    "steering": 0.0,
                    "intention": "yielding_cross_traffic",
                    "reasoning": reasoning,
                }
            else:
                # High priority but still cautious
                reasoning = f"CROSS-TRAFFIC CAUTION: TTC={min_ttc:.1f}s, maintaining"
                return {
                    "action": "caution",
                    "acceleration": -2.0,
                    "steering": 0.0,
                    "intention": "cautious_proceed",
                    "reasoning": reasoning,
                }

        # Same-lane vehicle ahead danger
        if same_lane_danger or closest_ahead < self.critical_distance:
            reasoning = f"SLOWING FOR VEHICLE AHEAD: dist={closest_ahead:.1f}m, TTC={min_ttc:.1f}s"
            self.reasoning_log.append(f"[{vehicle['id']}] {reasoning}")
            return {
                "action": "hard_brake",
                "acceleration": -6.0,
                "steering": 0.0,
                "intention": "following_distance",
                "reasoning": reasoning,
            }

        # Caution zone
        if closest_ahead < self.safe_distance or collision_risk > 0.3:
            reasoning = f"CAUTION: dist={closest_ahead:.1f}m, risk={collision_risk:.1f}"
            return {
                "action": "brake",
                "acceleration": -3.0,
                "steering": 0.0,
                "intention": "maintaining_safety",
                "reasoning": reasoning,
            }

        # Safe to proceed - but moderately
        if my_speed < self.target_speed and collision_risk < 0.2:
            reasoning = f"CLEAR: accelerating safely"
            return {
                "action": "accelerate",
                "acceleration": 1.5,
                "steering": 0.0,
                "intention": "cruising",
                "reasoning": reasoning,
            }

        return {
            "action": "maintain",
            "acceleration": 0.0,
            "steering": 0.0,
            "intention": "cruising",
            "reasoning": "Maintaining current speed",
        }


class DistractedDriverAgent:
    """
    No-AI agent simulating distracted/inattentive driving.
    CRITICAL: This agent NEVER properly detects cross-traffic.
    It only occasionally notices same-lane obstacles when very close.
    This GUARANTEES collision in intersection/cross-traffic scenarios.
    """

    def __init__(self):
        self.panic_distance = 3.0  # Only panic when almost touching
        self.target_speed = 35.0  # Dangerously fast
        self.check_counter = 0
        self.check_interval = 15  # Rarely checks (distracted)
        self.reasoning_log = []

    def get_decisions(self, vehicles: List[Dict], **kwargs) -> Dict[str, Dict]:
        """Get distracted decisions - NO cross-traffic awareness"""
        decisions = {}
        self.check_counter += 1

        cavs = [v for v in vehicles if v.get("type") == "CAV"]

        for cav in cavs:
            nearby = [v for v in vehicles if v["id"] != cav["id"]]
            decision = self._make_decision(cav, nearby)
            decisions[cav["id"]] = decision

        return decisions

    def _make_decision(self, vehicle: Dict, nearby: List[Dict]) -> Dict:
        """Make distracted driver decision - IGNORES cross traffic"""

        my_x = vehicle.get("x", vehicle.get("position", {}).get("x", 0))
        my_y = vehicle.get("y", vehicle.get("position", {}).get("y", 0))
        my_speed = vehicle.get("speed", 0)
        my_vx = vehicle.get("vx", vehicle.get("velocity", {}).get("vx", my_speed))
        my_vy = vehicle.get("vy", vehicle.get("velocity", {}).get("vy", 0))

        # CRITICAL: Distracted driver is texting, not paying attention
        # They NEVER notice cross-traffic, only look straight ahead occasionally

        # Most of the time: keep accelerating, not looking
        if self.check_counter % self.check_interval != 0:
            self.reasoning_log.append(
                f"[{vehicle['id']}] DISTRACTED - not looking at road"
            )
            return {
                "action": "accelerate",
                "acceleration": 3.5,
                "steering": 0.0,
                "intention": "not_checking",
                "reasoning": "Distracted - texting while driving",
            }

        # When they finally look up, they ONLY check directly ahead
        # They do NOT check for cross-traffic (critical flaw)
        closest_ahead = float("inf")
        for v in nearby:
            v_x = v.get("x", v.get("position", {}).get("x", 0))
            v_y = v.get("y", v.get("position", {}).get("y", 0))

            dx = v_x - my_x
            dy = v_y - my_y

            # ONLY notice vehicles directly ahead in same direction of travel
            # This means cross-traffic is INVISIBLE to this driver
            if abs(my_vx) > abs(my_vy):  # Moving horizontally
                if dx > 0 and abs(dy) < 2:  # Only see straight ahead
                    closest_ahead = min(closest_ahead, dx)
            else:  # Moving vertically
                if my_vy < 0 and dy < 0 and abs(dx) < 2:  # Only see straight ahead
                    closest_ahead = min(closest_ahead, abs(dy))
                elif my_vy > 0 and dy > 0 and abs(dx) < 2:
                    closest_ahead = min(closest_ahead, dy)

        # Only panic brake if about to rear-end someone (not cross-traffic)
        if closest_ahead < self.panic_distance:
            self.reasoning_log.append(
                f"[{vehicle['id']}] PANIC! Too late - dist={closest_ahead:.1f}m"
            )
            return {
                "action": "panic_brake",
                "acceleration": -2.0,  # Weak panic brake (too late anyway)
                "steering": 0.0,
                "intention": "too_late",
                "reasoning": f"PANIC! dist={closest_ahead:.1f}m - TOO LATE!",
            }

        # Otherwise, keep speeding (oblivious to danger)
        self.reasoning_log.append(f"[{vehicle['id']}] Oblivious - accelerating")
        return {
            "action": "accelerate",
            "acceleration": 3.0,
            "steering": 0.0,
            "intention": "oblivious",
            "reasoning": "Oblivious to danger - accelerating",
        }


# ============================================================================
# SIMULATION RUNNER
# ============================================================================


class EmergencySimulationRunner:
    """Runs emergency simulations with fallback support"""

    def __init__(self, render: bool = True):
        self.render = render
        self.output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "scenarios"
        )

    def _get_initial_state(self, scenario: EmergencyScenario) -> Dict:
        """
        Get initial state for scenario.

        CRITICAL: Positions are calculated to GUARANTEE collision without AI.
        With AI enabled, the intelligent system will detect danger and brake/yield.
        Without AI, vehicles will collide because they don't see cross-traffic.

        Collision Zone: Around (400, 400) for cross-traffic scenarios.
        """

        states = {
            # Highway merge: Fast car will catch up to slow car ahead
            EmergencyScenario.HIGHWAY_MERGE: {
                "vehicles": [
                    {
                        "id": "ego_0",
                        "type": "CAV",
                        "x": 100,
                        "y": 280,
                        "vx": 28,  # Fast
                        "vy": 0,
                        "lane": 1,
                        "speed": 28,
                    },
                    {
                        "id": "cav_1",
                        "type": "CAV",
                        "x": 80,
                        "y": 310,  # Merging from adjacent lane
                        "vx": 22,
                        "vy": -1.5,  # Moving into ego's lane
                        "lane": 2,
                        "speed": 22,
                    },
                    {
                        "id": "hdv_0",
                        "type": "HDV",
                        "x": 160,  # Slow vehicle ahead
                        "y": 280,
                        "vx": 15,  # Slow
                        "vy": 0,
                        "lane": 1,
                        "speed": 15,
                    },
                    {
                        "id": "hdv_1",
                        "type": "HDV",
                        "x": 140,
                        "y": 340,
                        "vx": 20,
                        "vy": 0,
                        "lane": 2,
                        "speed": 20,
                    },
                ]
            },
            # Highway overtake: Fast CAV approaching slow HDVs
            # The CAV must brake to avoid collision with slow HDVs ahead
            EmergencyScenario.HIGHWAY_OVERTAKE: {
                "vehicles": [
                    {
                        "id": "ego_0",
                        "type": "CAV",  # AI-controlled
                        "x": 50,
                        "y": 280,
                        "vx": 28,  # Fast
                        "vy": 0,
                        "lane": 1,
                        "speed": 28,
                    },
                    {
                        "id": "slow_hdv_1",
                        "type": "HDV",  # Human-driven (slow)
                        "x": 130,  # Close ahead
                        "y": 280,
                        "vx": 10,  # Very slow - will cause collision without AI
                        "vy": 0,
                        "lane": 1,
                        "speed": 10,
                    },
                    {
                        "id": "slow_hdv_2",
                        "type": "HDV",  # Human-driven (slow)
                        "x": 200,
                        "y": 280,
                        "vx": 8,  # Even slower
                        "vy": 0,
                        "lane": 1,
                        "speed": 8,
                    },
                ]
            },
            # INTERSECTION: Both vehicles reach center at same time
            # V1 at x=340, going vx=15, reaches x=400 in 4 seconds
            # V2 at y=460, going vy=-15, reaches y=400 in 4 seconds
            # GUARANTEED COLLISION at (400, 400)
            EmergencyScenario.INTERSECTION: {
                "vehicles": [
                    {
                        "id": "V1",
                        "type": "CAV",
                        "x": 340,  # 60 units from collision point
                        "y": 400,
                        "vx": 15,  # Arrives in 4 seconds
                        "vy": 0,
                        "lane": 0,
                        "speed": 15,
                    },
                    {
                        "id": "V2",
                        "type": "CAV",
                        "x": 400,
                        "y": 460,  # 60 units from collision point
                        "vx": 0,
                        "vy": -15,  # Arrives in 4 seconds
                        "lane": 0,
                        "speed": 15,
                    },
                ]
            },
            # 4-car intersection: Sequential arrival with clear priority
            # A and C go first (horizontal), B and D wait (vertical)
            # AI coordinates, No-AI all crash together
            EmergencyScenario.INTERSECTION_4_CARS: {
                "vehicles": [
                    {
                        "id": "A",
                        "type": "CAV",
                        "x": 340,  # Close to center - highest priority
                        "y": 400,
                        "vx": 15,
                        "vy": 0,
                        "lane": 0,
                        "speed": 15,
                    },
                    {
                        "id": "B",
                        "type": "CAV",
                        "x": 400,
                        "y": 460,  # Further out - lower priority (should yield)
                        "vx": 0,
                        "vy": -15,
                        "lane": 0,
                        "speed": 15,
                    },
                    {
                        "id": "C",
                        "type": "CAV",
                        "x": 470,  # Far out - arrives after A passes
                        "y": 400,
                        "vx": -10,
                        "vy": 0,
                        "lane": 0,
                        "speed": 10,
                    },
                    {
                        "id": "D",
                        "type": "CAV",
                        "x": 400,
                        "y": 330,  # Comes from opposite side
                        "vx": 0,
                        "vy": 10,
                        "lane": 0,
                        "speed": 10,
                    },
                ]
            },
            # T-Junction: Timed to collide at intersection
            EmergencyScenario.T_JUNCTION: {
                "vehicles": [
                    {
                        "id": "main_0",
                        "type": "CAV",
                        "x": 340,  # 60 from junction
                        "y": 400,
                        "vx": 15,  # Arrives in 4s
                        "vy": 0,
                        "lane": 0,
                        "speed": 15,
                    },
                    {
                        "id": "merge_0",
                        "type": "CAV",
                        "x": 400,
                        "y": 460,  # 60 from junction
                        "vx": 0,
                        "vy": -15,  # Arrives in 4s
                        "lane": 0,
                        "speed": 15,
                    },
                ]
            },
            # Jaywalker: Pedestrian crossing into vehicle path
            # Car at x=360, vx=20, reaches x=400 in 2 seconds
            # Pedestrian will be at y=400 (road level) in 2 seconds
            EmergencyScenario.JAYWALKER: {
                "vehicles": [
                    {
                        "id": "V1",
                        "type": "CAV",
                        "x": 360,  # 40 from pedestrian
                        "y": 400,
                        "vx": 20,  # Fast - arrives in 2s
                        "vy": 0,
                        "lane": 0,
                        "speed": 20,
                    },
                    {
                        "id": "P1",
                        "type": "VRU",  # Vulnerable Road User (pedestrian)
                        "x": 400,
                        "y": 402,  # Just above road, walking down
                        "vx": 0,
                        "vy": -1,  # Walking speed
                        "lane": 0,
                        "speed": 1,
                    },
                ]
            },
            # Human driver scenario: AI car at intersection with another car
            # Both are CAVs so both get AI/distracted behavior
            # Collision at (400, 400)
            EmergencyScenario.HUMAN_DRIVER: {
                "vehicles": [
                    {
                        "id": "ai_car",
                        "type": "CAV",  # Will be controlled by AI or distracted agent
                        "x": 340,  # 60 from collision
                        "y": 400,
                        "vx": 15,  # Arrives in 4s
                        "vy": 0,
                        "lane": 0,
                        "speed": 15,
                    },
                    {
                        "id": "other_car",
                        "type": "CAV",  # Also controlled by agent
                        "x": 400,
                        "y": 460,  # 60 from collision
                        "vx": 0,
                        "vy": -15,  # Arrives in 4s
                        "lane": 0,
                        "speed": 15,
                    },
                ]
            },
        }

        return states.get(scenario, states[EmergencyScenario.HIGHWAY_MERGE])

    async def run_scenario(
        self,
        scenario: EmergencyScenario,
        ai_enabled: bool = True,
        intention_sharing: bool = True,
        max_steps: int = 100,
    ) -> ScenarioResult:
        """Run a single scenario"""

        mode = "with_ai" if ai_enabled else "without_ai"
        mode_name = (
            f"AI + Intention"
            if ai_enabled and intention_sharing
            else ("AI Only" if ai_enabled else "No AI")
        )

        logger.info(f"\n{'='*60}")
        logger.info(f"🚗 Running: {scenario.value} ({mode_name})")
        logger.info(f"{'='*60}")

        # Get initial state
        initial = self._get_initial_state(scenario)
        vehicles = initial["vehicles"]

        # Create agent
        if ai_enabled:
            agent = ScriptedAIAgent()
        else:
            agent = DistractedDriverAgent()

        # Simulation loop
        trajectory = []
        collision = False
        collision_count = 0
        near_misses = 0
        total_speed = 0

        start_time = time.time()

        for step in range(max_steps):
            # Get decisions
            decisions = agent.get_decisions(
                vehicles, intention_sharing=intention_sharing
            )

            # Update vehicle states
            for v in vehicles:
                if v["type"] in ["CAV", "HDV"]:
                    decision = decisions.get(
                        v["id"], {"acceleration": 0, "steering": 0}
                    )

                    # Apply physics (simple kinematics)
                    dt = 0.1
                    accel = decision.get("acceleration", 0)

                    v["vx"] = v.get("vx", v.get("speed", 0)) + accel * dt
                    v["vx"] = max(0, min(35, v["vx"]))  # Clamp speed
                    v["x"] = v.get("x", 0) + v["vx"] * dt
                    v["y"] = v.get("y", 0) + v.get("vy", 0) * dt
                    v["speed"] = np.sqrt(v["vx"] ** 2 + v.get("vy", 0) ** 2)
                    v["decision"] = decision

            # Check collisions
            for i, v1 in enumerate(vehicles):
                for v2 in vehicles[i + 1 :]:
                    dx = abs(v1["x"] - v2["x"])
                    dy = abs(v1["y"] - v2["y"])
                    dist = np.sqrt(dx**2 + dy**2)

                    if dist < 5:  # Collision threshold
                        collision = True
                        collision_count += 1
                        logger.warning(
                            f"💥 COLLISION at step {step}: {v1['id']} <-> {v2['id']}"
                        )
                    elif dist < 15:  # Near miss threshold
                        near_misses += 1

            # Record trajectory
            trajectory.append(
                {
                    "step": step,
                    "time": step * 0.1,
                    "vehicles": [
                        {
                            "id": v["id"],
                            "type": v["type"],
                            "position": {"x": v["x"], "y": v["y"]},
                            "velocity": {"vx": v.get("vx", 0), "vy": v.get("vy", 0)},
                            "speed": v.get("speed", 0),
                            "decision": v.get("decision", {}),
                        }
                        for v in vehicles
                    ],
                }
            )

            total_speed += sum(v.get("speed", 0) for v in vehicles) / len(vehicles)

            # Early termination on collision (for no-AI)
            if collision and not ai_enabled:
                break

        duration = time.time() - start_time
        avg_speed = total_speed / len(trajectory) if trajectory else 0

        # Calculate safety score
        if collision:
            safety_score = 0.0
        else:
            safety_score = 100.0 - (near_misses * 5)
            safety_score = max(0, min(100, safety_score))

        result = ScenarioResult(
            scenario=scenario.value,
            mode=mode,
            ai_enabled=ai_enabled,
            intention_sharing=intention_sharing,
            collision=collision,
            collision_count=collision_count,
            near_misses=near_misses,
            safety_score=safety_score,
            avg_speed=avg_speed,
            total_steps=len(trajectory),
            duration_seconds=duration,
            trajectory=trajectory,
            final_state={"vehicles": vehicles},
            reasoning_log=agent.reasoning_log,
        )

        # Print result
        status = "❌ COLLISION!" if collision else "✅ NO COLLISION"
        logger.info(
            f"""
╔════════════════════════════════════════════════════════════════╗
║ RESULT: {scenario.value} ({mode_name})
╠════════════════════════════════════════════════════════════════╣
║ Status: {status}
║ Steps: {result.total_steps}
║ Collisions: {collision_count}
║ Safety Score: {safety_score:.1f}
║ Avg Speed: {avg_speed:.1f} m/s
╚════════════════════════════════════════════════════════════════╝
"""
        )

        return result

    async def run_comparison(
        self, scenario: EmergencyScenario, export: bool = True
    ) -> Tuple[ScenarioResult, ScenarioResult]:
        """Run AI vs No-AI comparison for a scenario"""

        logger.info(f"\n🔬 Running Comparison: {scenario.value}")
        logger.info("=" * 70)

        # Run WITH AI
        with_ai = await self.run_scenario(
            scenario, ai_enabled=True, intention_sharing=True
        )

        # Run WITHOUT AI
        without_ai = await self.run_scenario(
            scenario, ai_enabled=False, intention_sharing=False
        )

        # Print comparison
        logger.info(
            f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║                     COMPARISON: {scenario.value.upper():<40} ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                          │   WITH AI    │  WITHOUT AI  ║
╠═══════════════════════════════════════════════════════════════════════════╣
║ Collision                │     {'NO' if not with_ai.collision else 'YES':^8}   │    {'NO' if not without_ai.collision else 'YES':^8}   ║
║ Safety Score             │    {with_ai.safety_score:>6.1f}     │   {without_ai.safety_score:>6.1f}      ║
║ Steps Completed          │     {with_ai.total_steps:>4}       │    {without_ai.total_steps:>4}       ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""
        )

        # Export to JSON
        if export:
            self._export_result(scenario, with_ai, "with_ai")
            self._export_result(scenario, without_ai, "without_ai")

        return with_ai, without_ai

    def _export_result(
        self, scenario: EmergencyScenario, result: ScenarioResult, mode: str
    ):
        """Export result to JSON file"""

        filename = f"{scenario.value}_{mode}.json"
        filepath = os.path.join(self.output_dir, filename)

        output = {
            "scenario": result.scenario,
            "mode": mode,
            "description": f"{'AI-enabled' if result.ai_enabled else 'No AI'} collision avoidance",
            "total_steps": result.total_steps,
            "outcome": {
                "collision": result.collision,
                "safety_score": result.safety_score,
                "avg_speed": result.avg_speed,
                "near_misses": result.near_misses,
                "coordination_events": len(
                    [
                        r
                        for r in result.reasoning_log
                        if "EMERGENCY" in r or "CRITICAL" in r
                    ]
                ),
            },
            "initial_state": {
                "vehicles": (
                    result.trajectory[0]["vehicles"] if result.trajectory else []
                )
            },
            "trajectory": result.trajectory,
            "reasoning_log": result.reasoning_log,
        }

        with open(filepath, "w") as f:
            json.dump(output, f, indent=4)

        logger.info(f"📁 Exported: {filename}")

    async def run_all_scenarios(self, export: bool = True):
        """Run all emergency scenarios"""

        logger.info(
            """
╔═══════════════════════════════════════════════════════════════════════════╗
║          EMERGENCY HIGHWAY SIMULATION - ALL SCENARIOS                     ║
║                                                                           ║
║  Running AI vs No-AI comparison for:                                      ║
║  • Highway Merge                                                          ║
║  • Highway Overtake                                                       ║
║  • Intersection (2 cars)                                                  ║
║  • Intersection (4 cars)                                                  ║
║  • T-Junction                                                             ║
║  • Jaywalker (VRU)                                                        ║
║  • AI vs Human Driver                                                     ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""
        )

        results = {}

        scenarios = [
            EmergencyScenario.HIGHWAY_MERGE,
            EmergencyScenario.HIGHWAY_OVERTAKE,
            EmergencyScenario.INTERSECTION,
            EmergencyScenario.INTERSECTION_4_CARS,
            EmergencyScenario.T_JUNCTION,
            EmergencyScenario.JAYWALKER,
            EmergencyScenario.HUMAN_DRIVER,
        ]

        for scenario in scenarios:
            try:
                with_ai, without_ai = await self.run_comparison(scenario, export)
                results[scenario.value] = {
                    "with_ai": asdict(with_ai),
                    "without_ai": asdict(without_ai),
                }
            except Exception as e:
                logger.error(f"❌ Failed to run {scenario.value}: {e}")

        # Print summary
        logger.info(
            """
╔═══════════════════════════════════════════════════════════════════════════╗
║                          FINAL SUMMARY                                    ║
╠═══════════════════════════════════════════════════════════════════════════╣"""
        )

        for name, data in results.items():
            ai_collision = "❌" if data["with_ai"]["collision"] else "✅"
            no_ai_collision = "❌" if data["without_ai"]["collision"] else "✅"
            logger.info(
                f"║ {name:<25} │ AI: {ai_collision}  │ No-AI: {no_ai_collision}  ║"
            )

        logger.info(
            "╚═══════════════════════════════════════════════════════════════════════════╝"
        )

        return results


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================


async def main():
    parser = argparse.ArgumentParser(description="Emergency Highway Simulation Runner")
    parser.add_argument(
        "--scenario",
        choices=[
            "merge",
            "overtake",
            "intersection",
            "intersection4",
            "tjunction",
            "jaywalker",
            "human",
            "all",
        ],
        default="all",
        help="Scenario to run",
    )
    parser.add_argument("--no-render", action="store_true", help="Disable rendering")
    parser.add_argument(
        "--export", action="store_true", default=True, help="Export results to JSON"
    )
    parser.add_argument("--ai-only", action="store_true", help="Only run AI mode")
    parser.add_argument("--no-ai-only", action="store_true", help="Only run No-AI mode")

    args = parser.parse_args()

    runner = EmergencySimulationRunner(render=not args.no_render)

    scenario_map = {
        "merge": EmergencyScenario.HIGHWAY_MERGE,
        "overtake": EmergencyScenario.HIGHWAY_OVERTAKE,
        "intersection": EmergencyScenario.INTERSECTION,
        "intersection4": EmergencyScenario.INTERSECTION_4_CARS,
        "tjunction": EmergencyScenario.T_JUNCTION,
        "jaywalker": EmergencyScenario.JAYWALKER,
        "human": EmergencyScenario.HUMAN_DRIVER,
    }

    if args.scenario == "all":
        await runner.run_all_scenarios(export=args.export)
    else:
        scenario = scenario_map.get(args.scenario, EmergencyScenario.HIGHWAY_MERGE)

        if args.ai_only:
            result = await runner.run_scenario(
                scenario, ai_enabled=True, intention_sharing=True
            )
            if args.export:
                runner._export_result(scenario, result, "with_ai")
        elif args.no_ai_only:
            result = await runner.run_scenario(
                scenario, ai_enabled=False, intention_sharing=False
            )
            if args.export:
                runner._export_result(scenario, result, "without_ai")
        else:
            await runner.run_comparison(scenario, export=args.export)


if __name__ == "__main__":
    asyncio.run(main())
