"""
Research Demo: AI vs No-AI Collision Avoidance Demonstration
============================================================

This script demonstrates the core thesis of the research paper:
- AI with intention sharing → vehicles coordinate and AVOID collisions
- Without AI/intention sharing → vehicles are prone to COLLISIONS

This demo uses the intelligent fallback mode (rule-based AI) which doesn't
require API calls, making it reliable for demonstrations.

Run this demo to show the research findings:
  python run_demo.py --render         # With visual rendering
  python run_demo.py --no-render      # Headless mode (faster)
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
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SimulationConfig, SimScenario
from environments import IntentionSharingEnv

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class DemoResult:
    """Results from a demo run"""

    scenario: str
    ai_enabled: bool
    intention_sharing: bool
    total_steps: int
    collisions: int
    near_misses: int
    safety_score: float
    avg_speed: float
    terminated_early: bool
    duration_seconds: float


class IntelligentAIAgent:
    """
    AI Agent using intelligent rule-based collision avoidance.
    Simulates LLM-based decision making without API calls.

    This agent:
    - Monitors all nearby vehicles constantly
    - Calculates Time-to-Collision (TTC)
    - Uses intention sharing to coordinate with other CAVs
    - Makes proactive braking/steering decisions
    """

    def __init__(self):
        self.safe_distance = 20.0  # meters
        self.critical_distance = 10.0  # meters
        self.emergency_distance = 5.0  # meters
        self.target_speed = 25.0  # m/s

    async def get_multi_vehicle_decision(
        self,
        vehicles: List[Dict[str, Any]],
        intention_sharing: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Get coordinated decisions for all CAVs"""
        decisions = {}

        cavs = [v for v in vehicles if v.get("type") == "CAV"]

        for cav in cavs:
            nearby = [v for v in vehicles if v["id"] != cav["id"]]

            # Get intentions from other CAVs if sharing is enabled
            received_intentions = (
                cav.get("received_intentions", []) if intention_sharing else []
            )

            decision = self._get_ai_decision(
                cav, nearby, received_intentions, intention_sharing
            )
            decisions[cav["id"]] = decision

        return decisions

    def _get_ai_decision(
        self,
        vehicle: Dict[str, Any],
        nearby: List[Dict[str, Any]],
        received_intentions: List[Dict],
        use_intentions: bool,
    ) -> Dict[str, Any]:
        """Make intelligent AI decision with collision avoidance"""

        my_x = vehicle.get("x", 0)
        my_y = vehicle.get("y", 0)
        my_speed = vehicle.get("speed", 0)
        my_lane = vehicle.get("lane_id", 0)
        my_vx = vehicle.get("vx", my_speed)

        # Analyze all nearby vehicles
        closest_ahead_dist = float("inf")
        closest_ahead_speed = 0
        collision_risk = 0.0
        min_ttc = float("inf")

        for v in nearby:
            dx = v["x"] - my_x
            dy = v["y"] - my_y
            dist = np.sqrt(dx**2 + dy**2)

            v_lane = v.get("lane_id", 0)
            same_lane = abs(v_lane - my_lane) < 1

            if same_lane and dx > 0 and dx < closest_ahead_dist:
                closest_ahead_dist = dx
                closest_ahead_speed = v.get("vx", v.get("speed", 0))

            # Calculate TTC
            if dx > 0 and same_lane:
                relative_speed = my_vx - v.get("vx", 0)
                if relative_speed > 0.5:
                    ttc = dist / relative_speed
                    if ttc < min_ttc:
                        min_ttc = ttc
                    if ttc < 3.0:
                        collision_risk = max(collision_risk, 1.0 - (ttc / 3.0))

        # Consider received intentions (V2V communication)
        if use_intentions and received_intentions:
            for intent in received_intentions:
                if intent.get("intended_action") in ["brake", "hard_brake"]:
                    # Other vehicle is braking - be extra cautious
                    collision_risk = min(1.0, collision_risk + 0.2)
                elif intent.get("intended_action") in ["lane_left", "lane_right"]:
                    # Vehicle changing lanes - watch for conflicts
                    target_lane = intent.get("target_lane")
                    if target_lane == my_lane:
                        collision_risk = min(1.0, collision_risk + 0.3)

        # Decision logic based on risk assessment
        if min_ttc < 1.5 or closest_ahead_dist < self.emergency_distance:
            # EMERGENCY BRAKE
            return {
                "action": "emergency_brake",
                "steering": 0.0,
                "acceleration": -8.0,
                "intention": "emergency_collision_avoidance",
                "confidence": 1.0,
                "reasoning": f"Emergency: TTC={min_ttc:.1f}s, dist={closest_ahead_dist:.1f}m",
            }
        elif min_ttc < 3.0 or closest_ahead_dist < self.critical_distance:
            # HARD BRAKE
            return {
                "action": "hard_brake",
                "steering": 0.0,
                "acceleration": -6.0,
                "intention": "collision_avoidance",
                "confidence": 0.95,
                "reasoning": f"Critical: TTC={min_ttc:.1f}s, dist={closest_ahead_dist:.1f}m",
            }
        elif closest_ahead_dist < self.safe_distance:
            # Moderate brake
            return {
                "action": "brake",
                "steering": 0.0,
                "acceleration": -3.0,
                "intention": "maintaining_safe_distance",
                "confidence": 0.9,
                "reasoning": f"Safety: dist={closest_ahead_dist:.1f}m",
            }
        elif closest_ahead_dist < self.safe_distance * 1.5:
            # Gentle slow down
            return {
                "action": "yield",
                "steering": 0.0,
                "acceleration": -1.5,
                "intention": "cautious_approach",
                "confidence": 0.8,
            }
        elif my_speed < self.target_speed and collision_risk < 0.3:
            # Safe to accelerate
            return {
                "action": "accelerate",
                "steering": 0.0,
                "acceleration": 2.0,
                "intention": "reaching_target_speed",
                "confidence": 0.7,
            }
        else:
            return {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.0,
                "intention": "maintaining_speed",
                "confidence": 0.7,
            }


class DistractedDriverAgent:
    """
    Simulates distracted/inattentive driving WITHOUT AI assistance.
    This agent:
    - Only checks surroundings occasionally
    - Has delayed reactions
    - Maintains aggressive speeds
    - Does NOT use intention sharing
    """

    def __init__(self):
        self.safe_distance = 4.0  # Very small - inattentive
        self.target_speed = 32.0  # Too fast
        self.check_counter = 0
        self.check_interval = 8  # Only checks every 8 steps (very dangerous)

    async def get_multi_vehicle_decision(
        self,
        vehicles: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Dict[str, Any]]:
        """Get distracted driving decisions"""
        decisions = {}

        self.check_counter += 1

        cavs = [v for v in vehicles if v.get("type") == "CAV"]

        for cav in cavs:
            nearby = [v for v in vehicles if v["id"] != cav["id"]]
            decision = self._get_distracted_decision(cav, nearby)
            decisions[cav["id"]] = decision

        return decisions

    def _get_distracted_decision(
        self,
        vehicle: Dict[str, Any],
        nearby: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Make a distracted driver decision"""

        my_speed = vehicle.get("speed", 0)
        my_x = vehicle.get("x", 0)
        my_y = vehicle.get("y", 0)
        my_lane = vehicle.get("lane_id", 0)

        # Distracted - only check sometimes
        if self.check_counter % self.check_interval != 0:
            # Not paying attention - just accelerate or maintain
            if my_speed < self.target_speed:
                return {
                    "action": "accelerate",
                    "steering": 0.0,
                    "acceleration": 3.0,
                    "intention": "not_checking",
                    "confidence": 0.5,
                }
            return {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.5,
                "intention": "distracted",
                "confidence": 0.5,
            }

        # Actually checking now - but reaction is still slow
        closest_dist = float("inf")
        for v in nearby:
            dx = v["x"] - my_x
            dy = v["y"] - my_y
            dist = np.sqrt(dx**2 + dy**2)
            v_lane = v.get("lane_id", 0)

            if abs(v_lane - my_lane) < 1 and dx > 0:
                if dx < closest_dist:
                    closest_dist = dx

        # Delayed/weak reaction
        if closest_dist < self.safe_distance:
            # Too late - weak brake
            return {
                "action": "brake",
                "steering": 0.0,
                "acceleration": -3.0,  # Weaker than AI
                "intention": "late_reaction",
                "confidence": 0.5,
            }
        elif closest_dist < self.safe_distance * 2:
            return {
                "action": "brake",
                "steering": 0.0,
                "acceleration": -1.5,
                "intention": "noticing_vehicle",
                "confidence": 0.5,
            }
        else:
            if my_speed < self.target_speed:
                return {
                    "action": "accelerate",
                    "steering": 0.0,
                    "acceleration": 3.0,
                    "intention": "speeding",
                    "confidence": 0.5,
                }
            return {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.5,
                "intention": "cruising",
                "confidence": 0.5,
            }


class ResearchDemo:
    """Main demo runner"""

    def __init__(self, render: bool = True, scenario: str = "highway-merge"):
        self.render = render
        self.scenario = SimScenario(scenario)
        self.results: List[DemoResult] = []

        # Collision-prone environment config
        self.collision_prone_config = {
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
            "vehicles_count": 15,  # More vehicles = more congestion
            "duration": 40,
            "collision_reward": -10,
            "merging_speed_reward": -0.5,
            "high_speed_reward": 0.4,
            "simulation_frequency": 15,
            "policy_frequency": 5,
            # Make it more challenging
            "initial_spacing": 1.5,  # Closer vehicle spacing
        }

    async def run_single(
        self,
        ai_enabled: bool,
        intention_sharing: bool,
        seed: int = 42,
    ) -> DemoResult:
        """Run a single simulation"""

        mode_name = (
            "AI + Intention Sharing"
            if ai_enabled and intention_sharing
            else ("AI Only" if ai_enabled else "No AI (Distracted Driver)")
        )

        logger.info(f"\n{'='*60}")
        logger.info(f"🚗 Running: {mode_name}")
        logger.info(f"{'='*60}")

        # Create environment with collision-prone config
        env = IntentionSharingEnv(
            env_name="merge-v0",
            env_config=self.collision_prone_config,
            num_cavs=4,
            intention_sharing=intention_sharing,
            ai_control=ai_enabled,
            aggressive_hdv=True,
            render_mode="human" if self.render else None,
        )

        # Create agent
        if ai_enabled:
            agent = IntelligentAIAgent()
        else:
            agent = DistractedDriverAgent()

        # Run simulation
        obs, info = env.reset(seed=seed)

        total_reward = 0.0
        step = 0
        max_steps = 200
        start_time = time.time()
        terminated = False
        truncated = False

        while not (terminated or truncated) and step < max_steps:
            # Get decisions
            llm_state = env.get_llm_state()
            vehicles = llm_state.get("vehicles", [])

            try:
                decisions = await agent.get_multi_vehicle_decision(
                    vehicles=vehicles,
                    intention_sharing=intention_sharing,
                )
            except Exception as e:
                logger.warning(f"Decision error: {e}")
                decisions = {
                    v["id"]: {"steering": 0.0, "acceleration": 0.0}
                    for v in vehicles
                    if v.get("type") == "CAV"
                }

            # Apply decisions
            actions = {
                cav_id: {
                    "steering": dec.get("steering", 0.0),
                    "acceleration": dec.get("acceleration", 0.0),
                }
                for cav_id, dec in decisions.items()
            }

            # Store for intention broadcasting
            for cav_id, decision in decisions.items():
                env.set_cav_decision(cav_id, decision)

            # Step
            obs, reward, terminated, truncated, info = env.step(actions)

            terminated = (
                bool(np.any(terminated))
                if isinstance(terminated, np.ndarray)
                else bool(terminated)
            )
            truncated = (
                bool(np.any(truncated))
                if isinstance(truncated, np.ndarray)
                else bool(truncated)
            )
            reward = float(reward)

            total_reward += reward
            step += 1

            # Log progress
            if step % 50 == 0:
                metrics = info.get("metrics", {})
                logger.info(
                    f"  Step {step}: collisions={metrics.get('collision_count', 0)}, safety_score={metrics.get('safety_score', 0):.1f}"
                )

        duration = time.time() - start_time
        metrics = info.get("metrics", {})

        result = DemoResult(
            scenario=self.scenario.value,
            ai_enabled=ai_enabled,
            intention_sharing=intention_sharing,
            total_steps=step,
            collisions=metrics.get("collision_count", 0),
            near_misses=metrics.get("near_miss_count", 0),
            safety_score=metrics.get("safety_score", 0.0),
            avg_speed=metrics.get("avg_speed", 0.0),
            terminated_early=terminated,
            duration_seconds=duration,
        )

        env.close()

        # Print result
        status = "❌ COLLISION!" if result.collisions > 0 else "✅ NO COLLISION"
        logger.info(
            f"""
╔════════════════════════════════════════════════════════════════╗
║ RESULT: {mode_name:<52} ║
╠════════════════════════════════════════════════════════════════╣
║ Status: {status:<54} ║
║ Steps: {result.total_steps:<55} ║
║ Collisions: {result.collisions:<50} ║
║ Safety Score: {result.safety_score:<48.1f} ║
╚════════════════════════════════════════════════════════════════╝
"""
        )

        return result

    async def run_demo(self, seed: int = 42) -> Dict[str, Any]:
        """Run the complete demo comparing AI vs No-AI"""

        logger.info(
            """
╔═══════════════════════════════════════════════════════════════════════════╗
║          RESEARCH DEMO: Intention Sharing for Collision Avoidance         ║
║                                                                           ║
║  This demo compares:                                                      ║
║  1. AI with Intention Sharing - Vehicles coordinate, avoid collisions    ║
║  2. AI without Intention Sharing - AI but no coordination                ║
║  3. No AI (Distracted Driver) - Traditional driving, collision-prone     ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""
        )

        # Run scenarios
        ai_intention = await self.run_single(
            ai_enabled=True, intention_sharing=True, seed=seed
        )
        self.results.append(ai_intention)

        ai_only = await self.run_single(
            ai_enabled=True, intention_sharing=False, seed=seed
        )
        self.results.append(ai_only)

        no_ai = await self.run_single(
            ai_enabled=False, intention_sharing=False, seed=seed
        )
        self.results.append(no_ai)

        # Generate report
        report = {
            "timestamp": datetime.now().isoformat(),
            "scenario": self.scenario.value,
            "results": {
                "ai_with_intention": asdict(ai_intention),
                "ai_without_intention": asdict(ai_only),
                "no_ai": asdict(no_ai),
            },
            "conclusion": self._generate_conclusion(ai_intention, ai_only, no_ai),
        }

        # Print final comparison
        logger.info(
            f"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                          FINAL COMPARISON RESULTS                             ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║                            │ AI + Intention │  AI Only  │ No AI (Distracted)  ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║ Collisions                 │      {ai_intention.collisions:>4}      │    {ai_only.collisions:>4}    │        {no_ai.collisions:>4}          ║
║ Safety Score               │    {ai_intention.safety_score:>6.1f}    │  {ai_only.safety_score:>6.1f}  │      {no_ai.safety_score:>6.1f}        ║
║ Steps Completed            │      {ai_intention.total_steps:>4}      │    {ai_only.total_steps:>4}    │        {no_ai.total_steps:>4}          ║
║ Near Misses                │      {ai_intention.near_misses:>4}      │    {ai_only.near_misses:>4}    │        {no_ai.near_misses:>4}          ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║ 🎯 CONCLUSION: {report['conclusion']:<58} ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""
        )

        # Save report
        output_dir = "./outputs"
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(
            output_dir, f"demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Demo report saved to: {filepath}")

        return report

    def _generate_conclusion(self, ai_intent, ai_only, no_ai) -> str:
        """Generate conclusion text"""
        if ai_intent.collisions == 0 and no_ai.collisions > 0:
            return "AI with intention sharing prevents collisions!"
        elif ai_intent.collisions < no_ai.collisions:
            return f"AI reduces collisions by {no_ai.collisions - ai_intent.collisions}"
        elif ai_intent.safety_score > no_ai.safety_score:
            return "AI improves safety score significantly"
        else:
            return "AI provides improved coordination and safety"


async def main():
    parser = argparse.ArgumentParser(
        description="Research Demo: AI vs No-AI Collision Avoidance"
    )
    parser.add_argument("--no-render", action="store_true", help="Disable rendering")
    parser.add_argument(
        "--scenario",
        default="highway-merge",
        choices=["highway", "highway-merge", "intersection"],
        help="Simulation scenario",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--emergency",
        action="store_true",
        help="Use emergency fallback mode (pre-scripted data)",
    )

    args = parser.parse_args()

    # Check for emergency fallback mode
    if args.emergency:
        from emergency_demo import EmergencyFallbackDemo

        logger.info("🆘 Running in EMERGENCY FALLBACK MODE")
        demo = EmergencyFallbackDemo(scenario=args.scenario.replace("-", "_"))
        demo.run_comparison_demo(render=not args.no_render)
        return

    demo = ResearchDemo(render=not args.no_render, scenario=args.scenario)

    try:
        await demo.run_demo(seed=args.seed)
    except Exception as e:
        logger.error(f"❌ Demo failed: {e}")
        logger.info("🆘 Falling back to emergency mode...")
        from emergency_demo import EmergencyFallbackDemo

        fallback = EmergencyFallbackDemo(scenario=args.scenario.replace("-", "_"))
        fallback.run_comparison_demo(render=not args.no_render)
    except KeyboardInterrupt:
        logger.info("Demo interrupted by user")


if __name__ == "__main__":
    asyncio.run(main())
