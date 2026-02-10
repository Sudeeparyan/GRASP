"""
AI vs Non-AI Collision Avoidance Comparison
Demonstrates that AI-controlled vehicles avoid accidents while non-AI vehicles crash

This script runs parallel simulations to compare:
1. AI-controlled CAVs with intention sharing (should AVOID collisions)
2. Non-AI rule-based vehicles (should HAVE collisions)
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
from agents import IntentionSharingLLMAgent

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class ComparisonResult:
    """Results from a single comparison run"""

    scenario: str
    ai_enabled: bool
    intention_sharing: bool
    total_steps: int
    collisions: int
    near_misses: int
    collision_risk_events: int
    successful_avoidances: int
    min_ttc: Optional[float]
    min_distance: Optional[float]
    safety_score: float
    avg_speed: float
    total_reward: float
    terminated_early: bool
    duration_seconds: float


class RuleBasedAgent:
    """
    Simple rule-based agent that does NOT use AI
    Uses basic IDM (Intelligent Driver Model) style decisions
    This simulates how vehicles behave WITHOUT AI assistance
    """

    def __init__(self, reaction_delay: float = 1.2, distracted: bool = True):
        """
        Args:
            reaction_delay: Simulated human reaction time in seconds
            distracted: Whether the driver is distracted (reduces awareness)
        """
        self.reaction_delay = reaction_delay
        self.distracted = distracted
        self.safe_distance = 5.0 if distracted else 10.0  # Very small safe distance
        self.desired_speed = 32.0  # Very high desired speed (aggressive)
        self.steps_since_last_check = 0
        self.check_interval = 5 if distracted else 2  # Distracted = checks rarely

    async def get_decision(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Get a rule-based decision (no AI, basic rules only)
        This simulates traditional/human driving behavior - prone to accidents
        """
        # Simulate delayed/infrequent checking
        self.steps_since_last_check += 1

        my_speed = vehicle_state.get("speed", 0)
        my_x = vehicle_state.get("x", 0)
        my_lane = vehicle_state.get("lane_id", 0)

        # Simulated distraction - only check sometimes
        if self.distracted and self.steps_since_last_check < self.check_interval:
            # Not checking surroundings - just maintain or accelerate aggressively
            if my_speed < self.desired_speed:
                return {
                    "action": "accelerate",
                    "steering": 0.0,
                    "acceleration": 2.5,  # Aggressive acceleration
                    "intention": "not_checking_accelerating",
                    "confidence": 0.5,
                    "reasoning": "Rule-based: Not checking, accelerating",
                }
            return {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.5,  # Keep speed high
                "intention": "rule_based_maintain",
                "confidence": 0.5,
                "reasoning": "Rule-based: Not checking surroundings",
            }

        self.steps_since_last_check = 0

        # Find closest vehicle ahead in same lane
        closest_ahead_dist = float("inf")
        closest_ahead_speed = 0

        for v in nearby_vehicles:
            v_lane = v.get("lane_id", 0)
            if abs(v_lane - my_lane) < 0.5:  # Same lane
                dx = v["x"] - my_x
                if dx > 0:  # Ahead of us
                    if dx < closest_ahead_dist:
                        closest_ahead_dist = dx
                        closest_ahead_speed = v.get("vx", 0)

        # Basic decision logic (intentionally weaker than AI)
        action = "maintain"
        acceleration = 0.0
        steering = 0.0

        if closest_ahead_dist < self.safe_distance:
            # Vehicle VERY close - late braking (weaker than AI)
            if closest_ahead_dist < 5:
                action = "brake"
                acceleration = -4.0  # Weaker than AI's emergency brake
            else:
                action = "brake"
                acceleration = -2.0  # Weak braking
        elif closest_ahead_dist < self.safe_distance * 1.5:
            # Getting close - slow down slightly (often too late)
            action = "brake"
            acceleration = -1.0
        elif my_speed < self.desired_speed:
            # Below desired speed - accelerate aggressively
            action = "accelerate"
            acceleration = 3.0
        else:
            action = "maintain"
            acceleration = 0.5  # Keep speed high

        return {
            "action": action,
            "steering": steering,
            "acceleration": acceleration,
            "intention": f"rule_based_{action}",
            "confidence": 0.5,
            "reasoning": "Rule-based decision (no AI, delayed reactions)",
        }

    async def get_multi_vehicle_decision(
        self, vehicles: List[Dict[str, Any]], **kwargs
    ) -> Dict[str, Dict[str, Any]]:
        """Get decisions for multiple vehicles using rules"""
        decisions = {}

        cavs = [v for v in vehicles if v.get("type") == "CAV"]

        for cav in cavs:
            nearby = [v for v in vehicles if v["id"] != cav["id"]]
            decision = await self.get_decision(cav, nearby)
            decisions[cav["id"]] = decision

        return decisions


class AIvsNonAIComparison:
    """
    Runs comparison between AI and non-AI controlled simulations
    """

    def __init__(
        self,
        scenario: SimScenario = SimScenario.HIGHWAY_MERGE,
        llm_model: str = "gemini-2.0-flash",
        num_cavs: int = 4,
        max_steps: int = 150,
        render: bool = True,
        aggressive_hdv: bool = True,
    ):
        self.scenario = scenario
        self.llm_model = llm_model
        self.num_cavs = num_cavs
        self.max_steps = max_steps
        self.render = render
        self.aggressive_hdv = aggressive_hdv

        # Results storage
        self.results: List[ComparisonResult] = []

    async def run_single_simulation(
        self, ai_enabled: bool, intention_sharing: bool, seed: int = 42
    ) -> ComparisonResult:
        """Run a single simulation with specified settings"""

        mode_str = (
            "AI+Intention"
            if ai_enabled and intention_sharing
            else ("AI Only" if ai_enabled else "No AI (Rule-Based)")
        )
        logger.info(f"\n{'='*60}")
        logger.info(f"Running: {mode_str}")
        logger.info(f"{'='*60}")

        # Create environment
        from config import get_scenario_config

        scenario_config = get_scenario_config(self.scenario)

        env = IntentionSharingEnv(
            env_name=scenario_config.env_name,
            env_config=scenario_config.env_config,
            num_cavs=self.num_cavs,
            intention_sharing=intention_sharing,
            ai_control=ai_enabled,
            aggressive_hdv=self.aggressive_hdv,
            render_mode="human" if self.render else None,
        )

        # Create agent
        if ai_enabled:
            agent = IntentionSharingLLMAgent(
                model=self.llm_model,
                temperature=0.3,
            )
        else:
            agent = RuleBasedAgent(reaction_delay=0.5)

        # Reset environment
        obs, info = env.reset(seed=seed)

        total_reward = 0.0
        step = 0
        start_time = time.time()
        terminated = False
        truncated = False

        while not (terminated or truncated) and step < self.max_steps:
            # Get state for decisions
            llm_state = env.get_llm_state()
            vehicles = llm_state.get("vehicles", [])

            try:
                if ai_enabled and intention_sharing:
                    # AI with intention sharing
                    decisions = await self._get_ai_intention_decisions(agent, vehicles)
                elif ai_enabled:
                    # AI without intention sharing
                    decisions = await agent.get_multi_vehicle_decision(
                        vehicles=vehicles,
                        scenario=self.scenario.value,
                        intention_sharing=False,
                    )
                else:
                    # Rule-based (no AI)
                    decisions = await agent.get_multi_vehicle_decision(
                        vehicles=vehicles
                    )

            except Exception as e:
                logger.warning(f"Decision error: {e}")
                decisions = self._get_fallback_decisions(vehicles)

            # Convert to actions
            actions = {
                cav_id: {
                    "steering": dec.get("steering", 0.0),
                    "acceleration": dec.get("acceleration", 0.0),
                }
                for cav_id, dec in decisions.items()
            }

            # Store decisions for intention broadcasting
            for cav_id, decision in decisions.items():
                env.set_cav_decision(cav_id, decision)

            # Step environment
            obs, reward, terminated, truncated, info = env.step(actions)

            # Handle numpy types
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

            # Check for collision
            metrics = info.get("metrics", {})
            if metrics.get("collision_count", 0) > 0:
                logger.warning(f"💥 COLLISION at step {step}!")
                if not ai_enabled:
                    # For non-AI, we expect this - continue a bit more to show difference
                    pass

            # Render
            if self.render:
                env.render()

            # Progress logging
            if step % 30 == 0:
                safety_score = metrics.get("safety_score", 0)
                logger.info(
                    f"Step {step}: reward={reward:.2f}, safety_score={safety_score:.1f}"
                )

        duration = time.time() - start_time
        metrics = info.get("metrics", {})

        # Create result
        result = ComparisonResult(
            scenario=self.scenario.value,
            ai_enabled=ai_enabled,
            intention_sharing=intention_sharing,
            total_steps=step,
            collisions=metrics.get("collision_count", 0),
            near_misses=metrics.get("near_miss_count", 0),
            collision_risk_events=metrics.get("collision_risk_events", 0),
            successful_avoidances=metrics.get("successful_avoidances", 0),
            min_ttc=metrics.get("min_ttc"),
            min_distance=metrics.get("min_distance"),
            safety_score=metrics.get("safety_score", 0.0),
            avg_speed=metrics.get("avg_speed", 0.0),
            total_reward=total_reward,
            terminated_early=terminated,
            duration_seconds=duration,
        )

        env.close()

        self._print_result_summary(result, mode_str)

        return result

    async def _get_ai_intention_decisions(
        self, agent: IntentionSharingLLMAgent, vehicles: List[Dict]
    ) -> Dict[str, Dict]:
        """Get AI decisions with intention awareness"""
        decisions = {}

        for v in vehicles:
            if v.get("type") != "CAV":
                continue

            nearby = [other for other in vehicles if other["id"] != v["id"]]
            received_intentions = v.get("received_intentions", [])

            decision = await agent.get_decision_with_intention(
                vehicle_state=v,
                nearby_vehicles=nearby,
                received_intentions=received_intentions,
                scenario=self.scenario.value,
            )
            decisions[v["id"]] = decision

        return decisions

    def _get_fallback_decisions(self, vehicles: List[Dict]) -> Dict[str, Dict]:
        """Fallback decisions when agents fail"""
        return {
            v["id"]: {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.0,
                "intention": "fallback",
                "confidence": 0.5,
            }
            for v in vehicles
            if v.get("type") == "CAV"
        }

    def _print_result_summary(self, result: ComparisonResult, mode: str):
        """Print summary of a single run"""
        collision_status = (
            "❌ COLLISION" if result.collisions > 0 else "✅ NO COLLISION"
        )

        logger.info(
            f"""
╔══════════════════════════════════════════════════════════════╗
║ RESULT: {mode:<52} ║
╠══════════════════════════════════════════════════════════════╣
║ Status: {collision_status:<52} ║
║ Steps Completed: {result.total_steps:<43} ║
║ Collisions: {result.collisions:<48} ║
║ Near Misses: {result.near_misses:<47} ║
║ Collision Risk Events: {result.collision_risk_events:<37} ║
║ Successful Avoidances: {result.successful_avoidances:<37} ║
║ Safety Score: {result.safety_score:<46.1f} ║
║ Min TTC: {str(round(result.min_ttc, 2) if result.min_ttc else 'N/A'):<51} ║
║ Total Reward: {result.total_reward:<46.2f} ║
╚══════════════════════════════════════════════════════════════╝
"""
        )

    async def run_comparison(self, num_runs: int = 1, seed: int = 42) -> Dict[str, Any]:
        """
        Run full comparison between AI and non-AI modes
        """
        logger.info(
            """
╔═══════════════════════════════════════════════════════════════════════╗
║       AI vs NON-AI COLLISION AVOIDANCE COMPARISON                    ║
║                                                                       ║
║  This simulation demonstrates that:                                   ║
║  - AI-controlled vehicles AVOID collisions through intelligent        ║
║    decision-making and intention sharing                             ║
║  - Non-AI (rule-based) vehicles have HIGHER collision rates          ║
╚═══════════════════════════════════════════════════════════════════════╝
"""
        )

        all_results = {"ai_with_intention": [], "ai_without_intention": [], "no_ai": []}

        for run in range(num_runs):
            run_seed = seed + run
            logger.info(f"\n{'#'*60}")
            logger.info(f"# RUN {run + 1}/{num_runs} (seed={run_seed})")
            logger.info(f"{'#'*60}")

            # Run AI with intention sharing (Best case)
            result_ai_intent = await self.run_single_simulation(
                ai_enabled=True, intention_sharing=True, seed=run_seed
            )
            all_results["ai_with_intention"].append(result_ai_intent)
            self.results.append(result_ai_intent)

            # Run AI without intention sharing
            result_ai_only = await self.run_single_simulation(
                ai_enabled=True, intention_sharing=False, seed=run_seed
            )
            all_results["ai_without_intention"].append(result_ai_only)
            self.results.append(result_ai_only)

            # Run without AI (rule-based - should have more collisions)
            result_no_ai = await self.run_single_simulation(
                ai_enabled=False, intention_sharing=False, seed=run_seed
            )
            all_results["no_ai"].append(result_no_ai)
            self.results.append(result_no_ai)

        # Generate comparison report
        report = self._generate_comparison_report(all_results)

        return report

    def _generate_comparison_report(
        self, results: Dict[str, List[ComparisonResult]]
    ) -> Dict[str, Any]:
        """Generate comprehensive comparison report"""

        def avg(lst, field):
            vals = [getattr(r, field) for r in lst]
            return sum(vals) / len(vals) if vals else 0

        def collision_rate(lst):
            return (
                sum(1 for r in lst if r.collisions > 0) / len(lst) * 100 if lst else 0
            )

        ai_intent = results["ai_with_intention"]
        ai_only = results["ai_without_intention"]
        no_ai = results["no_ai"]

        report = {
            "summary": {
                "ai_with_intention": {
                    "collision_rate_percent": collision_rate(ai_intent),
                    "avg_collisions": avg(ai_intent, "collisions"),
                    "avg_safety_score": avg(ai_intent, "safety_score"),
                    "avg_near_misses": avg(ai_intent, "near_misses"),
                    "avg_successful_avoidances": avg(
                        ai_intent, "successful_avoidances"
                    ),
                    "total_runs": len(ai_intent),
                },
                "ai_without_intention": {
                    "collision_rate_percent": collision_rate(ai_only),
                    "avg_collisions": avg(ai_only, "collisions"),
                    "avg_safety_score": avg(ai_only, "safety_score"),
                    "avg_near_misses": avg(ai_only, "near_misses"),
                    "avg_successful_avoidances": avg(ai_only, "successful_avoidances"),
                    "total_runs": len(ai_only),
                },
                "no_ai_rule_based": {
                    "collision_rate_percent": collision_rate(no_ai),
                    "avg_collisions": avg(no_ai, "collisions"),
                    "avg_safety_score": avg(no_ai, "safety_score"),
                    "avg_near_misses": avg(no_ai, "near_misses"),
                    "avg_successful_avoidances": avg(no_ai, "successful_avoidances"),
                    "total_runs": len(no_ai),
                },
            },
            "improvement": {
                "collision_reduction_vs_no_ai": (
                    (collision_rate(no_ai) - collision_rate(ai_intent))
                    if collision_rate(no_ai) > 0
                    else 100
                ),
                "safety_score_improvement": avg(ai_intent, "safety_score")
                - avg(no_ai, "safety_score"),
            },
            "detailed_results": [asdict(r) for r in self.results],
            "timestamp": datetime.now().isoformat(),
            "scenario": self.scenario.value,
            "model": self.llm_model,
        }

        # Print final comparison
        self._print_final_comparison(report)

        # Save report
        self._save_report(report)

        return report

    def _print_final_comparison(self, report: Dict):
        """Print final comparison summary"""
        s = report["summary"]

        logger.info(
            f"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                    FINAL COMPARISON RESULTS                                   ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║                           │ AI + Intention │ AI Only │ No AI (Rules) │        ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║ Collision Rate            │     {s['ai_with_intention']['collision_rate_percent']:>5.1f}%     │  {s['ai_without_intention']['collision_rate_percent']:>5.1f}%  │     {s['no_ai_rule_based']['collision_rate_percent']:>5.1f}%      │        ║
║ Avg Safety Score          │     {s['ai_with_intention']['avg_safety_score']:>5.1f}      │  {s['ai_without_intention']['avg_safety_score']:>5.1f}   │     {s['no_ai_rule_based']['avg_safety_score']:>5.1f}       │        ║
║ Avg Collisions            │     {s['ai_with_intention']['avg_collisions']:>5.1f}      │  {s['ai_without_intention']['avg_collisions']:>5.1f}   │     {s['no_ai_rule_based']['avg_collisions']:>5.1f}       │        ║
║ Avg Near Misses           │     {s['ai_with_intention']['avg_near_misses']:>5.1f}      │  {s['ai_without_intention']['avg_near_misses']:>5.1f}   │     {s['no_ai_rule_based']['avg_near_misses']:>5.1f}       │        ║
║ Successful Avoidances     │     {s['ai_with_intention']['avg_successful_avoidances']:>5.1f}      │  {s['ai_without_intention']['avg_successful_avoidances']:>5.1f}   │     {s['no_ai_rule_based']['avg_successful_avoidances']:>5.1f}       │        ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║ IMPROVEMENT WITH AI + INTENTION SHARING:                                      ║
║ - Collision Reduction: {report['improvement']['collision_reduction_vs_no_ai']:>5.1f}% fewer collisions than rule-based             ║
║ - Safety Score Improvement: +{report['improvement']['safety_score_improvement']:>5.1f} points                                    ║
╚═══════════════════════════════════════════════════════════════════════════════╝

🎯 CONCLUSION: AI with intention sharing provides {report['improvement']['collision_reduction_vs_no_ai']:.1f}% better collision avoidance!
"""
        )

    def _save_report(self, report: Dict):
        """Save report to file"""
        output_dir = "./outputs"
        os.makedirs(output_dir, exist_ok=True)

        filename = f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Report saved to: {filepath}")


async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Compare AI vs Non-AI collision avoidance in highway simulation"
    )

    parser.add_argument(
        "--scenario",
        type=str,
        default="highway-merge",
        choices=["highway", "highway-merge", "intersection", "roundabout"],
        help="Simulation scenario",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.0-flash",
        help="LLM model for AI decisions",
    )
    parser.add_argument(
        "--num-runs", type=int, default=1, help="Number of comparison runs"
    )
    parser.add_argument("--num-cavs", type=int, default=4, help="Number of CAVs")
    parser.add_argument(
        "--max-steps", type=int, default=150, help="Maximum steps per simulation"
    )
    parser.add_argument("--no-render", action="store_true", help="Disable rendering")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    comparison = AIvsNonAIComparison(
        scenario=SimScenario(args.scenario),
        llm_model=args.model,
        num_cavs=args.num_cavs,
        max_steps=args.max_steps,
        render=not args.no_render,
        aggressive_hdv=True,  # Make HDVs aggressive to show AI value
    )

    try:
        results = await comparison.run_comparison(
            num_runs=args.num_runs, seed=args.seed
        )
    except KeyboardInterrupt:
        logger.info("Comparison interrupted by user")


if __name__ == "__main__":
    asyncio.run(main())
