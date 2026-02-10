"""
Main Simulation Runner
Runs HighwayEnv simulation with LLM-based intention sharing
"""

import asyncio
import argparse
import logging
import sys
import os
import time
import numpy as np
from typing import Dict, Any, Optional

# Add paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import SimulationConfig, SimScenario, get_scenario_config
from environments import IntentionSharingEnv
from agents import IntentionSharingLLMAgent
from utils import MetricsRecorder, SimulationMetrics

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class IntentionSharingSimulator:
    """
    Main simulator class for HighwayEnv with LLM intention sharing
    """

    def __init__(self, config: SimulationConfig):
        """
        Initialize the simulator

        Args:
            config: Simulation configuration
        """
        self.config = config

        # Get scenario-specific config
        scenario_config = get_scenario_config(config.scenario)

        # Create environment with AI control settings
        self.env = IntentionSharingEnv(
            env_name=scenario_config.env_name,
            env_config=scenario_config.env_config,
            num_cavs=config.num_cavs,
            intention_sharing=config.intention_sharing,
            packet_loss_rate=config.packet_loss_rate,
            communication_range=config.communication_range,
            render_mode=config.render_mode,
            ai_control=config.ai_control,
            aggressive_hdv=config.aggressive_hdv,
        )

        # Create LLM agent
        self.agent = IntentionSharingLLMAgent(
            model=config.llm_model,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
        )

        # Metrics recorder
        self.metrics_recorder: Optional[MetricsRecorder] = None

        logger.info(
            f"Simulator initialized: {config.scenario.value}, {config.num_cavs} CAVs"
        )

    async def run_episode(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """
        Run a single simulation episode

        Args:
            seed: Random seed for reproducibility

        Returns:
            Episode results dictionary
        """

        # Reset environment
        obs, info = self.env.reset(seed=seed)

        total_reward = 0.0
        step = 0
        episode_start = time.time()

        terminated = False
        truncated = False

        logger.info(f"Starting episode (max_steps={self.config.max_steps})")

        while not (terminated or truncated) and step < self.config.max_steps:
            step_start = time.time()

            # Get LLM state
            llm_state = self.env.get_llm_state()

            # Get decisions from LLM
            try:
                if self.config.intention_sharing:
                    # Use intention-aware decision making
                    decisions = await self._get_intention_aware_decisions(llm_state)
                else:
                    # Use basic decision making
                    decisions = await self._get_basic_decisions(llm_state)

                decision_time_ms = (time.time() - step_start) * 1000

            except Exception as e:
                logger.warning(f"Decision error at step {step}: {e}")
                decisions = self._get_fallback_decisions()
                decision_time_ms = 0.0

            # Convert decisions to actions
            actions = self._decisions_to_actions(decisions)

            # Store decisions for intention broadcasting
            for cav_id, decision in decisions.items():
                self.env.set_cav_decision(cav_id, decision)

            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(actions)

            # Convert to Python types (HighwayEnv may return numpy types)
            terminated = (
                bool(terminated)
                if hasattr(terminated, "__bool__")
                else (
                    bool(np.any(terminated))
                    if isinstance(terminated, np.ndarray)
                    else bool(terminated)
                )
            )
            truncated = (
                bool(truncated)
                if hasattr(truncated, "__bool__")
                else (
                    bool(np.any(truncated))
                    if isinstance(truncated, np.ndarray)
                    else bool(truncated)
                )
            )
            reward = float(reward) if not isinstance(reward, float) else reward

            total_reward += reward

            # Record metrics
            if self.metrics_recorder:
                speeds = [v.get("speed", 0) for v in obs.get("vehicles", [])]
                self.metrics_recorder.record_step(speeds, [], 0.0)

                for cav_id, decision in decisions.items():
                    self.metrics_recorder.record_decision(
                        decision_time_ms / len(decisions),
                        decision.get("action", "maintain"),
                        decision.get("confidence", 0.5),
                    )

                if info.get("metrics", {}).get("collision_count", 0) > 0:
                    self.metrics_recorder.record_collision()

            # Render if enabled
            if self.config.render_mode == "human":
                self.env.render()

            step += 1

            # Log progress
            if step % 50 == 0:
                logger.info(
                    f"Step {step}: reward={reward:.2f}, total={total_reward:.2f}"
                )

        episode_duration = time.time() - episode_start

        # Episode results
        results = {
            "steps": step,
            "total_reward": total_reward,
            "duration_seconds": episode_duration,
            "terminated": terminated,
            "truncated": truncated,
            "final_metrics": info.get("metrics", {}),
        }

        logger.info(
            f"Episode complete: {step} steps, reward={total_reward:.2f}, duration={episode_duration:.1f}s"
        )

        return results

    async def _get_intention_aware_decisions(
        self,
        llm_state: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        """Get decisions using intention-aware reasoning"""

        vehicles = llm_state.get("vehicles", [])
        decisions = {}

        for vehicle in vehicles:
            if vehicle.get("type") != "CAV":
                continue

            cav_id = vehicle["id"]

            # Get nearby vehicles
            nearby = [v for v in vehicles if v["id"] != cav_id]

            # Get received intentions
            received_intentions = vehicle.get("received_intentions", [])

            # Get decision from LLM
            decision = await self.agent.get_decision_with_intention(
                vehicle_state=vehicle,
                nearby_vehicles=nearby,
                received_intentions=received_intentions,
                scenario=llm_state.get("scenario", "highway"),
            )

            decisions[cav_id] = decision

        return decisions

    async def _get_basic_decisions(
        self,
        llm_state: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        """Get basic decisions without intention sharing"""

        vehicles = llm_state.get("vehicles", [])

        # Use multi-vehicle decision endpoint
        decisions = await self.agent.get_multi_vehicle_decision(
            vehicles=vehicles,
            scenario=llm_state.get("scenario", "highway"),
            intention_sharing=False,
        )

        return decisions

    def _get_fallback_decisions(self) -> Dict[str, Dict[str, Any]]:
        """Get safe fallback decisions when LLM fails"""

        decisions = {}
        for cav_id in self.env.cavs.keys():
            decisions[cav_id] = {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.0,
                "intention": "fallback_maintain",
                "confidence": 0.5,
            }
        return decisions

    def _decisions_to_actions(
        self,
        decisions: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, float]]:
        """Convert LLM decisions to environment actions"""

        actions = {}
        for cav_id, decision in decisions.items():
            actions[cav_id] = {
                "steering": decision.get("steering", 0.0),
                "acceleration": decision.get("acceleration", 0.0),
            }
        return actions

    async def run(
        self,
        num_episodes: int = 1,
        collect_metrics: bool = True,
    ) -> Dict[str, Any]:
        """
        Run multiple episodes

        Args:
            num_episodes: Number of episodes to run
            collect_metrics: Whether to collect and return metrics

        Returns:
            Aggregated results
        """

        all_results = []

        if collect_metrics:
            self.metrics_recorder = MetricsRecorder(
                model=self.config.llm_model,
                scenario=self.config.scenario.value,
                output_dir=self.config.output_dir,
            )
            self.metrics_recorder.start()

        for ep in range(num_episodes):
            logger.info(f"\n{'='*50}")
            logger.info(f"Episode {ep + 1}/{num_episodes}")
            logger.info(f"{'='*50}")

            seed = self.config.seed + ep if self.config.seed else None

            try:
                results = await self.run_episode(seed=seed)
                all_results.append(results)
            except Exception as e:
                logger.error(f"Episode {ep + 1} failed: {e}")
                all_results.append({"error": str(e)})

        if collect_metrics:
            self.metrics_recorder.stop()
            metrics = self.metrics_recorder.get_metrics()
            metrics_path = self.metrics_recorder.save_metrics()
            logger.info(f"Metrics saved to: {metrics_path}")
        else:
            metrics = None

        # Aggregate results
        successful = [r for r in all_results if "error" not in r]

        aggregate = {
            "num_episodes": num_episodes,
            "successful_episodes": len(successful),
            "avg_reward": (
                sum(r["total_reward"] for r in successful) / len(successful)
                if successful
                else 0
            ),
            "avg_steps": (
                sum(r["steps"] for r in successful) / len(successful)
                if successful
                else 0
            ),
            "all_results": all_results,
        }

        if metrics:
            aggregate["metrics"] = metrics.to_dict()
            print(metrics.summary())

        return aggregate

    def close(self):
        """Cleanup resources"""
        self.env.close()


async def main():
    """Main entry point"""

    parser = argparse.ArgumentParser(
        description="Run HighwayEnv simulation with LLM intention sharing"
    )

    parser.add_argument(
        "--scenario",
        type=str,
        default="highway-merge",
        choices=["highway", "highway-merge", "intersection", "roundabout"],
        help="Simulation scenario",
    )
    parser.add_argument(
        "--model", type=str, default="gemini-2.0-flash", help="LLM model to use"
    )
    parser.add_argument("--num-cavs", type=int, default=4, help="Number of CAVs")
    parser.add_argument(
        "--episodes", type=int, default=1, help="Number of episodes to run"
    )
    parser.add_argument(
        "--max-steps", type=int, default=200, help="Maximum steps per episode"
    )
    parser.add_argument(
        "--no-intention", action="store_true", help="Disable intention sharing"
    )
    parser.add_argument(
        "--packet-loss",
        type=float,
        default=0.0,
        help="V2V packet loss rate (0.0 to 1.0)",
    )
    parser.add_argument("--no-render", action="store_true", help="Disable rendering")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Output directory for metrics",
    )
    parser.add_argument(
        "--no-ai", action="store_true", help="Disable AI control (use rule-based)"
    )
    parser.add_argument(
        "--aggressive-hdv", action="store_true", help="Make HDVs more aggressive"
    )

    args = parser.parse_args()

    # Create configuration
    config = SimulationConfig(
        scenario=SimScenario(args.scenario),
        llm_model=args.model,
        num_cavs=args.num_cavs,
        max_steps=args.max_steps,
        intention_sharing=not args.no_intention,
        packet_loss_rate=args.packet_loss,
        render_mode=None if args.no_render else "human",
        seed=args.seed,
        output_dir=args.output_dir,
        ai_control=not args.no_ai,
        aggressive_hdv=args.aggressive_hdv,
    )

    ai_status = "AI ENABLED" if config.ai_control else "NO AI (Rule-based)"

    logger.info(
        f"""
╔═══════════════════════════════════════════════════════════════╗
║     HIGHWAYENV SIMULATION WITH LLM INTENTION SHARING         ║
╠═══════════════════════════════════════════════════════════════╣
║ Scenario: {config.scenario.value:<20}                        ║
║ Model: {config.llm_model:<25}                        ║
║ CAVs: {config.num_cavs:<5} Intention Sharing: {"ON" if config.intention_sharing else "OFF":<5}           ║
║ AI Control: {ai_status:<20}                        ║
║ Episodes: {args.episodes:<5} Max Steps: {config.max_steps:<5}                    ║
╚═══════════════════════════════════════════════════════════════╝
"""
    )

    # Create and run simulator
    simulator = IntentionSharingSimulator(config)

    try:
        results = await simulator.run(num_episodes=args.episodes)

        logger.info("\n" + "=" * 60)
        logger.info("SIMULATION COMPLETE")
        logger.info(
            f"Successful episodes: {results['successful_episodes']}/{results['num_episodes']}"
        )
        logger.info(f"Average reward: {results['avg_reward']:.2f}")
        logger.info(f"Average steps: {results['avg_steps']:.1f}")

    except KeyboardInterrupt:
        logger.info("Simulation interrupted by user")
    finally:
        simulator.close()


if __name__ == "__main__":
    asyncio.run(main())
