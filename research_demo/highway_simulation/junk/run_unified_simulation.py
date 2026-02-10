"""
Unified Multi-Model Simulation with Enhanced Collision Avoidance
Combines ISDT, MAPPO, Q-FAIR-MIX, and LLM with Intention Sharing

Main Features:
1. Multi-model decision fusion for robust control
2. Enhanced V2V intention sharing
3. AI-driven collision avoidance
4. Real-time safety monitoring
5. Environment integrated in main execution
"""

import asyncio
import sys
import os
import time
import numpy as np
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import json

# Setup paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Environment setup
highway_env_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "ADK",
    "HighwayEnv-master",
    "HighwayEnv-master",
)
if os.path.exists(highway_env_path):
    sys.path.insert(0, highway_env_path)

import gymnasium as gym
import highway_env
from highway_env.envs import HighwayEnv

# Local imports
from config import SimulationConfig, SimScenario
from environments import IntentionSharingEnv
from agents.unified_agent import (
    UnifiedMultiModelAgent,
    DecisionMode,
    IntentionData,
)
from utils import MetricsRecorder, SimulationMetrics

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class SimulationResults:
    """Results from simulation run"""

    total_steps: int
    total_reward: float
    collisions: int
    near_misses: int
    successful_avoidances: int
    avg_speed: float
    avg_safety_score: float
    avg_ttc: float
    decision_distribution: Dict[str, int]
    emergency_brakes: int
    trajectory: List[Dict[str, Any]]


class UnifiedMultiModelSimulator:
    """
    Unified simulator combining all research models
    Environment is integrated within this main class
    """

    def __init__(self, config: SimulationConfig):
        """
        Initialize unified simulator

        Args:
            config: Simulation configuration
        """
        self.config = config

        # Initialize environment (integrated here)
        self.env = self._create_environment()

        # Initialize unified agent
        self.agent = UnifiedMultiModelAgent(
            llm_model=config.llm_model,
            device="cpu",
            enable_isdt=True,
            enable_mappo=True,
            enable_qfairmix=True,
            enable_llm=True,
            default_mode=DecisionMode.HYBRID,
            safety_threshold=0.7,
        )

        # Metrics
        self.metrics_recorder = MetricsRecorder(output_dir=config.output_dir)

        # Shared intentions storage
        self.shared_intentions: Dict[str, IntentionData] = {}

        # Statistics
        self.stats = {
            "total_steps": 0,
            "collisions": 0,
            "near_misses": 0,
            "successful_avoidances": 0,
            "emergency_brakes": 0,
            "decision_counts": {
                "llm": 0,
                "isdt": 0,
                "mappo": 0,
                "qfairmix": 0,
                "hybrid": 0,
            },
        }

        logger.info("UnifiedMultiModelSimulator initialized")
        logger.info(f"Scenario: {config.scenario.value}")
        logger.info(f"LLM Model: {config.llm_model}")
        logger.info(f"Decision Mode: HYBRID (all models)")

    def _create_environment(self) -> IntentionSharingEnv:
        """Create and configure the highway environment"""

        # Environment configuration based on scenario
        if self.config.scenario == SimScenario.HIGHWAY_MERGE:
            env_name = "merge-v0"
            env_config = {
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 5,
                    "features": ["presence", "x", "y", "vx", "vy", "heading"],
                    "absolute": False,
                },
                "action": {
                    "type": "ContinuousAction",
                    "longitudinal": True,
                    "lateral": True,
                },
                "simulation_frequency": 15,
                "policy_frequency": 5,
                "duration": 40,
                "collision_reward": -10,
                "right_lane_reward": 0.1,
                "high_speed_reward": 0.4,
                "reward_speed_range": [20, 30],
                "normalize_reward": True,
                "offroad_terminal": True,
            }
        else:
            env_name = "highway-v0"
            env_config = {
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 5,
                    "features": ["presence", "x", "y", "vx", "vy", "heading"],
                    "absolute": False,
                },
                "action": {
                    "type": "ContinuousAction",
                    "longitudinal": True,
                    "lateral": True,
                },
                "lanes_count": 4,
                "vehicles_count": 50,
                "controlled_vehicles": self.config.num_cavs,
                "duration": 40,
                "collision_reward": -10,
                "right_lane_reward": 0.1,
                "high_speed_reward": 0.4,
                "reward_speed_range": [20, 30],
                "normalize_reward": True,
            }

        # Create intention-sharing environment
        env = IntentionSharingEnv(
            env_name=env_name,
            env_config=env_config,
            num_cavs=self.config.num_cavs,
            intention_sharing=self.config.intention_sharing,
            packet_loss_rate=self.config.packet_loss_rate,
            communication_range=self.config.communication_range,
            render_mode=self.config.render_mode,
            ai_control=self.config.ai_control,
            aggressive_hdv=self.config.aggressive_hdv,
        )

        return env

    async def run_episode(self, seed: Optional[int] = None) -> SimulationResults:
        """
        Run a single simulation episode

        Args:
            seed: Random seed

        Returns:
            SimulationResults
        """
        # Reset environment
        obs, info = self.env.reset(seed=seed)

        total_reward = 0.0
        step = 0
        terminated = False
        truncated = False
        trajectory = []

        logger.info(f"Starting episode (max_steps={self.config.max_steps})")

        while not (terminated or truncated) and step < self.config.max_steps:
            step_start = time.time()

            # Get vehicle states from environment
            vehicle_states = self._extract_vehicle_states(obs, info)

            # Get nearby vehicles for ego vehicle
            ego_state = vehicle_states[0]  # Assume first is ego
            nearby_vehicles = vehicle_states[1:]

            # Get shared intentions from other vehicles
            shared_intentions_list = list(self.shared_intentions.values())

            # Get unified decision from multi-model agent
            action, intention = await self.agent.get_unified_decision(
                vehicle_state=ego_state,
                nearby_vehicles=nearby_vehicles,
                shared_intentions=shared_intentions_list,
                scenario=self.config.scenario.value,
                mode=DecisionMode.HYBRID,
            )

            # Store intention for sharing
            self.shared_intentions[ego_state.get("id", "ego")] = intention

            # Convert action to environment format (dictionary per CAV)
            ego_id = ego_state.get("id", "CAV_0")
            env_action = {
                ego_id: {
                    "steering": action["steering"],
                    "acceleration": action["acceleration"],
                }
            }

            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(env_action)

            total_reward += reward
            step += 1

            # Update statistics
            self._update_statistics(intention, info)

            # Record trajectory
            trajectory.append(
                {
                    "step": step,
                    "position": intention.position,
                    "velocity": intention.velocity,
                    "action": action,
                    "collision_risk": intention.collision_risk,
                    "ttc": intention.ttc,
                    "safety_score": intention.safety_score,
                    "intention": intention.intention_text,
                }
            )

            # Render if enabled
            if self.config.render_mode == "human":
                self.env.render()

            # Log progress
            if step % 10 == 0:
                logger.info(
                    f"Step {step}: Reward={reward:.2f}, "
                    f"Risk={intention.collision_risk:.2f}, "
                    f"TTC={intention.ttc:.1f}s, "
                    f"Action={intention.intention_text}"
                )

            # Check for collision
            if info.get("crashed", False):
                logger.warning(f"COLLISION at step {step}!")
                self.stats["collisions"] += 1

            # Small delay for visualization
            if self.config.render_mode == "human":
                await asyncio.sleep(0.05)

        # Calculate results
        results = self._calculate_results(step, total_reward, trajectory)

        logger.info(f"Episode completed: {step} steps, reward={total_reward:.2f}")
        logger.info(
            f"Collisions: {results.collisions}, Near misses: {results.near_misses}"
        )
        logger.info(f"Successful avoidances: {results.successful_avoidances}")
        logger.info(f"Average safety score: {results.avg_safety_score:.2f}")

        return results

    def _extract_vehicle_states(
        self, obs: np.ndarray, info: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Extract vehicle states from observation"""
        vehicles = []

        # Check if obs is a dictionary (enhanced observation format)
        if isinstance(obs, dict):
            # Enhanced observation format from IntentionSharingEnv
            if "vehicles" in obs:
                return obs["vehicles"]
            else:
                return []

        # Legacy format: Observation array [presence, x, y, vx, vy, heading] for each vehicle
        num_vehicles = obs.shape[0]

        for i in range(num_vehicles):
            if obs[i, 0] > 0.5:  # Vehicle present
                vehicle = {
                    "id": f"vehicle_{i}",
                    "x": float(obs[i, 1]),
                    "y": float(obs[i, 2]),
                    "vx": float(obs[i, 3]),
                    "vy": float(obs[i, 4]),
                    "heading": float(obs[i, 5]),
                    "timestamp": time.time(),
                }
                vehicles.append(vehicle)

        return vehicles

    def _update_statistics(self, intention: IntentionData, info: Dict[str, Any]):
        """Update simulation statistics"""
        self.stats["total_steps"] += 1

        # Count emergency brakes
        if "EMERGENCY" in intention.intention_text:
            self.stats["emergency_brakes"] += 1

        # Count near misses (high risk but no collision)
        if intention.collision_risk > 0.7 and not info.get("crashed", False):
            self.stats["near_misses"] += 1

        # Count successful avoidances
        if intention.ttc < 3.0 and not info.get("crashed", False):
            self.stats["successful_avoidances"] += 1

        # Track decision mode usage
        self.stats["decision_counts"]["hybrid"] += 1

    def _calculate_results(
        self, steps: int, total_reward: float, trajectory: List[Dict[str, Any]]
    ) -> SimulationResults:
        """Calculate final results"""

        # Calculate averages
        avg_speed = 0.0
        avg_safety_score = 0.0
        avg_ttc = 0.0

        if trajectory:
            speeds = [
                np.sqrt(t["velocity"][0] ** 2 + t["velocity"][1] ** 2)
                for t in trajectory
            ]
            avg_speed = np.mean(speeds)

            safety_scores = [t["safety_score"] for t in trajectory]
            avg_safety_score = np.mean(safety_scores)

            ttcs = [t["ttc"] for t in trajectory if t["ttc"] < 100]
            avg_ttc = np.mean(ttcs) if ttcs else float("inf")

        return SimulationResults(
            total_steps=steps,
            total_reward=total_reward,
            collisions=self.stats["collisions"],
            near_misses=self.stats["near_misses"],
            successful_avoidances=self.stats["successful_avoidances"],
            avg_speed=avg_speed,
            avg_safety_score=avg_safety_score,
            avg_ttc=avg_ttc,
            decision_distribution=self.stats["decision_counts"].copy(),
            emergency_brakes=self.stats["emergency_brakes"],
            trajectory=trajectory,
        )

    async def run(
        self, num_episodes: int = 1, collect_metrics: bool = True
    ) -> Dict[str, Any]:
        """
        Run multiple episodes

        Args:
            num_episodes: Number of episodes to run
            collect_metrics: Whether to collect detailed metrics

        Returns:
            Aggregated results
        """
        all_results = []

        for episode in range(num_episodes):
            logger.info(f"\n{'='*60}")
            logger.info(f"Episode {episode + 1}/{num_episodes}")
            logger.info(f"{'='*60}")

            results = await self.run_episode(seed=self.config.seed + episode)
            all_results.append(results)

            # Save results
            if collect_metrics:
                self._save_episode_results(episode, results)

        # Aggregate results
        aggregated = self._aggregate_results(all_results)

        return aggregated

    def _save_episode_results(self, episode: int, results: SimulationResults):
        """Save episode results to file"""
        output_file = os.path.join(
            self.config.output_dir, f"unified_episode_{episode}_{int(time.time())}.json"
        )

        os.makedirs(self.config.output_dir, exist_ok=True)

        data = {
            "episode": episode,
            "config": {
                "scenario": self.config.scenario.value,
                "llm_model": self.config.llm_model,
                "num_cavs": self.config.num_cavs,
                "intention_sharing": self.config.intention_sharing,
            },
            "results": {
                "total_steps": results.total_steps,
                "total_reward": results.total_reward,
                "collisions": results.collisions,
                "near_misses": results.near_misses,
                "successful_avoidances": results.successful_avoidances,
                "avg_speed": results.avg_speed,
                "avg_safety_score": results.avg_safety_score,
                "avg_ttc": results.avg_ttc,
                "emergency_brakes": results.emergency_brakes,
                "decision_distribution": results.decision_distribution,
            },
            "trajectory": results.trajectory,
        }

        with open(output_file, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Results saved to {output_file}")

    def _aggregate_results(
        self, all_results: List[SimulationResults]
    ) -> Dict[str, Any]:
        """Aggregate results from multiple episodes"""

        if not all_results:
            return {}

        return {
            "num_episodes": len(all_results),
            "avg_steps": np.mean([r.total_steps for r in all_results]),
            "avg_reward": np.mean([r.total_reward for r in all_results]),
            "total_collisions": sum(r.collisions for r in all_results),
            "total_near_misses": sum(r.near_misses for r in all_results),
            "total_avoidances": sum(r.successful_avoidances for r in all_results),
            "avg_speed": np.mean([r.avg_speed for r in all_results]),
            "avg_safety_score": np.mean([r.avg_safety_score for r in all_results]),
            "avg_ttc": np.mean([r.avg_ttc for r in all_results if r.avg_ttc < 100]),
            "emergency_brakes": sum(r.emergency_brakes for r in all_results),
            "collision_rate": sum(r.collisions for r in all_results) / len(all_results),
        }

    def close(self):
        """Close environment and cleanup"""
        self.env.close()
        logger.info("Simulator closed")


# Main execution function
async def main():
    """Main execution"""

    print(
        """
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║      🚗 UNIFIED MULTI-MODEL SIMULATION WITH AI COLLISION AVOIDANCE 🚗    ║
║                                                                           ║
║  Research Models Integrated:                                             ║
║  ✓ ISDT - Sequential Stackelberg Decision Making                        ║
║  ✓ MAPPO - Multi-Agent Proximal Policy Optimization                     ║
║  ✓ Q-FAIR-MIX - Fair Multi-Agent Q-Learning                             ║
║  ✓ LLM (Gemini) - Intention Reasoning & Safety Validation               ║
║                                                                           ║
║  Key Features:                                                            ║
║  • Multi-model decision fusion                                           ║
║  • V2V intention sharing for coordination                                ║
║  • AI-driven collision avoidance                                         ║
║  • Real-time safety monitoring                                           ║
║  • Emergency brake with TTC < 1.5s                                       ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
    """
    )

    # Load environment variables
    from dotenv import load_dotenv

    backend_env = os.path.join(os.path.dirname(__file__), "..", "backend", ".env")
    if os.path.exists(backend_env):
        load_dotenv(backend_env)

    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  WARNING: GOOGLE_API_KEY not found!")
        print("   LLM decision-making will be limited")
        print()

    # Configuration
    config = SimulationConfig(
        scenario=SimScenario.HIGHWAY_MERGE,
        llm_model="gemini-2.0-flash-exp",  # Using latest Gemini with better reasoning
        num_cavs=4,
        max_steps=200,
        intention_sharing=True,
        packet_loss_rate=0.0,
        communication_range=150.0,
        render_mode="human",  # Show visualization
        seed=42,
        output_dir="./unified_outputs",
        ai_control=True,
        aggressive_hdv=False,
    )

    print(f"🚀 Configuration:")
    print(f"   Scenario: {config.scenario.value}")
    print(f"   LLM Model: {config.llm_model}")
    print(f"   CAVs: {config.num_cavs}")
    print(f"   Intention Sharing: {'ON' if config.intention_sharing else 'OFF'}")
    print(f"   AI Control: {'ON' if config.ai_control else 'OFF'}")
    print(f"   Max Steps: {config.max_steps}")
    print()
    print("👀 Watch the pygame window for the simulation!")
    print("   Press Ctrl+C to stop")
    print()

    # Create simulator
    simulator = UnifiedMultiModelSimulator(config)

    try:
        # Run simulation
        results = await simulator.run(num_episodes=1, collect_metrics=True)

        # Display results
        print("\n" + "=" * 80)
        print("✅ SIMULATION COMPLETE!")
        print("=" * 80)
        print(f"   Average Steps: {results['avg_steps']:.0f}")
        print(f"   Average Reward: {results['avg_reward']:.2f}")
        print(f"   Total Collisions: {results['total_collisions']}")
        print(f"   Near Misses: {results['total_near_misses']}")
        print(f"   Successful Avoidances: {results['total_avoidances']}")
        print(f"   Emergency Brakes: {results['emergency_brakes']}")
        print(f"   Average Speed: {results['avg_speed']:.1f} m/s")
        print(f"   Average Safety Score: {results['avg_safety_score']:.2f}/1.00")
        print(f"   Average TTC: {results.get('avg_ttc', 'N/A')} seconds")
        print(f"   Collision Rate: {results['collision_rate']:.2f} per episode")
        print("=" * 80)

        # Safety assessment
        if results["total_collisions"] == 0:
            print("🎉 PERFECT SAFETY - No collisions!")
        elif results["total_collisions"] < 3:
            print("✓ Good safety performance")
        else:
            print("⚠️  Safety needs improvement")

        if results["total_avoidances"] > 0:
            print(f"👍 {results['total_avoidances']} successful collision avoidances!")

    except KeyboardInterrupt:
        print("\n⏹️  Simulation stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
    finally:
        simulator.close()


if __name__ == "__main__":
    asyncio.run(main())
