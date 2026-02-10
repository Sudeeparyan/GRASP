"""
Model Comparison Script
Compare different LLM models for autonomous vehicle decision-making
"""

import asyncio
import argparse
import logging
import json
import os
from datetime import datetime
from typing import List, Dict, Any

from config import SimulationConfig, SimScenario
from run_simulation import IntentionSharingSimulator
from utils import SimulationMetrics, compare_metrics

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def run_comparison(
    models: List[str],
    scenarios: List[str],
    episodes_per_config: int = 3,
    output_dir: str = "./comparison_results",
) -> Dict[str, Any]:
    """
    Run comparison across multiple models and scenarios

    Args:
        models: List of LLM models to compare
        scenarios: List of scenarios to test
        episodes_per_config: Number of episodes per model/scenario combination
        output_dir: Directory for results

    Returns:
        Comparison results dictionary
    """

    os.makedirs(output_dir, exist_ok=True)

    all_metrics: List[SimulationMetrics] = []
    results_by_model: Dict[str, Dict[str, Any]] = {}

    total_runs = len(models) * len(scenarios) * episodes_per_config
    current_run = 0

    logger.info(
        f"""
╔═══════════════════════════════════════════════════════════════╗
║              MODEL COMPARISON EXPERIMENT                      ║
╠═══════════════════════════════════════════════════════════════╣
║ Models: {', '.join(models):<50} ║
║ Scenarios: {', '.join(scenarios):<47} ║
║ Episodes per config: {episodes_per_config:<10}                        ║
║ Total runs: {total_runs:<10}                                    ║
╚═══════════════════════════════════════════════════════════════╝
"""
    )

    for model in models:
        results_by_model[model] = {}

        for scenario in scenarios:
            logger.info(f"\n{'='*60}")
            logger.info(f"Running: {model} on {scenario}")
            logger.info(f"{'='*60}")

            config = SimulationConfig(
                scenario=SimScenario(scenario),
                llm_model=model,
                num_cavs=4,
                max_steps=150,
                intention_sharing=True,
                render_mode=None,  # No rendering for comparison
                output_dir=output_dir,
            )

            simulator = IntentionSharingSimulator(config)

            try:
                results = await simulator.run(
                    num_episodes=episodes_per_config,
                    collect_metrics=True,
                )

                results_by_model[model][scenario] = results

                if "metrics" in results:
                    metrics = SimulationMetrics(**results["metrics"])
                    all_metrics.append(metrics)

                current_run += episodes_per_config
                logger.info(f"Progress: {current_run}/{total_runs} runs complete")

            except Exception as e:
                logger.error(f"Failed: {model} on {scenario}: {e}")
                results_by_model[model][scenario] = {"error": str(e)}

            finally:
                simulator.close()

    # Generate comparison report
    comparison = compare_metrics(all_metrics)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(output_dir, f"comparison_{timestamp}.json")

    full_results = {
        "timestamp": timestamp,
        "models": models,
        "scenarios": scenarios,
        "episodes_per_config": episodes_per_config,
        "results_by_model": results_by_model,
        "comparison": comparison,
    }

    with open(results_file, "w") as f:
        json.dump(full_results, f, indent=2, default=str)

    logger.info(f"\nResults saved to: {results_file}")

    # Print comparison summary
    print_comparison_summary(comparison, models, scenarios)

    return full_results


def print_comparison_summary(
    comparison: Dict[str, Any],
    models: List[str],
    scenarios: List[str],
):
    """Print a formatted comparison summary"""

    print("\n" + "=" * 70)
    print("                    COMPARISON SUMMARY")
    print("=" * 70)

    if "safety_comparison" in comparison:
        safety = comparison["safety_comparison"]
        print(f"\n🛡️  SAFETY")
        print(f"   Best model: {safety.get('best_safety', 'N/A')}")
        print(f"   Average collisions: {safety.get('avg_collisions', 0):.2f}")

    if "efficiency_comparison" in comparison:
        efficiency = comparison["efficiency_comparison"]
        print(f"\n⚡ EFFICIENCY")
        print(f"   Best model: {efficiency.get('best_efficiency', 'N/A')}")
        print(
            f"   Average throughput: {efficiency.get('avg_throughput', 0):.2f} veh/min"
        )

    if "coordination_comparison" in comparison:
        coord = comparison["coordination_comparison"]
        print(f"\n🤝 COORDINATION (Intention Sharing)")
        print(f"   Best model: {coord.get('best_coordination', 'N/A')}")
        print(f"   Intention match rates: {coord.get('intention_match_rates', [])}")

    if "decision_comparison" in comparison:
        decision = comparison["decision_comparison"]
        print(f"\n⏱️  DECISION SPEED")
        print(f"   Fastest model: {decision.get('fastest_decisions', 'N/A')}")
        print(
            f"   Average decision times (ms): {decision.get('avg_decision_times', [])}"
        )

    print("\n" + "=" * 70)


async def run_ablation_study(
    model: str = "gemini-2.0-flash",
    scenario: str = "highway-merge",
    episodes: int = 5,
    output_dir: str = "./ablation_results",
) -> Dict[str, Any]:
    """
    Run ablation study on intention sharing

    Compares:
    1. With intention sharing
    2. Without intention sharing
    3. With packet loss (simulating unreliable V2V)
    """

    os.makedirs(output_dir, exist_ok=True)

    conditions = [
        {
            "name": "With Intention Sharing",
            "intention_sharing": True,
            "packet_loss": 0.0,
        },
        {
            "name": "Without Intention Sharing",
            "intention_sharing": False,
            "packet_loss": 0.0,
        },
        {"name": "10% Packet Loss", "intention_sharing": True, "packet_loss": 0.1},
        {"name": "30% Packet Loss", "intention_sharing": True, "packet_loss": 0.3},
        {"name": "50% Packet Loss", "intention_sharing": True, "packet_loss": 0.5},
    ]

    logger.info(
        f"""
╔═══════════════════════════════════════════════════════════════╗
║              ABLATION STUDY: INTENTION SHARING               ║
╠═══════════════════════════════════════════════════════════════╣
║ Model: {model:<25}                            ║
║ Scenario: {scenario:<22}                            ║
║ Conditions: {len(conditions):<5} Episodes each: {episodes:<5}              ║
╚═══════════════════════════════════════════════════════════════╝
"""
    )

    results = {}

    for condition in conditions:
        logger.info(f"\n{'='*60}")
        logger.info(f"Condition: {condition['name']}")
        logger.info(f"{'='*60}")

        config = SimulationConfig(
            scenario=SimScenario(scenario),
            llm_model=model,
            num_cavs=4,
            max_steps=150,
            intention_sharing=condition["intention_sharing"],
            packet_loss_rate=condition["packet_loss"],
            render_mode=None,
            output_dir=output_dir,
        )

        simulator = IntentionSharingSimulator(config)

        try:
            run_results = await simulator.run(
                num_episodes=episodes, collect_metrics=True
            )
            results[condition["name"]] = run_results

        except Exception as e:
            logger.error(f"Failed condition {condition['name']}: {e}")
            results[condition["name"]] = {"error": str(e)}

        finally:
            simulator.close()

    # Print ablation summary
    print("\n" + "=" * 70)
    print("                 ABLATION STUDY RESULTS")
    print("=" * 70)
    print(f"{'Condition':<30} {'Collisions':<12} {'Avg Speed':<12} {'Reward':<12}")
    print("-" * 70)

    for name, res in results.items():
        if "error" in res:
            print(f"{name:<30} {'ERROR':<12}")
        elif "metrics" in res:
            m = res["metrics"]
            print(
                f"{name:<30} {m.get('collision_count', 'N/A'):<12} {m.get('avg_speed', 0):<12.1f} {res.get('avg_reward', 0):<12.2f}"
            )

    print("=" * 70)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(output_dir, f"ablation_{timestamp}.json")

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results


async def main():
    parser = argparse.ArgumentParser(
        description="Compare LLM models for AV decision-making"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="compare",
        choices=["compare", "ablation"],
        help="Comparison mode",
    )
    parser.add_argument(
        "--models", nargs="+", default=["gemini-2.0-flash"], help="Models to compare"
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["highway-merge", "intersection"],
        help="Scenarios to test",
    )
    parser.add_argument(
        "--episodes", type=int, default=3, help="Episodes per configuration"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./comparison_results",
        help="Output directory",
    )

    args = parser.parse_args()

    if args.mode == "compare":
        await run_comparison(
            models=args.models,
            scenarios=args.scenarios,
            episodes_per_config=args.episodes,
            output_dir=args.output_dir,
        )
    elif args.mode == "ablation":
        model = args.models[0] if args.models else "gemini-2.0-flash"
        scenario = args.scenarios[0] if args.scenarios else "highway-merge"
        await run_ablation_study(
            model=model,
            scenario=scenario,
            episodes=args.episodes,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    asyncio.run(main())
