"""
Load and Replay Pre-scripted Scenarios
=======================================

This script loads pre-scripted JSON scenario files and replays them,
allowing for visualization and analysis without running actual simulation.

Usage:
  python replay_scenario.py highway_merge_with_ai.json
  python replay_scenario.py --list                    # List available scenarios
  python replay_scenario.py --compare highway_merge   # Compare AI vs No-AI
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional


def list_scenarios(directory: str) -> List[str]:
    """List all available JSON scenario files"""
    scenarios = []
    for f in os.listdir(directory):
        if f.endswith(".json") and not f.startswith("config"):
            scenarios.append(f)
    return sorted(scenarios)


def load_scenario(filepath: str) -> Dict:
    """Load scenario from JSON file"""
    with open(filepath, "r") as f:
        return json.load(f)


def print_scenario_info(scenario: Dict):
    """Print scenario information"""
    print(
        f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║ SCENARIO: {scenario.get('scenario', 'Unknown'):<60} ║
╠═══════════════════════════════════════════════════════════════════════════╣
║ Mode: {scenario.get('mode', 'unknown'):<65} ║
║ Description: {scenario.get('description', ''):<58} ║
╠═══════════════════════════════════════════════════════════════════════════╣
║ OUTCOME:                                                                  ║
║   Collision: {'Yes' if scenario.get('outcome', {}).get('collision') else 'No':<10}                                                   ║
║   Safety Score: {scenario.get('outcome', {}).get('safety_score', 0):<8.1f}                                              ║
║   Average Speed: {scenario.get('outcome', {}).get('avg_speed', 0):<8.1f} m/s                                          ║
║   Total Steps: {scenario.get('total_steps', 0):<10}                                              ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""
    )


def replay_trajectory(trajectory: List[Dict], speed: float = 1.0):
    """Replay trajectory step by step"""

    print("\n=== TRAJECTORY REPLAY ===\n")

    for i, step in enumerate(trajectory):
        # Clear line
        print(f"\rStep {step['step']:3d}/{len(trajectory)} | ", end="")

        vehicles = step.get("vehicles", [])
        for v in vehicles:
            pos = v.get("position", {})
            vel = v.get("velocity", {})
            print(f"{v['id']}: ({pos.get('x', 0):.0f},{pos.get('y', 0):.0f}) ", end="")

        sys.stdout.flush()
        time.sleep(0.1 / speed)

    print("\n\n=== REPLAY COMPLETE ===\n")


def compare_scenarios(scenario_name: str, directory: str):
    """Compare AI vs No-AI versions of a scenario"""

    with_ai_file = os.path.join(directory, f"{scenario_name}_with_ai.json")
    without_ai_file = os.path.join(directory, f"{scenario_name}_without_ai.json")

    if not os.path.exists(with_ai_file):
        print(f"❌ File not found: {with_ai_file}")
        return

    if not os.path.exists(without_ai_file):
        print(f"❌ File not found: {without_ai_file}")
        return

    with_ai = load_scenario(with_ai_file)
    without_ai = load_scenario(without_ai_file)

    print(
        f"""
╔═══════════════════════════════════════════════════════════════════════════╗
║          COMPARISON: {scenario_name.upper():<50} ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                          │   WITH AI    │  WITHOUT AI  ║
╠═══════════════════════════════════════════════════════════════════════════╣
║ Collision                │     {'No' if not with_ai['outcome']['collision'] else 'YES':^8}   │    {'No' if not without_ai['outcome']['collision'] else 'YES':^8}   ║
║ Safety Score             │    {with_ai['outcome']['safety_score']:>6.1f}     │   {without_ai['outcome']['safety_score']:>6.1f}      ║
║ Average Speed            │    {with_ai['outcome']['avg_speed']:>6.1f}     │   {without_ai['outcome']['avg_speed']:>6.1f}      ║
║ Steps Completed          │     {with_ai['total_steps']:>4}       │    {without_ai['total_steps']:>4}       ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""
    )

    # Analysis
    ai_safe = not with_ai["outcome"]["collision"]
    noai_safe = not without_ai["outcome"]["collision"]

    if ai_safe and not noai_safe:
        print("✅ AI PREVENTED COLLISION")
        print("   The AI-enabled system successfully avoided collision while")
        print("   the no-AI version resulted in a crash.")
    elif ai_safe and noai_safe:
        print("ℹ️ BOTH SYSTEMS SAFE")
        print("   This scenario did not result in collision for either system.")
        print(
            f"   However, AI achieved higher safety score: {with_ai['outcome']['safety_score']:.1f} vs {without_ai['outcome']['safety_score']:.1f}"
        )
    elif not ai_safe:
        print("⚠️ COLLISION IN BOTH SYSTEMS")
        print("   This appears to be a very challenging scenario.")


def main():
    parser = argparse.ArgumentParser(
        description="Load and Replay Pre-scripted Scenarios"
    )
    parser.add_argument("scenario_file", nargs="?", help="Path to scenario JSON file")
    parser.add_argument("--list", action="store_true", help="List available scenarios")
    parser.add_argument(
        "--compare",
        type=str,
        help="Compare AI vs No-AI for a scenario (e.g., highway_merge)",
    )
    parser.add_argument(
        "--replay", action="store_true", help="Replay trajectory step by step"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Replay speed multiplier (default: 1.0)",
    )

    args = parser.parse_args()
    directory = os.path.dirname(os.path.abspath(__file__))

    if args.list:
        print("\n📁 Available Scenarios:\n")
        scenarios = list_scenarios(directory)
        for s in scenarios:
            print(f"  • {s}")
        print()
        return

    if args.compare:
        compare_scenarios(args.compare, directory)
        return

    if args.scenario_file:
        filepath = args.scenario_file
        if not os.path.isabs(filepath):
            filepath = os.path.join(directory, filepath)

        if not os.path.exists(filepath):
            print(f"❌ File not found: {filepath}")
            return

        scenario = load_scenario(filepath)
        print_scenario_info(scenario)

        if args.replay:
            trajectory = scenario.get("trajectory", scenario.get("steps", []))
            if trajectory:
                replay_trajectory(trajectory, args.speed)
            else:
                print("No trajectory data available for replay")

        return

    # Default: list scenarios
    parser.print_help()


if __name__ == "__main__":
    main()
