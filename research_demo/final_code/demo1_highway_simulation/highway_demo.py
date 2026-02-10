"""
Integrated Highway Simulation Demo
==================================

This is the main entry point for the emergency highway simulation.
It provides a unified interface for:
1. Running live simulations (scripted AI)
2. Replaying pre-generated scenarios
3. Comparing AI vs No-AI performance
4. Generating new scenario files

Usage:
  python highway_demo.py                      # Interactive menu
  python highway_demo.py --run merge          # Run merge scenario
  python highway_demo.py --compare all        # Compare all scenarios
  python highway_demo.py --generate           # Generate all scenarios
"""

import asyncio
import argparse
import os
import sys
import json
from typing import Dict, Optional

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import our modules
from run_highway_emergency import (
    EmergencySimulationRunner,
    EmergencyScenario,
    ScriptedAIAgent,
    DistractedDriverAgent,
)
from replay_scenario import (
    load_scenario,
    print_scenario_info,
    compare_scenarios,
    list_scenarios,
)


def print_banner():
    """Print welcome banner"""
    print(
        """
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║        🚗  EMERGENCY HIGHWAY SIMULATION DEMO  🚗                          ║
║                                                                           ║
║   Scripted AI Collision Avoidance - No API Keys Required                  ║
║                                                                           ║
║   Based on Research:                                                      ║
║   • ISDT (Intention-Sharing & Decentralized Traffic)                      ║
║   • Q-FAIR-MIX (Fairness-Aware Reinforcement Learning)                    ║
║   • MAPPO (Multi-Agent Proximal Policy Optimization)                      ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""
    )


def print_menu():
    """Print interactive menu"""
    print(
        """
┌─────────────────────────────────────────────────────────────────────────────┐
│                           AVAILABLE OPTIONS                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  [1] Run ALL Scenarios (AI vs No-AI comparison)                             │
│                                                                             │
│  [2] Run Single Scenario:                                                   │
│      • merge      - Highway merge scenario                                  │
│      • overtake   - Overtaking slow vehicle                                 │
│      • intersection - 2-car intersection                                    │
│      • intersection4 - 4-car intersection                                   │
│      • tjunction  - T-junction merge                                        │
│      • jaywalker  - Pedestrian crossing                                     │
│      • human      - AI vs human driver                                      │
│                                                                             │
│  [3] View/Compare Existing Results                                          │
│                                                                             │
│  [4] List Available Scenarios                                               │
│                                                                             │
│  [5] Exit                                                                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
"""
    )


async def interactive_menu():
    """Run interactive menu"""
    directory = os.path.dirname(os.path.abspath(__file__))
    runner = EmergencySimulationRunner(render=True)

    while True:
        print_menu()
        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == "1":
            print("\n🚀 Running ALL scenarios...\n")
            await runner.run_all_scenarios(export=True)
            input("\nPress Enter to continue...")

        elif choice == "2":
            print(
                "\nAvailable scenarios: merge, overtake, intersection, intersection4, tjunction, jaywalker, human"
            )
            scenario_name = input("Enter scenario name: ").strip().lower()

            scenario_map = {
                "merge": EmergencyScenario.HIGHWAY_MERGE,
                "overtake": EmergencyScenario.HIGHWAY_OVERTAKE,
                "intersection": EmergencyScenario.INTERSECTION,
                "intersection4": EmergencyScenario.INTERSECTION_4_CARS,
                "tjunction": EmergencyScenario.T_JUNCTION,
                "jaywalker": EmergencyScenario.JAYWALKER,
                "human": EmergencyScenario.HUMAN_DRIVER,
            }

            if scenario_name in scenario_map:
                scenario = scenario_map[scenario_name]
                print(f"\n🚀 Running {scenario_name} scenario...\n")
                await runner.run_comparison(scenario, export=True)
            else:
                print(f"❌ Unknown scenario: {scenario_name}")

            input("\nPress Enter to continue...")

        elif choice == "3":
            print("\n📁 Available results:")
            scenarios = list_scenarios(directory)

            # Group by base name
            base_names = set()
            for s in scenarios:
                if "_with_ai.json" in s:
                    base_names.add(s.replace("_with_ai.json", ""))
                elif "_without_ai.json" in s:
                    base_names.add(s.replace("_without_ai.json", ""))

            for name in sorted(base_names):
                print(f"  • {name}")

            scenario_name = input(
                "\nEnter scenario name to compare (or 'back'): "
            ).strip()
            if scenario_name != "back" and scenario_name in base_names:
                compare_scenarios(scenario_name, directory)

            input("\nPress Enter to continue...")

        elif choice == "4":
            print("\n📁 Available JSON files:\n")
            scenarios = list_scenarios(directory)
            for s in scenarios:
                print(f"  • {s}")
            input("\nPress Enter to continue...")

        elif choice == "5":
            print("\n👋 Goodbye!\n")
            break

        else:
            print("❌ Invalid choice. Please enter 1-5.")


async def main():
    parser = argparse.ArgumentParser(description="Integrated Highway Simulation Demo")
    parser.add_argument(
        "--run",
        type=str,
        help="Run a specific scenario (merge, overtake, intersection, intersection4, tjunction, jaywalker, human, all)",
    )
    parser.add_argument(
        "--compare", type=str, help="Compare AI vs No-AI for scenario (or 'all')"
    )
    parser.add_argument(
        "--generate", action="store_true", help="Generate all scenario files"
    )
    parser.add_argument("--view", type=str, help="View a specific JSON file")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive menu (default if no args)",
    )

    args = parser.parse_args()

    print_banner()

    directory = os.path.dirname(os.path.abspath(__file__))
    runner = EmergencySimulationRunner(render=True)

    scenario_map = {
        "merge": EmergencyScenario.HIGHWAY_MERGE,
        "overtake": EmergencyScenario.HIGHWAY_OVERTAKE,
        "intersection": EmergencyScenario.INTERSECTION,
        "intersection4": EmergencyScenario.INTERSECTION_4_CARS,
        "tjunction": EmergencyScenario.T_JUNCTION,
        "jaywalker": EmergencyScenario.JAYWALKER,
        "human": EmergencyScenario.HUMAN_DRIVER,
    }

    if args.run:
        if args.run.lower() == "all":
            await runner.run_all_scenarios(export=True)
        elif args.run.lower() in scenario_map:
            scenario = scenario_map[args.run.lower()]
            await runner.run_comparison(scenario, export=True)
        else:
            print(f"❌ Unknown scenario: {args.run}")
        return

    if args.compare:
        if args.compare.lower() == "all":
            # Compare all available
            for name in scenario_map.keys():
                try:
                    compare_scenarios(name, directory)
                except Exception as e:
                    print(f"⚠️ Could not compare {name}: {e}")
        else:
            compare_scenarios(args.compare, directory)
        return

    if args.generate:
        print("🔧 Generating all scenario files...\n")
        await runner.run_all_scenarios(export=True)
        print("\n✅ All scenarios generated!")
        return

    if args.view:
        filepath = args.view
        if not os.path.isabs(filepath):
            filepath = os.path.join(directory, filepath)

        if os.path.exists(filepath):
            scenario = load_scenario(filepath)
            print_scenario_info(scenario)
        else:
            print(f"❌ File not found: {filepath}")
        return

    # Default: interactive menu
    await interactive_menu()


if __name__ == "__main__":
    asyncio.run(main())
