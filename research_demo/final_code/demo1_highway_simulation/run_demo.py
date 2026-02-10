"""
Highway Simulation Demo Runner
==============================

Simple entry point to run the AI collision avoidance demo.

Usage:
    python run_demo.py
"""

import asyncio
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import (
    EmergencySimulationRunner,
    EmergencyScenario,
)


def print_banner():
    print(
        """
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║   🚗  AI COLLISION AVOIDANCE DEMO  🚗                                     ║
║                                                                           ║
║   Demonstrating Intention Sharing for Autonomous Vehicles                 ║
║                                                                           ║
║   Research Paper: "Leveraging LLMs for Intention-Aware                    ║
║                    Collision Avoidance in Autonomous Vehicles"            ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
    """
    )


def print_menu():
    print(
        """
┌─────────────────────────────────────────────────────────────────────────────┐
│                        SELECT DEMO SCENARIO                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  [1] 🚗 Highway Merge - Vehicle merging onto highway                        │
│  [2] 🚙 Highway Overtake - Overtaking slow vehicle                          │
│  [3] ✚ Intersection (2 cars) - Cross-traffic at crossroad                   │
│  [4] ⊥ T-Junction - Merging at T-junction                                   │
│  [5] 🚶 Jaywalker - Pedestrian crossing road                                │
│  [6] 🔄 Run ALL Scenarios                                                   │
│  [7] 📊 Compare Results (from JSON files)                                   │
│  [0] Exit                                                                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
    """
    )


async def main():
    print_banner()

    scenario_map = {
        "1": EmergencyScenario.HIGHWAY_MERGE,
        "2": EmergencyScenario.HIGHWAY_OVERTAKE,
        "3": EmergencyScenario.INTERSECTION,
        "4": EmergencyScenario.T_JUNCTION,
        "5": EmergencyScenario.JAYWALKER,
    }

    runner = EmergencySimulationRunner(render=True)
    scenarios_dir = os.path.join(os.path.dirname(__file__), "scenarios")

    while True:
        print_menu()
        choice = input("Enter your choice: ").strip()

        if choice == "0":
            print("\n👋 Goodbye!\n")
            break

        elif choice == "6":
            print("\n🚀 Running ALL scenarios...\n")
            await runner.run_all_scenarios(export=True)

            # Move generated files to scenarios folder
            for f in os.listdir(os.path.dirname(__file__)):
                if f.endswith(".json") and ("_with_ai" in f or "_without_ai" in f):
                    src = os.path.join(os.path.dirname(__file__), f)
                    dst = os.path.join(scenarios_dir, f)
                    if os.path.exists(src):
                        import shutil

                        shutil.move(src, dst)

            print("\n✅ All scenarios completed! Results saved to scenarios/ folder.")
            input("\nPress Enter to continue...")

        elif choice == "7":
            print("\n📊 Comparing scenarios from JSON files...\n")
            from replay_scenario import compare_scenarios, list_scenarios

            scenarios = list_scenarios(scenarios_dir)
            base_names = set()
            for s in scenarios:
                if "_with_ai.json" in s:
                    base_names.add(s.replace("_with_ai.json", ""))
                elif "_without_ai.json" in s:
                    base_names.add(s.replace("_without_ai.json", ""))

            print("Available comparisons:")
            for name in sorted(base_names):
                print(f"  • {name}")

            scenario_name = input("\nEnter scenario name (or 'all'): ").strip()

            if scenario_name == "all":
                for name in sorted(base_names):
                    try:
                        compare_scenarios(name, scenarios_dir)
                    except Exception as e:
                        print(f"⚠️ Could not compare {name}: {e}")
            elif scenario_name in base_names:
                compare_scenarios(scenario_name, scenarios_dir)
            else:
                print(f"❌ Unknown scenario: {scenario_name}")

            input("\nPress Enter to continue...")

        elif choice in scenario_map:
            scenario = scenario_map[choice]
            print(f"\n🚀 Running {scenario.value} scenario...\n")
            print("━" * 70)
            print("  WITH AI (Intention Sharing) vs WITHOUT AI (Distracted Driver)")
            print("━" * 70)

            await runner.run_comparison(scenario, export=True)

            # Move generated files
            for f in os.listdir(os.path.dirname(__file__)):
                if f.endswith(".json") and scenario.value in f:
                    src = os.path.join(os.path.dirname(__file__), f)
                    dst = os.path.join(scenarios_dir, f)
                    if os.path.exists(src):
                        import shutil

                        shutil.move(src, dst)

            input("\nPress Enter to continue...")

        else:
            print("❌ Invalid choice. Please try again.")


if __name__ == "__main__":
    asyncio.run(main())
