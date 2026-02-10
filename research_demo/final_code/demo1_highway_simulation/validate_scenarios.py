"""
═══════════════════════════════════════════════════════════════════════════════
              SCENARIO VALIDATOR AND GENERATOR
═══════════════════════════════════════════════════════════════════════════════

This script:
1. Regenerates all scenario JSON files with fixed collision logic
2. Validates that WITH AI = No collision, WITHOUT AI = Collision
3. Reports any issues that need to be fixed

Run this BEFORE your presentation to ensure everything works!

Usage:
    python validate_scenarios.py           # Validate existing scenarios
    python validate_scenarios.py --regen   # Regenerate all scenarios
═══════════════════════════════════════════════════════════════════════════════
"""

import asyncio
import json
import os
import sys
from typing import Dict, List, Tuple

# Import the main simulation runner
sys.path.insert(0, os.path.dirname(__file__))
from main import EmergencySimulationRunner, EmergencyScenario


SCENARIOS_DIR = os.path.join(os.path.dirname(__file__), "scenarios")


def validate_scenario_pair(name: str) -> Tuple[bool, str]:
    """
    Validate a scenario pair (with_ai and without_ai).
    Returns (is_valid, message)

    Rules:
    - WITH AI: collision = False (AI prevents crash)
    - WITHOUT AI: collision = True (crash happens without AI)
    """
    with_ai_path = os.path.join(SCENARIOS_DIR, f"{name}_with_ai.json")
    without_ai_path = os.path.join(SCENARIOS_DIR, f"{name}_without_ai.json")

    # Check files exist
    if not os.path.exists(with_ai_path):
        return False, f"❌ Missing: {name}_with_ai.json"
    if not os.path.exists(without_ai_path):
        return False, f"❌ Missing: {name}_without_ai.json"

    # Load and check outcomes
    try:
        with open(with_ai_path, "r") as f:
            with_ai = json.load(f)
        with open(without_ai_path, "r") as f:
            without_ai = json.load(f)
    except json.JSONDecodeError as e:
        return False, f"❌ JSON error: {e}"

    ai_collision = with_ai.get("outcome", {}).get("collision", None)
    no_ai_collision = without_ai.get("outcome", {}).get("collision", None)

    # Validate outcomes
    issues = []

    if ai_collision is None:
        issues.append("WITH AI: Missing collision outcome")
    elif ai_collision:
        issues.append("WITH AI: COLLISION OCCURRED (should be False)")

    if no_ai_collision is None:
        issues.append("WITHOUT AI: Missing collision outcome")
    elif not no_ai_collision:
        issues.append("WITHOUT AI: NO COLLISION (should be True)")

    if issues:
        return False, f"❌ {name}: " + "; ".join(issues)

    return True, f"✅ {name}: AI prevents collision, No-AI causes collision"


def validate_all_scenarios() -> Dict:
    """Validate all scenario pairs"""
    print("\n" + "=" * 70)
    print("  VALIDATING ALL SCENARIOS")
    print("=" * 70 + "\n")

    # Get all scenario base names
    scenarios = set()
    if os.path.exists(SCENARIOS_DIR):
        for f in os.listdir(SCENARIOS_DIR):
            if f.endswith("_with_ai.json"):
                scenarios.add(f.replace("_with_ai.json", ""))

    if not scenarios:
        print("❌ No scenarios found in scenarios/ folder")
        print("   Run: python validate_scenarios.py --regen")
        return {"valid": 0, "invalid": 0, "results": []}

    results = {"valid": 0, "invalid": 0, "results": []}

    for name in sorted(scenarios):
        is_valid, message = validate_scenario_pair(name)
        print(message)
        results["results"].append({"name": name, "valid": is_valid, "message": message})
        if is_valid:
            results["valid"] += 1
        else:
            results["invalid"] += 1

    print("\n" + "-" * 70)
    print(f"  TOTAL: {results['valid']} valid, {results['invalid']} invalid")
    print("-" * 70)

    if results["invalid"] == 0:
        print("\n✅ ALL SCENARIOS VALID! Ready for presentation.")
    else:
        print("\n⚠️ SOME SCENARIOS INVALID! Run --regen to fix.")

    return results


async def regenerate_all_scenarios():
    """Regenerate all scenario JSON files"""
    print("\n" + "=" * 70)
    print("  REGENERATING ALL SCENARIOS")
    print("=" * 70 + "\n")

    # Create scenarios directory if needed
    os.makedirs(SCENARIOS_DIR, exist_ok=True)

    runner = EmergencySimulationRunner(render=False)

    # Run all scenarios
    await runner.run_all_scenarios(export=True)

    print("\n✅ All scenarios regenerated!")
    print(f"   Files saved to: {SCENARIOS_DIR}")


def show_comparison_table():
    """Show a detailed comparison table of all scenarios"""
    print("\n" + "=" * 80)
    print("  SCENARIO COMPARISON TABLE")
    print("=" * 80)

    scenarios = set()
    if os.path.exists(SCENARIOS_DIR):
        for f in os.listdir(SCENARIOS_DIR):
            if f.endswith("_with_ai.json"):
                scenarios.add(f.replace("_with_ai.json", ""))

    if not scenarios:
        print("❌ No scenarios found")
        return

    print(
        f"""
┌─────────────────────────┬──────────────┬──────────────────┬───────────────┬───────────────┐
│ Scenario                │  WITH AI     │   WITHOUT AI     │  AI Safety    │  No-AI Safety │
├─────────────────────────┼──────────────┼──────────────────┼───────────────┼───────────────┤"""
    )

    for name in sorted(scenarios):
        try:
            with open(os.path.join(SCENARIOS_DIR, f"{name}_with_ai.json")) as f:
                with_ai = json.load(f)
            with open(os.path.join(SCENARIOS_DIR, f"{name}_without_ai.json")) as f:
                without_ai = json.load(f)

            ai_collision = "❌ Crash" if with_ai["outcome"]["collision"] else "✅ Safe"
            no_ai_collision = (
                "❌ Crash" if without_ai["outcome"]["collision"] else "✅ Safe"
            )
            ai_safety = with_ai["outcome"]["safety_score"]
            no_ai_safety = without_ai["outcome"]["safety_score"]

            display_name = name.replace("_", " ").title()[:23]
            print(
                f"│ {display_name:<23} │ {ai_collision:<12} │ {no_ai_collision:<16} │ {ai_safety:>11.0f}  │ {no_ai_safety:>11.0f}  │"
            )

        except Exception as e:
            print(
                f"│ {name:<23} │ ERROR        │ ERROR            │             │             │"
            )

    print(
        "└─────────────────────────┴──────────────┴──────────────────┴───────────────┴───────────────┘"
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Validate and regenerate scenarios")
    parser.add_argument("--regen", action="store_true", help="Regenerate all scenarios")
    parser.add_argument("--table", action="store_true", help="Show comparison table")
    args = parser.parse_args()

    print(
        """
╔═══════════════════════════════════════════════════════════════════════════════╗
║                    SCENARIO VALIDATOR & GENERATOR                             ║
║                                                                               ║
║   Ensures all scenarios work correctly for your presentation:                 ║
║   • WITH AI = No collision (AI prevents crash)                                ║
║   • WITHOUT AI = Collision (crash without AI assistance)                      ║
╚═══════════════════════════════════════════════════════════════════════════════╝
    """
    )

    if args.regen:
        asyncio.run(regenerate_all_scenarios())
        print("\n" + "=" * 70)
        print("  VALIDATING REGENERATED SCENARIOS")
        print("=" * 70)

    results = validate_all_scenarios()

    if args.table or True:  # Always show table
        show_comparison_table()

    # Return exit code based on validation
    sys.exit(0 if results["invalid"] == 0 else 1)


if __name__ == "__main__":
    main()
