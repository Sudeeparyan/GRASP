"""
Quick Demo - HighwayEnv with LLM Intention Sharing
Run this to see the simulation in action
"""

import asyncio
import sys
import os

# Add paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


async def quick_demo():
    """Run a quick demonstration"""

    print(
        """
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║         🚗 HIGHWAY SIMULATION WITH LLM INTENTION SHARING 🚗       ║
║                                                                   ║
║  This demo shows Connected Autonomous Vehicles (CAVs) using       ║
║  LLM-based decision making with V2V intention broadcasting.       ║
║                                                                   ║
║  Features:                                                        ║
║  • Real-time HighwayEnv simulation                               ║
║  • LLM (Gemini) makes driving decisions                          ║
║  • CAVs share intentions via V2V communication                   ║
║  • Coordinated lane changes and merging                          ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
"""
    )

    # Check for API key
    from dotenv import load_dotenv

    backend_env = os.path.join(os.path.dirname(__file__), "..", "backend", ".env")
    if os.path.exists(backend_env):
        load_dotenv(backend_env)

    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  WARNING: GOOGLE_API_KEY not found!")
        print("   Set it in research_demo/backend/.env file")
        print("   Example: GOOGLE_API_KEY=your_api_key_here")
        print()

    from config import SimulationConfig, SimScenario
    from run_simulation import IntentionSharingSimulator

    # Configuration for demo
    config = SimulationConfig(
        scenario=SimScenario.HIGHWAY_MERGE,
        llm_model="gemini-2.0-flash",
        num_cavs=4,
        max_steps=100,  # Shorter for demo
        intention_sharing=True,
        packet_loss_rate=0.0,
        render_mode="human",  # Show visualization
        seed=42,
        output_dir="./demo_outputs",
    )

    print("🚀 Starting simulation...")
    print(f"   Scenario: {config.scenario.value}")
    print(f"   Model: {config.llm_model}")
    print(f"   CAVs: {config.num_cavs}")
    print(f"   Intention Sharing: {'ON' if config.intention_sharing else 'OFF'}")
    print()
    print("👀 Watch the pygame window for the simulation!")
    print("   Press Ctrl+C to stop")
    print()

    simulator = IntentionSharingSimulator(config)

    try:
        results = await simulator.run(num_episodes=1, collect_metrics=True)

        print("\n" + "=" * 60)
        print("✅ DEMO COMPLETE!")
        print("=" * 60)
        print(f"   Steps completed: {results['avg_steps']:.0f}")
        print(f"   Total reward: {results['avg_reward']:.2f}")

        if "metrics" in results:
            m = results["metrics"]
            print(f"   Collisions: {m.get('collision_count', 0)}")
            print(f"   Avg Speed: {m.get('avg_speed', 0):.1f} m/s")

    except KeyboardInterrupt:
        print("\n⏹️  Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
    finally:
        simulator.close()


def check_dependencies():
    """Check if required packages are installed"""

    missing = []

    try:
        import highway_env
    except ImportError:
        missing.append("highway-env")

    try:
        import gymnasium
    except ImportError:
        missing.append("gymnasium")

    try:
        import pygame
    except ImportError:
        missing.append("pygame")

    try:
        import google.generativeai
    except ImportError:
        missing.append("google-generativeai")

    if missing:
        print("❌ Missing dependencies:")
        for pkg in missing:
            print(f"   - {pkg}")
        print()
        print("Install with:")
        print(f"   pip install {' '.join(missing)}")
        print()
        print("Or install all requirements:")
        print("   pip install -r requirements.txt")
        return False

    return True


if __name__ == "__main__":
    print("\n🔍 Checking dependencies...\n")

    if not check_dependencies():
        sys.exit(1)

    print("✅ All dependencies found!\n")
    asyncio.run(quick_demo())
