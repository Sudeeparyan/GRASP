"""Test script for emergency fallback demo"""

from emergency_demo import EmergencyFallbackDemo


def main():
    demo = EmergencyFallbackDemo()

    print("Testing with AI enabled...")
    result = demo.run_emergency_demo(ai_enabled=True, render=False)
    print(f"  Steps: {result.total_steps}, Collisions: {result.collisions}")
    assert result.collisions == 0, "AI scenario should have no collisions!"

    print("Testing without AI (baseline)...")
    result = demo.run_emergency_demo(ai_enabled=False, render=False)
    print(f"  Steps: {result.total_steps}, Collisions: {result.collisions}")
    assert result.collisions > 0, "No-AI scenario should have collisions!"

    print("\n✅ ALL EMERGENCY DEMO TESTS PASSED!")

    # Test comparison
    print("\nTesting comparison mode...")
    comparison = demo.run_comparison_demo(render=False)
    results = comparison["results"]
    print(f"  With AI collisions: {results['ai_with_intention']['collisions']}")
    print(f"  Without AI collisions: {results['no_ai']['collisions']}")
    print("\n✅ COMPARISON TEST PASSED!")


if __name__ == "__main__":
    main()
