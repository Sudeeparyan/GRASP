"""
Main execution script for AI Model Comparison Research
Runs comprehensive tests and generates all reports
"""

import asyncio
import os
import sys
from datetime import datetime

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import AIModel, TEST_SCENARIOS, STATISTICAL_CONFIG
from model_tester import run_comprehensive_test, AIModelTester
from analysis_report import (
    StatisticalAnalyzer,
    generate_comparison_table,
    generate_latex_table,
    generate_csv_report,
    generate_visualizations,
    create_sample_statistics,
)


def check_api_keys():
    """Check which API keys are available"""
    available = {}
    available["openai"] = bool(os.getenv("OPENAI_API_KEY"))
    available["anthropic"] = bool(os.getenv("ANTHROPIC_API_KEY"))
    available["google"] = bool(os.getenv("GOOGLE_API_KEY"))
    available["deepseek"] = bool(os.getenv("DEEPSEEK_API_KEY"))
    return available


def get_available_models(api_status: dict) -> list:
    """Get list of available models based on API keys - Updated December 2025"""
    models = []

    if api_status["openai"]:
        models.extend(
            [
                AIModel.GPT5_2,
                AIModel.GPT5_MINI,
            ]
        )

    if api_status["anthropic"]:
        models.extend(
            [
                AIModel.CLAUDE_4_5_OPUS,
                AIModel.CLAUDE_4_5_SONNET,
            ]
        )

    if api_status["google"]:
        models.extend(
            [
                AIModel.GEMINI_3_PRO,
                AIModel.GEMINI_3_FLASH,
            ]
        )

    if api_status.get("deepseek"):
        models.append(AIModel.DEEPSEEK_REASONING)

    return models


async def run_full_comparison(models: list, scenarios: list, runs: int = 30):
    """Run full comparison and generate all reports"""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print("AI MODEL COMPARISON FOR AUTONOMOUS VEHICLE DECISION-MAKING")
    print("Research: Intention Sharing and Accident Avoidance")
    print(f"{'='*70}")
    print(f"\nTimestamp: {datetime.now().isoformat()}")
    print(f"Output Directory: {output_dir}")
    print(f"Models to test: {len(models)}")
    print(f"Scenarios: {len(scenarios)}")
    print(f"Runs per scenario: {runs}")
    print(f"Total API calls: {len(models) * len(scenarios) * runs}")

    # Run tests
    print(f"\n{'='*70}")
    print("PHASE 1: RUNNING TESTS")
    print(f"{'='*70}")

    results = await run_comprehensive_test(models, scenarios, runs)

    # Analyze results
    print(f"\n{'='*70}")
    print("PHASE 2: ANALYZING RESULTS")
    print(f"{'='*70}")

    analyzer = StatisticalAnalyzer(results)
    stats = analyzer.analyze_all()

    # Generate reports
    print(f"\n{'='*70}")
    print("PHASE 3: GENERATING REPORTS")
    print(f"{'='*70}")

    # Text table
    table = generate_comparison_table(stats)
    with open(f"{output_dir}/comparison_table.txt", "w") as f:
        f.write(table)
    print(f"✓ Generated: {output_dir}/comparison_table.txt")

    # LaTeX tables
    latex = generate_latex_table(stats)
    with open(f"{output_dir}/comparison_tables.tex", "w") as f:
        f.write(latex)
    print(f"✓ Generated: {output_dir}/comparison_tables.tex")

    # CSV report
    generate_csv_report(stats, f"{output_dir}/model_comparison.csv")
    print(f"✓ Generated: {output_dir}/model_comparison.csv")

    # Visualizations
    generate_visualizations(stats, output_dir)
    print(f"✓ Generated visualizations in {output_dir}/")

    # Print summary table
    print(f"\n{'='*70}")
    print("SUMMARY RESULTS")
    print(f"{'='*70}")
    print(table)

    return stats, output_dir


def run_demo_mode():
    """Run with sample data for demonstration"""
    print("\n" + "=" * 70)
    print("DEMO MODE - Using Sample Statistics")
    print("(Set API keys to run actual tests)")
    print("=" * 70)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"demo_results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    # Use sample statistics
    stats = create_sample_statistics()

    # Generate all reports
    table = generate_comparison_table(stats)
    print(table)

    with open(f"{output_dir}/comparison_table.txt", "w") as f:
        f.write(table)

    latex = generate_latex_table(stats)
    with open(f"{output_dir}/comparison_tables.tex", "w") as f:
        f.write(latex)

    generate_csv_report(stats, f"{output_dir}/model_comparison.csv")
    generate_visualizations(stats, output_dir)

    print(f"\nDemo reports saved to: {output_dir}/")
    return stats, output_dir


def main():
    """Main entry point"""
    print("\n" + "=" * 70)
    print("AUTONOMOUS VEHICLE AI MODEL COMPARISON FRAMEWORK")
    print("For Research Paper: Intention Sharing & Accident Avoidance")
    print("=" * 70)

    # Check API availability
    api_status = check_api_keys()
    print("\nAPI Key Status:")
    print(f"  OpenAI:    {'✓ Available' if api_status['openai'] else '✗ Not set'}")
    print(f"  Anthropic: {'✓ Available' if api_status['anthropic'] else '✗ Not set'}")
    print(f"  Google:    {'✓ Available' if api_status['google'] else '✗ Not set'}")

    available_models = get_available_models(api_status)

    if not available_models:
        print("\nNo API keys found. Running in DEMO mode with sample data...")
        run_demo_mode()
    else:
        print(f"\nAvailable models: {len(available_models)}")
        for model in available_models:
            print(f"  - {model.value}")

        # Ask user for confirmation
        response = input("\nRun full comparison? (y/n/demo): ").strip().lower()

        if response == "y":
            runs = int(input("Number of runs per scenario (default 30): ") or "30")
            asyncio.run(run_full_comparison(available_models, TEST_SCENARIOS, runs))
        elif response == "demo":
            run_demo_mode()
        else:
            print("Exiting...")


if __name__ == "__main__":
    main()
