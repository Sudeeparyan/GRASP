"""
GRASP Demo — Main Entry Point
Runs all 8 scenarios in the highway-env simulator with the GRASP pipeline.

Usage:
    python demo.py                    # Run full demo (all scenarios + figures)
    python demo.py --mode interactive # Interactive mode with Pygame window
    python demo.py --mode batch       # Batch mode (no display, generate figures)
    python demo.py --scenario 4       # Run a specific scenario only
"""

import sys
import os
import io
import argparse
import time
import numpy as np
import warnings

# Suppress gymnasium deprecation warnings (these are harmless but cause
# PowerShell to treat stderr output as an error exit code)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Ensure the python directory is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SCENARIOS, MODELS, OUTPUT_DIR, KEY_STATS, INTENTION_SHARING
from environments import make_env, get_scenario_info, get_vehicle_states
from grasp_agent import GRASPAgent
from knowledge_base import KnowledgeBase
from metrics import MetricsCollector
from visualizations import generate_all_figures


def print_banner():
    """Print the GRASP demo banner."""
    print("\n" + "=" * 70)
    print("   _____ _____            _____ _____  ")
    print("  / ____|  __ \\     /\\   / ____|  __ \\ ")
    print(" | |  __| |__) |   /  \\ | (___ | |__) |")
    print(" | | |_ |  _  /   / /\\ \\ \\___ \\|  ___/ ")
    print(" | |__| | | \\ \\  / ____ \\____) | |     ")
    print("  \\_____|_|  \\_\\/_/    \\_\\_____/|_|     ")
    print("")
    print("  RAG-Enhanced Multi-LLM Architecture for")
    print("  Intention-Aware Autonomous Vehicle Decision-Making")
    print("")
    print("  Simulation Environment: highway-env (Farama Foundation)")
    print("  Authors: Sudeep Aryan Gaddameedi, Mohit Garg, Eric Gyamfi")
    print("  Institution: School of Computing, NCI Dublin")
    print("=" * 70)
    print(f"\n  Key Results from Paper:")
    print(f"    Models Evaluated:        {KEY_STATS['models_evaluated']}")
    print(f"    Scenarios Tested:        {KEY_STATS['scenarios_tested']}")
    print(f"    Total Trials:            {KEY_STATS['total_trials']}")
    print(f"    Collision Reduction:     {KEY_STATS['collision_reduction']}%")
    print(f"    Best Weighted Score:     {KEY_STATS['best_weighted_score']}")
    print(f"    Regulatory Compliance:   {KEY_STATS['regulatory_compliance']}%")
    print()


def run_scenario(scenario_id, render_mode="rgb_array", max_steps=None, verbose=True, a2a_enabled=True,
                 seed=None, step_delay=0.0):
    """
    Run a single scenario in highway-env with the GRASP agent.
    """
    scenario = get_scenario_info(scenario_id)
    if scenario is None:
        print(f"  [ERROR] Unknown scenario ID: {scenario_id}")
        return None

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"  SCENARIO {scenario_id}: {scenario['name'].upper()}")
        print(f"{'=' * 70}")
        print(f"  Complexity:   {scenario['complexity']}")
        print(f"  Vehicles:     {scenario['vehicles']}")
        print(f"  Environment:  {scenario['env']}")
        print(f"  Description:  {scenario['description']}")
        print(f"{'─' * 70}")

    # Create environment
    try:
        env = make_env(scenario_id, render_mode=render_mode)
    except Exception as e:
        print(f"  [ERROR] Failed to create environment: {e}")
        return None

    # Create GRASP agent with full pipeline
    agent = GRASPAgent(scenario_id, rag_enabled=True, a2a_enabled=a2a_enabled, mcp_enabled=True)

    # ── Show RAG Retrieval ──
    if verbose:
        print(f"\n  [STEP 1] Initializing GRASP Pipeline...")
        print(f"  {'─' * 50}")

        kb = KnowledgeBase()
        retrieval = kb.retrieve(scenario_id)
        print(f"\n  [STEP 2] RAG Knowledge Retrieval")
        print(f"  Pipeline: Query -> Hybrid Search -> Cross-Encoder Re-rank")
        print(f"  Latency:  {retrieval['simulated_latency_ms']}ms")
        print(f"  Results:  {len(retrieval['results'])} regulations retrieved:")
        for r in retrieval["results"]:
            print(f"    [{r['id']}] {r['title']}")
            print(f"           Similarity: {r['similarity']:.2f} | Type: {r['type']}")
            print(f"           Source: {r['source']}")
            content_preview = r['content'][:80] + "..." if len(r['content']) > 80 else r['content']
            print(f"           Content: {content_preview}")
        print()

        rec = kb.get_action_recommendation(scenario_id)
        print(f"  [STEP 3] RAG Decision Recommendation")
        print(f"    Action:  {rec['action']}")
        print(f"    Reason:  {rec['reason']}")
        print(f"  {'─' * 50}")

    # Reset environment (seed ensures reproducible vehicle spawn positions)
    obs, info = env.reset(seed=seed)

    total_reward = 0.0
    step = 0
    crashed = False
    frames = []
    all_actions = []

    if verbose:
        print(f"\n  [STEP 4] Starting Highway-Env Simulation...")
        print(f"  {'─' * 50}")
        print(f"  {'Step':>5}  {'Action':<14} {'Conf':>6}  {'Nearest':>8}  {'Vehicles':>8}  {'Reward':>8}  {'Status'}")
        print(f"  {'─' * 75}")

    done = False
    truncated = False
    step_limit = max_steps if max_steps else 500

    while not (done or truncated) and step < step_limit:
        # GRASP pipeline decision
        action, pipeline_info = agent.decide(obs, env)

        # Step the environment
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        step += 1

        # Check crash
        try:
            if env.unwrapped.vehicle.crashed:
                crashed = True
        except Exception:
            pass

        # Capture frame for recording
        if render_mode == "rgb_array":
            try:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            except Exception:
                pass

        # Track actions
        decision = pipeline_info["decision"]
        all_actions.append(decision["action_name"])

        # Print step details
        if verbose:
            status = "CRASH!" if crashed else "OK"
            nearest = decision.get("nearest_distance", float("inf"))
            nearest_str = f"{nearest:.1f}m" if nearest < 999 else "clear"
            # Extract vehicle count from the perception step result
            try:
                perc_result = pipeline_info["steps"][0]["result"] if pipeline_info["steps"] else ""
                # Result format: "Detected N vehicles"
                n_vehicles = perc_result.split()[1] if len(perc_result.split()) >= 2 else "?"
            except (IndexError, AttributeError):
                n_vehicles = "?"

            # Print every step for first 10, then every 5th, then every 10th
            show = (step <= 10) or (step <= 50 and step % 5 == 0) or (step % 10 == 0) or crashed or done

            if show:
                print(f"  {step:>5}  {decision['action_name']:<14} {decision['confidence']:>5.2f}  "
                      f"{nearest_str:>8}  {str(n_vehicles):>8}  "
                      f"{reward:>+7.2f}  {status}")

                # Show full pipeline details for first 3 steps
                if step <= 3:
                    for s in pipeline_info["steps"]:
                        print(f"         {s['icon']} {s['name']:<35} {s['result']}")

                    # Show A2A message for first 2 steps
                    if step <= 2 and pipeline_info.get("a2a_messages"):
                        msg = pipeline_info["a2a_messages"][0]
                        if msg.get("shared"):
                            print(f"\n         A2A Broadcast:")
                            print(f"           From: {msg.get('from')} -> To: {msg.get('to')}")
                            print(f"           Action: {msg.get('action')} | Confidence: {msg.get('confidence', 0):.2f}")
                            for cot in msg.get("chain_of_thought", []):
                                print(f"           CoT: {cot}")
                            print()

        if step_delay > 0:
            time.sleep(step_delay)

        if crashed:
            break

    # ── Final Summary ──
    if verbose:
        print(f"  {'─' * 75}")
        print()

        # Action distribution
        from collections import Counter
        action_counts = Counter(all_actions)
        print(f"  [STEP 5] Simulation Complete")
        print(f"  {'─' * 50}")
        status_icon = "COLLISION DETECTED" if crashed else "SAFE - No Collisions"
        print(f"  Result:          {status_icon}")
        print(f"  Total Steps:     {step}")
        print(f"  Total Reward:    {total_reward:+.2f}")

        summary = agent.get_metrics_summary()
        print(f"  Avg Latency:     {summary.get('avg_latency_ms', 0):.1f}ms")
        print(f"  A2A Messages:    {summary.get('a2a_messages_sent', 0)}")
        print(f"  RAG Enabled:     {summary.get('rag_enabled', False)}")
        print(f"  A2A Enabled:     {summary.get('a2a_enabled', False)}")
        print(f"  MCP Enabled:     {summary.get('mcp_enabled', False)}")

        print(f"\n  Action Distribution:")
        for act, count in action_counts.most_common():
            pct = count / len(all_actions) * 100
            bar = "#" * int(pct / 2)
            print(f"    {act:<14} {count:>4} ({pct:>5.1f}%)  {bar}")

    # Save frames as GIF
    gif_path = None
    if frames and len(frames) > 2:
        try:
            from PIL import Image
            gif_dir = os.path.join(OUTPUT_DIR, "scenario_recordings")
            os.makedirs(gif_dir, exist_ok=True)
            gif_name = f"scenario_{scenario_id}_{scenario['name'].replace(' ', '_').lower()}.gif"
            gif_path = os.path.join(gif_dir, gif_name)

            pil_frames = [Image.fromarray(f) for f in frames]
            # Slower GIF: 150ms per frame for a watchable speed
            pil_frames[0].save(
                gif_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=150,
                loop=0,
            )
            if verbose:
                print(f"\n  Recording: {gif_path}")
                print(f"  Frames:    {len(frames)} ({len(frames) * 0.15:.1f}s at 150ms/frame)")
        except Exception as e:
            if verbose:
                print(f"  [WARN] Could not save GIF: {e}")

    env.close()

    return {
        "scenario_id": scenario_id,
        "scenario_name": scenario["name"],
        "complexity": scenario["complexity"],
        "steps": step,
        "crashed": crashed,
        "total_reward": total_reward,
        "agent_summary": agent.get_metrics_summary(),
        "frames_count": len(frames),
        "action_distribution": dict(Counter(all_actions)) if all_actions else {},
        "gif_path": gif_path,
    }


def run_all_scenarios(render_mode="rgb_array", verbose=True):
    """Run all 8 GRASP scenarios."""
    print_banner()
    print("  Starting all 8 GRASP scenarios in highway-env...\n")

    collector = MetricsCollector()
    results = []

    for scenario in SCENARIOS:
        result = run_scenario(scenario["id"], render_mode=render_mode, verbose=verbose)
        if result:
            results.append(result)
            collector.record_run(
                scenario_id=result["scenario_id"],
                scenario_name=result["scenario_name"],
                model_id="claude_opus",
                steps=result["steps"],
                crashed=result["crashed"],
                total_reward=result["total_reward"],
                avg_latency_ms=result["agent_summary"].get("avg_latency_ms", 0),
                rag_enabled=True,
                a2a_enabled=True,
            )
        # Small delay between scenarios
        time.sleep(0.5)

    # ── Grand Summary ──
    print("\n\n" + "=" * 70)
    print("  GRASP SIMULATION RESULTS — ALL SCENARIOS")
    print("=" * 70)
    print(f"\n  {'Scenario':<25} {'Complexity':<12} {'Status':<12} {'Steps':<8} {'Reward':<10} {'Frames'}")
    print(f"  {'─' * 80}")

    safe_count = 0
    for r in results:
        status = "CRASH" if r["crashed"] else "SAFE"
        status_icon = "[!]" if r["crashed"] else "[+]"
        if not r["crashed"]:
            safe_count += 1
        print(f"  {r['scenario_name']:<25} {r['complexity']:<12} {status_icon} {status:<8} "
              f"{r['steps']:<8} {r['total_reward']:>+7.2f}   {r['frames_count']}")

    summary = collector.get_summary()
    print(f"\n  {'─' * 80}")
    print(f"  Total Scenarios:          {len(results)}")
    print(f"  Safe Completions:         {safe_count}/{len(results)}")
    print(f"  Collision Avoidance Rate: {summary.get('collision_avoidance_rate', 0)}%")
    print(f"  Average Reward:           {summary.get('avg_reward', 0)}")

    # ── Paper Tables ──
    print("\n\n" + collector.get_paper_results_table())
    print("\n" + collector.get_ablation_table())
    print("\n" + collector.get_statistical_summary())

    return results, collector


def run_interactive(scenario_id=None):
    """
    Interactive demo: shows the core paper result in a Pygame window.
    Phase 1 — WITHOUT A2A intention sharing → collision occurs.
    Phase 2 — WITH    A2A intention sharing → safe navigation.
    Same random seed both phases so only the agent policy differs.
    """
    print_banner()

    # Intersection scenario 1 is the cleanest demo for the A2A effect
    demo_sid = scenario_id if scenario_id else 1
    scenario = get_scenario_info(demo_sid)
    if scenario is None:
        print(f"  [ERROR] Unknown scenario {demo_sid}")
        return

    print(f"  Interactive Demo  —  A2A Intention Sharing Comparison")
    print(f"  Scenario : {scenario['name']}  ({scenario['complexity']})")
    print(f"  Vehicles : {scenario['vehicles']}  |  Env: {scenario['env']}")
    print(f"\n  The demo runs the SAME scenario twice with a fixed random seed.")
    print(f"  Only the agent policy changes (A2A OFF → A2A ON).")
    print(f"  Close each Pygame window to advance to the next phase.\n")

    DEMO_SEED = 42        # fixed seed → same NPC spawn positions both runs
    DEMO_STEPS = 250      # enough time to reach the collision point

    # ── Phase 1: WITHOUT Intention Sharing ──────────────────────────────
    print(f"\n{'='*70}")
    print(f"  PHASE 1  —  WITHOUT AI Intention Sharing  (A2A OFF)")
    print(f"  {'─'*60}")
    print(f"  Agent behaviour : aggressive, no yielding, always FASTER")
    print(f"  Expected result : COLLISION  (vehicles cannot coordinate)")
    print(f"{'='*70}\n")

    result_off = None
    try:
        result_off = run_scenario(
            demo_sid,
            render_mode="human",
            max_steps=DEMO_STEPS,
            verbose=True,
            a2a_enabled=False,
            seed=DEMO_SEED,
            step_delay=0.04,   # slow enough to watch in the Pygame window
        )
    except Exception as e:
        print(f"  [WARN] Pygame error in Phase 1: {e}")
        print("  Falling back to rgb_array render (no display window).")
        try:
            result_off = run_scenario(
                demo_sid, render_mode="rgb_array", max_steps=DEMO_STEPS,
                verbose=True, a2a_enabled=False, seed=DEMO_SEED,
            )
        except Exception as e2:
            print(f"  [ERROR] Phase 1 failed: {e2}")

    off_status = "COLLISION DETECTED" if (result_off and result_off["crashed"]) else "No collision this run"
    off_icon   = "*** COLLISION ***" if (result_off and result_off["crashed"]) else "~ No collision ~"
    print(f"\n  Phase 1 result:  {off_icon}")
    time.sleep(1)

    # ── Phase 2: WITH Intention Sharing ─────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  PHASE 2  —  WITH AI Intention Sharing  (A2A ON)")
    print(f"  {'─'*60}")
    print(f"  Agent behaviour : RAG-guided, proactive yielding, SLOWER near conflict")
    print(f"  Expected result : SAFE  (vehicles share intentions before conflict)")
    print(f"{'='*70}\n")

    result_on = None
    try:
        result_on = run_scenario(
            demo_sid,
            render_mode="human",
            max_steps=DEMO_STEPS,
            verbose=True,
            a2a_enabled=True,
            seed=DEMO_SEED,
            step_delay=0.04,
        )
    except Exception as e:
        print(f"  [WARN] Pygame error in Phase 2: {e}")
        print("  Falling back to rgb_array render.")
        try:
            result_on = run_scenario(
                demo_sid, render_mode="rgb_array", max_steps=DEMO_STEPS,
                verbose=True, a2a_enabled=True, seed=DEMO_SEED,
            )
        except Exception as e2:
            print(f"  [ERROR] Phase 2 failed: {e2}")

    on_status = "SAFE — No Collision" if (result_on and not result_on["crashed"]) else "Collision occurred"
    on_icon   = "SAFE" if (result_on and not result_on["crashed"]) else "Collision"
    print(f"\n  Phase 2 result:  {on_icon}")
    time.sleep(0.5)

    # ── Comparison Summary ───────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print(f"  DEMO SUMMARY  —  {scenario['name']}")
    print(f"{'─'*70}")
    print(f"  WITHOUT Intention Sharing (A2A OFF) :  {off_status}")
    print(f"  WITH    Intention Sharing (A2A ON)  :  {on_status}")
    print(f"{'─'*70}")
    print(f"  Paper result: 91% collision reduction with A2A intention sharing")
    print(f"  (From {INTENTION_SHARING['without_a2a'][demo_sid-1]}% → "
          f"{INTENTION_SHARING['with_a2a'][demo_sid-1]}% collision rate for this scenario)")
    print(f"{'='*70}\n")


def run_compare(scenario_id=None):
    """Run comparison mode: first without A2A (expect crash), then with A2A (expect safe)."""
    print_banner()

    # Intersection scenarios are most reliable for collision demo
    best_scenarios = [1, 2]
    scenarios_to_run = [scenario_id] if scenario_id else best_scenarios

    for sid in scenarios_to_run:
        scenario = get_scenario_info(sid)
        if not scenario:
            continue

        print(f"\n\n{'=' * 70}")
        print(f"  COMPARISON: Scenario {sid} - {scenario['name']}")
        print(f"{'=' * 70}")

        print("\n  PHASE 1: WITHOUT Intention Sharing (A2A OFF — expect collision)")
        print("  " + "-" * 50)
        result_off = run_scenario(sid, render_mode="rgb_array", max_steps=300,
                                  verbose=True, a2a_enabled=False)
        off_status = "*** COLLISION DETECTED ***" if (result_off and result_off["crashed"]) else "No collision"
        print(f"\n  >> A2A OFF result: {off_status}")

        print(f"\n  PHASE 2: WITH AI Intention Sharing (A2A ON — expect safe)")
        print("  " + "-" * 50)
        result_on = run_scenario(sid, render_mode="rgb_array", max_steps=300,
                                 verbose=True, a2a_enabled=True)
        on_status = "SAFE — No Collisions" if (result_on and not result_on["crashed"]) else "Collision occurred"
        print(f"\n  >> A2A ON  result: {on_status}")

        print(f"\n  {'─' * 70}")
        print(f"  SUMMARY  |  A2A OFF: {off_status}  |  A2A ON: {on_status}")
        print(f"  {'─' * 70}")

        if len(scenarios_to_run) > 1 and sid != scenarios_to_run[-1]:
            print("\n  Next scenario in 2 seconds...")
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(
        description="GRASP - Highway-Env Autonomous Vehicle Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py                       Full demo (all scenarios + figures)
  python demo.py --mode interactive    Interactive Pygame window
  python demo.py --mode batch          Batch mode (no display)
  python demo.py --scenario 4          Run only Highway Merge
  python demo.py --figures-only        Generate figures without running scenarios
        """,
    )
    parser.add_argument("--mode", choices=["demo", "interactive", "batch", "compare"], default="demo",
                        help="Run mode (default: demo)")
    parser.add_argument("--scenario", type=int, choices=range(1, 9), default=None,
                        help="Run a specific scenario (1-8)")
    parser.add_argument("--figures-only", action="store_true",
                        help="Only generate paper figures, skip simulation")

    args = parser.parse_args()

    # Figures only mode
    if args.figures_only:
        print_banner()
        print("  Generating all paper figures...\n")
        generate_all_figures()
        return

    # Compare mode
    if args.mode == "compare":
        run_compare(args.scenario)
        return

    # Interactive mode
    if args.mode == "interactive":
        run_interactive(args.scenario)
        return

    # Single scenario
    if args.scenario:
        print_banner()
        run_scenario(args.scenario, render_mode="rgb_array", verbose=True)
        print("\n  Generating paper figures...")
        generate_all_figures()
        return

    # Full demo mode (default)
    results, collector = run_all_scenarios(render_mode="rgb_array", verbose=True)

    print("\n\n  Generating all paper figures...")
    generate_all_figures()

    # Save results summary
    summary_path = os.path.join(OUTPUT_DIR, "results_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("GRASP - Highway-Env Simulation Results\n")
        f.write("=" * 70 + "\n\n")
        for r in results:
            status = "COLLISION" if r["crashed"] else "SAFE"
            f.write(f"Scenario {r['scenario_id']}: {r['scenario_name']:<25} "
                    f"{status:<12} Steps: {r['steps']:<6} Reward: {r['total_reward']:+.2f}\n")
        f.write("\n" + collector.get_paper_results_table())
        f.write("\n\n" + collector.get_ablation_table())
        f.write("\n\n" + collector.get_statistical_summary())

    print(f"\n  Results saved to {summary_path}")
    print(f"  Figures saved to {OUTPUT_DIR}/")
    print("\n  GRASP Demo Complete!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
