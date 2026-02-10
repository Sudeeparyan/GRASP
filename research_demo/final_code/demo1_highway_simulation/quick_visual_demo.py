"""
Quick Visual Demo - Highway AI Collision Avoidance
===================================================

Simple script to demonstrate AI collision avoidance.
Shows side-by-side comparison in pygame window.

Usage: python quick_visual_demo.py [scenario]
  scenario: highway, intersection, merge (default: highway)
"""

import gymnasium as gym
import highway_env  # This registers the highway environments
import numpy as np
import pygame
import time
import sys


def run_demo(
    env_name: str = "highway-v0", ai_enabled: bool = True, title: str = "Demo"
):
    """Run a single demo scenario."""

    # Configuration
    config = {
        "render_mode": "human",
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "screen_width": 1200,
        "screen_height": 300,
        "scaling": 6,
        "show_trajectories": True,
        "real_time_rendering": True,
    }

    # Additional configs per environment
    if "highway" in env_name:
        config.update(
            {
                "lanes_count": 4,
                "vehicles_count": 20,
                "duration": 40,
                "vehicles_density": 1.3,
            }
        )
    elif "intersection" in env_name:
        config.update(
            {
                "initial_vehicle_count": 10,
                "spawn_probability": 0.7,
                "duration": 15,
            }
        )

    # Create environment
    env = gym.make(env_name, config=config)
    obs, info = env.reset()

    # Get the unwrapped environment for accessing vehicle attributes
    unwrapped_env = env.unwrapped

    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"  AI Enabled: {ai_enabled}")
    print(f"{'='*50}")

    # Counters
    steps = 0
    max_steps = 300
    collision = False

    while steps < max_steps:
        # Get action
        if ai_enabled:
            # AI: Smarter decisions
            action = get_ai_action(unwrapped_env)
        else:
            # No AI: Aggressive/distracted driving
            action = get_distracted_action(unwrapped_env, steps)

        # Step
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1

        # Check collision
        if unwrapped_env.vehicle.crashed:
            collision = True
            print(f"\n  ❌ COLLISION at step {steps}!")
            break

        if terminated or truncated:
            break

        # Render
        env.render()

        # Handle quit
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                return collision, steps
            elif event.type == pygame.KEYDOWN:
                if event.key in [pygame.K_q, pygame.K_ESCAPE]:
                    env.close()
                    return collision, steps

        time.sleep(0.03)

    if not collision:
        print(f"\n  ✅ SAFE - Completed {steps} steps without collision")

    # Pause to show result
    time.sleep(2)
    env.close()

    return collision, steps


def get_ai_action(env) -> int:
    """AI controller - intelligent collision avoidance."""
    ego = env.vehicle

    # Find nearest vehicle ahead
    min_dist = float("inf")
    nearest_vehicle = None

    for vehicle in env.road.vehicles:
        if vehicle is ego:
            continue

        dx = vehicle.position[0] - ego.position[0]
        dy = vehicle.position[1] - ego.position[1]

        # Only consider vehicles ahead in same/adjacent lane
        if dx > 0 and abs(dy) < 6:
            dist = np.sqrt(dx**2 + dy**2)
            if dist < min_dist:
                min_dist = dist
                nearest_vehicle = vehicle

    # Decision logic
    # Actions: 0=LANE_LEFT, 1=IDLE, 2=LANE_RIGHT, 3=FASTER, 4=SLOWER

    if min_dist < 15:
        # Very close - emergency brake
        return 4  # SLOWER
    elif min_dist < 25:
        # Close - check if lane change is safe
        left_safe = is_lane_safe(env, ego, "left")
        right_safe = is_lane_safe(env, ego, "right")

        if left_safe:
            return 0  # LANE_LEFT
        elif right_safe:
            return 2  # LANE_RIGHT
        else:
            return 4  # SLOWER
    elif min_dist < 40:
        # Moderate distance - slow down slightly
        return 4  # SLOWER

    return 1  # IDLE - maintain


def is_lane_safe(env, ego, direction: str) -> bool:
    """Check if adjacent lane is safe for lane change."""
    target_y_offset = -4 if direction == "left" else 4

    for vehicle in env.road.vehicles:
        if vehicle is ego:
            continue

        dx = vehicle.position[0] - ego.position[0]
        dy = vehicle.position[1] - ego.position[1]

        # Check if vehicle is in target lane area
        if abs(dy - target_y_offset) < 3 and abs(dx) < 20:
            return False

    return True


def get_distracted_action(env, steps: int) -> int:
    """Distracted driver - maintains speed, reacts late."""
    ego = env.vehicle

    # Find nearest vehicle ahead
    min_dist = float("inf")

    for vehicle in env.road.vehicles:
        if vehicle is ego:
            continue

        dx = vehicle.position[0] - ego.position[0]
        dy = vehicle.position[1] - ego.position[1]

        if dx > 0 and abs(dy) < 3:
            dist = np.sqrt(dx**2 + dy**2)
            min_dist = min(min_dist, dist)

    # Distracted: Only react when VERY close (too late)
    if min_dist < 8:  # Too late!
        return 4  # SLOWER

    # Otherwise, keep speeding
    return 3  # FASTER


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  VISUAL AI COLLISION AVOIDANCE DEMO")
    print("=" * 60)

    # Parse command line
    env_type = sys.argv[1] if len(sys.argv) > 1 else "highway"

    env_map = {
        "highway": "highway-v0",
        "intersection": "intersection-v0",
        "merge": "merge-v0",
    }

    env_name = env_map.get(env_type, "highway-v0")

    results = []

    # Run WITH AI
    print("\n\n>>> RUNNING WITH AI <<<")
    collision1, steps1 = run_demo(
        env_name, ai_enabled=True, title=f"{env_type.upper()} - WITH AI"
    )
    results.append(("WITH AI", collision1, steps1))

    time.sleep(1)

    # Run WITHOUT AI
    print("\n\n>>> RUNNING WITHOUT AI <<<")
    collision2, steps2 = run_demo(
        env_name, ai_enabled=False, title=f"{env_type.upper()} - WITHOUT AI"
    )
    results.append(("WITHOUT AI", collision2, steps2))

    # Summary
    print("\n\n" + "=" * 60)
    print("  COMPARISON RESULTS")
    print("=" * 60)
    print(f"{'Mode':<15} {'Result':<15} {'Steps'}")
    print("-" * 60)
    for mode, collision, steps in results:
        result = "❌ COLLISION" if collision else "✅ SAFE"
        print(f"{mode:<15} {result:<15} {steps}")
    print("=" * 60)

    print("\nDemo complete!")
    pygame.quit()


if __name__ == "__main__":
    main()
