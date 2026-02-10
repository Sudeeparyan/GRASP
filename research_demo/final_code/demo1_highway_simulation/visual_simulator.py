"""
Visual Highway Simulator for AI vs No-AI Collision Avoidance Demo
=================================================================

This simulator uses the highway-env library to demonstrate:
- WITH AI: Intelligent collision avoidance (vehicle yields/brakes)
- WITHOUT AI: Distracted driving leads to collision

Press keys during simulation:
- 1: Highway Environment (AI avoidance)
- 2: Highway Environment (No AI - collision)
- 3: Intersection (AI avoidance)
- 4: Intersection (No AI - collision)
- 5: Merge Environment (AI avoidance)
- 6: Merge Environment (No AI - collision)
- R: Restart current scenario
- Q/ESC: Quit
"""

import gymnasium as gym
import numpy as np
import pygame
import time
from typing import Optional

# Color constants
COLORS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "green": (0, 255, 0),
    "red": (255, 0, 0),
    "blue": (0, 100, 255),
    "yellow": (255, 255, 0),
    "gray": (128, 128, 128),
}


class AIController:
    """
    AI Controller that implements collision avoidance.
    Based on ISDT (Intelligent Speed Decision Tree) principles.
    """

    def __init__(self, safe_distance: float = 25.0, reaction_time: float = 0.1):
        self.safe_distance = safe_distance
        self.reaction_time = reaction_time
        self.last_action_time = 0

    def get_action(self, observation: np.ndarray, env) -> int:
        """
        Compute safe action based on observation.
        Actions: 0=LANE_LEFT, 1=IDLE, 2=LANE_RIGHT, 3=FASTER, 4=SLOWER
        """
        ego_vehicle = env.vehicle

        # Check for nearby vehicles
        min_front_distance = float("inf")
        min_side_distance = float("inf")

        for vehicle in env.road.vehicles:
            if vehicle is ego_vehicle:
                continue

            # Relative position
            dx = vehicle.position[0] - ego_vehicle.position[0]
            dy = vehicle.position[1] - ego_vehicle.position[1]
            distance = np.sqrt(dx**2 + dy**2)

            # Check if vehicle is ahead
            if dx > 0 and abs(dy) < 3:  # Same lane, ahead
                min_front_distance = min(min_front_distance, distance)

            # Check side distances
            if abs(dx) < 10:
                min_side_distance = min(min_side_distance, abs(dy))

        # Decision logic
        if min_front_distance < self.safe_distance:
            # Danger ahead - slow down or change lane
            if min_side_distance > 4:  # Safe to change lane
                return 0 if np.random.random() > 0.5 else 2  # Change lane
            return 4  # SLOWER
        elif min_front_distance < self.safe_distance * 1.5:
            return 4  # Start slowing
        elif min_front_distance > self.safe_distance * 2:
            return 3  # FASTER - safe to speed up

        return 1  # IDLE - maintain speed


class DistractedController:
    """
    Simulates a distracted driver with delayed reactions.
    Does NOT implement proper collision avoidance.
    """

    def __init__(self, reaction_delay: int = 15):
        self.reaction_delay = reaction_delay
        self.steps_since_danger = 0
        self.last_action = 1  # IDLE

    def get_action(self, observation: np.ndarray, env) -> int:
        """
        Distracted driver - maintains speed and reacts too late.
        """
        ego_vehicle = env.vehicle

        # Check for danger
        danger = False
        for vehicle in env.road.vehicles:
            if vehicle is ego_vehicle:
                continue
            dx = vehicle.position[0] - ego_vehicle.position[0]
            dy = vehicle.position[1] - ego_vehicle.position[1]
            distance = np.sqrt(dx**2 + dy**2)

            if distance < 15 and dx > 0:
                danger = True
                break

        if danger:
            self.steps_since_danger += 1
            if self.steps_since_danger > self.reaction_delay:
                return 4  # SLOWER - but too late!
        else:
            self.steps_since_danger = 0

        # Keep going fast (aggressive driving)
        return 3  # FASTER


class VisualSimulator:
    """
    Main visual simulator for demonstrating AI collision avoidance.
    """

    def __init__(self):
        self.env = None
        self.running = True
        self.current_scenario = None
        self.ai_enabled = True
        self.ai_controller = AIController()
        self.distracted_controller = DistractedController()
        self.collision_occurred = False
        self.steps = 0
        self.max_steps = 200

        # Info display
        self.font = None
        self.info_surface = None

    def create_env(self, env_name: str, config: dict = None) -> gym.Env:
        """Create and configure a highway environment."""
        default_config = {
            "render_mode": "human",
            "simulation_frequency": 15,
            "policy_frequency": 5,
            "screen_width": 1200,
            "screen_height": 400,
            "scaling": 7,
            "show_trajectories": True,
            "real_time_rendering": True,
        }

        if config:
            default_config.update(config)

        env = gym.make(env_name, config=default_config)
        return env

    def run_scenario(self, scenario_name: str, ai_enabled: bool):
        """Run a specific scenario with or without AI."""
        self.ai_enabled = ai_enabled
        self.collision_occurred = False
        self.steps = 0
        self.distracted_controller.steps_since_danger = 0

        # Environment configurations
        env_configs = {
            "highway": {
                "env_name": "highway-v0",
                "config": {
                    "lanes_count": 4,
                    "vehicles_count": 15,
                    "duration": 30,
                    "initial_spacing": 2,
                    "vehicles_density": 1.2,
                },
            },
            "intersection": {
                "env_name": "intersection-v0",
                "config": {
                    "initial_vehicle_count": 8,
                    "spawn_probability": 0.6,
                    "duration": 15,
                },
            },
            "merge": {
                "env_name": "merge-v0",
                "config": {
                    "simulation_frequency": 15,
                },
            },
        }

        scenario_type = scenario_name.split("_")[0]
        env_config = env_configs.get(scenario_type, env_configs["highway"])

        if self.env:
            self.env.close()

        self.env = self.create_env(env_config["env_name"], env_config["config"])
        self.current_scenario = scenario_name

        observation, info = self.env.reset()

        print(f"\n{'='*60}")
        print(f"Starting: {scenario_name}")
        print(f"AI Enabled: {ai_enabled}")
        print(f"{'='*60}")

        terminated = False
        truncated = False
        total_reward = 0

        while not terminated and not truncated and self.steps < self.max_steps:
            # Get action based on mode
            if ai_enabled:
                action = self.ai_controller.get_action(observation, self.env)
            else:
                action = self.distracted_controller.get_action(observation, self.env)

            # Step the environment
            observation, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            self.steps += 1

            # Check for collision
            if self.env.vehicle.crashed:
                self.collision_occurred = True
                terminated = True

            # Render
            self.env.render()

            # Display info
            self._display_info()

            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    return
                elif event.type == pygame.KEYDOWN:
                    if event.key in [pygame.K_q, pygame.K_ESCAPE]:
                        self.running = False
                        return
                    elif event.key == pygame.K_r:
                        return self.run_scenario(scenario_name, ai_enabled)
                    elif event.key == pygame.K_1:
                        return self.run_scenario("highway_ai", True)
                    elif event.key == pygame.K_2:
                        return self.run_scenario("highway_no_ai", False)
                    elif event.key == pygame.K_3:
                        return self.run_scenario("intersection_ai", True)
                    elif event.key == pygame.K_4:
                        return self.run_scenario("intersection_no_ai", False)
                    elif event.key == pygame.K_5:
                        return self.run_scenario("merge_ai", True)
                    elif event.key == pygame.K_6:
                        return self.run_scenario("merge_no_ai", False)

            # Small delay for visibility
            time.sleep(0.02)

        # Show result
        result = "COLLISION!" if self.collision_occurred else "SAFE"
        print(f"\n{'='*60}")
        print(f"Result: {result}")
        print(f"Steps: {self.steps}")
        print(f"Total Reward: {total_reward:.2f}")
        print(f"{'='*60}")

        # Pause to show result
        self._show_result_screen()

    def _display_info(self):
        """Display simulation info on screen."""
        if not pygame.display.get_init():
            return

        try:
            screen = pygame.display.get_surface()
            if screen is None:
                return

            if self.font is None:
                pygame.font.init()
                self.font = pygame.font.SysFont("Arial", 24)

            # Create info text
            mode_text = "AI ENABLED" if self.ai_enabled else "NO AI (Distracted)"
            mode_color = COLORS["green"] if self.ai_enabled else COLORS["red"]

            texts = [
                (f"Mode: {mode_text}", mode_color),
                (f"Steps: {self.steps}/{self.max_steps}", COLORS["white"]),
                (f"Scenario: {self.current_scenario}", COLORS["yellow"]),
                ("Press 1-6 to change scenario, R=restart, Q=quit", COLORS["gray"]),
            ]

            y_offset = 10
            for text, color in texts:
                text_surface = self.font.render(text, True, color)
                screen.blit(text_surface, (10, y_offset))
                y_offset += 30

            # Show collision warning
            if self.collision_occurred:
                warning = self.font.render("COLLISION DETECTED!", True, COLORS["red"])
                screen.blit(warning, (screen.get_width() // 2 - 100, 10))

            pygame.display.flip()
        except Exception as e:
            pass  # Ignore display errors

    def _show_result_screen(self):
        """Show result screen for a few seconds."""
        try:
            screen = pygame.display.get_surface()
            if screen is None or self.font is None:
                time.sleep(2)
                return

            # Result overlay
            result_text = "COLLISION!" if self.collision_occurred else "SAFE"
            result_color = COLORS["red"] if self.collision_occurred else COLORS["green"]

            big_font = pygame.font.SysFont("Arial", 72, bold=True)
            result_surface = big_font.render(result_text, True, result_color)

            # Center on screen
            x = (screen.get_width() - result_surface.get_width()) // 2
            y = screen.get_height() // 2 - 50

            # Draw semi-transparent background
            overlay = pygame.Surface((screen.get_width(), 150))
            overlay.set_alpha(200)
            overlay.fill(COLORS["black"])
            screen.blit(overlay, (0, y - 25))

            screen.blit(result_surface, (x, y))

            # Instructions
            small_text = self.font.render(
                "Press any key to continue...", True, COLORS["white"]
            )
            screen.blit(
                small_text, ((screen.get_width() - small_text.get_width()) // 2, y + 80)
            )

            pygame.display.flip()

            # Wait for key press or timeout
            start_time = time.time()
            while time.time() - start_time < 5:  # 5 second timeout
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                        return
                    elif event.type == pygame.KEYDOWN:
                        return
                time.sleep(0.1)
        except Exception as e:
            time.sleep(2)

    def show_menu(self):
        """Display main menu."""
        print("\n" + "=" * 60)
        print("  HIGHWAY AI COLLISION AVOIDANCE DEMO")
        print("=" * 60)
        print("\nThis demo shows the difference between:")
        print("  - WITH AI: Vehicle avoids collisions intelligently")
        print("  - WITHOUT AI: Distracted driving leads to crashes")
        print("\n" + "-" * 60)
        print("SCENARIOS:")
        print("-" * 60)
        print("  [1] Highway - WITH AI (collision avoidance)")
        print("  [2] Highway - WITHOUT AI (distracted driver)")
        print("  [3] Intersection - WITH AI (collision avoidance)")
        print("  [4] Intersection - WITHOUT AI (distracted driver)")
        print("  [5] Merge - WITH AI (collision avoidance)")
        print("  [6] Merge - WITHOUT AI (distracted driver)")
        print("-" * 60)
        print("  [7] Run ALL scenarios comparison")
        print("  [Q] Quit")
        print("-" * 60)

        return input("\nSelect option: ").strip().lower()

    def run_all_scenarios(self):
        """Run all scenarios for comparison."""
        scenarios = [
            ("highway_ai", True),
            ("highway_no_ai", False),
            ("intersection_ai", True),
            ("intersection_no_ai", False),
            ("merge_ai", True),
            ("merge_no_ai", False),
        ]

        results = []

        for scenario_name, ai_enabled in scenarios:
            if not self.running:
                break
            self.run_scenario(scenario_name, ai_enabled)
            results.append(
                {
                    "scenario": scenario_name,
                    "ai_enabled": ai_enabled,
                    "collision": self.collision_occurred,
                    "steps": self.steps,
                }
            )

        # Print summary
        print("\n" + "=" * 60)
        print("  RESULTS SUMMARY")
        print("=" * 60)
        print(f"{'Scenario':<25} {'AI':<8} {'Result':<12} {'Steps'}")
        print("-" * 60)
        for r in results:
            ai_str = "Yes" if r["ai_enabled"] else "No"
            result_str = "COLLISION" if r["collision"] else "SAFE"
            print(f"{r['scenario']:<25} {ai_str:<8} {result_str:<12} {r['steps']}")
        print("=" * 60)

    def run(self):
        """Main run loop."""
        while self.running:
            choice = self.show_menu()

            if choice == "1":
                self.run_scenario("highway_ai", True)
            elif choice == "2":
                self.run_scenario("highway_no_ai", False)
            elif choice == "3":
                self.run_scenario("intersection_ai", True)
            elif choice == "4":
                self.run_scenario("intersection_no_ai", False)
            elif choice == "5":
                self.run_scenario("merge_ai", True)
            elif choice == "6":
                self.run_scenario("merge_no_ai", False)
            elif choice == "7":
                self.run_all_scenarios()
            elif choice in ["q", "quit", "exit"]:
                break
            else:
                print("Invalid option. Please try again.")

        if self.env:
            self.env.close()
        pygame.quit()
        print("\nDemo ended. Thank you!")


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  INITIALIZING VISUAL SIMULATOR...")
    print("=" * 60)

    try:
        simulator = VisualSimulator()
        simulator.run()
    except KeyboardInterrupt:
        print("\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
