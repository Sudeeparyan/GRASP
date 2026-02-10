"""
Visual Highway Simulator Demo with Control Panel
=================================================

Demonstrates AI vs No-AI collision avoidance using highway-env.
Features an independent control panel for easy demo presentation.

Usage:
  python visual_demo.py                    # Run all scenarios
  python visual_demo.py highway            # Highway only
  python visual_demo.py intersection       # Intersection only
  python visual_demo.py merge              # Merge only
"""

import gymnasium as gym
import highway_env  # Registers highway environments
import numpy as np
import pygame
import tkinter as tk
from tkinter import ttk
import threading
import time
import sys
import queue

# Initialize pygame
pygame.init()


class ControlPanel:
    """Independent Tkinter control panel for simulation control."""

    def __init__(self):
        self.root = None
        self.is_paused = False
        self.should_stop = False
        self.should_skip = False
        self.status_var = None
        self.step_var = None
        self.scenario_var = None
        self.mode_var = None
        self.command_queue = queue.Queue()

    def create_window(self):
        """Create the control panel window."""
        self.root = tk.Tk()
        self.root.title("🎮 Simulation Control Panel")
        self.root.geometry("350x400")
        self.root.resizable(False, False)
        self.root.attributes("-topmost", True)  # Keep on top

        # Position window to the right side of screen
        screen_width = self.root.winfo_screenwidth()
        self.root.geometry(f"350x400+{screen_width - 380}+50")

        # Style
        style = ttk.Style()
        style.configure("Big.TButton", font=("Arial", 12, "bold"), padding=10)
        style.configure("Status.TLabel", font=("Arial", 11))
        style.configure("Title.TLabel", font=("Arial", 14, "bold"))

        # Main frame
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Title
        title_label = ttk.Label(
            main_frame, text="AI Collision Avoidance Demo", style="Title.TLabel"
        )
        title_label.pack(pady=(0, 15))

        # Status frame
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        status_frame.pack(fill=tk.X, pady=(0, 15))

        # Scenario
        self.scenario_var = tk.StringVar(value="Ready")
        ttk.Label(status_frame, text="Scenario:").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(
            status_frame, textvariable=self.scenario_var, style="Status.TLabel"
        ).grid(row=0, column=1, sticky=tk.W, padx=(10, 0))

        # Mode
        self.mode_var = tk.StringVar(value="-")
        ttk.Label(status_frame, text="Mode:").grid(
            row=1, column=0, sticky=tk.W, pady=(5, 0)
        )
        self.mode_label = ttk.Label(
            status_frame, textvariable=self.mode_var, style="Status.TLabel"
        )
        self.mode_label.grid(row=1, column=1, sticky=tk.W, padx=(10, 0), pady=(5, 0))

        # Step counter
        self.step_var = tk.StringVar(value="Step: 0")
        ttk.Label(status_frame, textvariable=self.step_var, style="Status.TLabel").grid(
            row=2, column=0, columnspan=2, sticky=tk.W, pady=(5, 0)
        )

        # Status message
        self.status_var = tk.StringVar(value="▶ Running")
        self.status_label = ttk.Label(
            status_frame, textvariable=self.status_var, font=("Arial", 12, "bold")
        )
        self.status_label.grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=(10, 0))

        # Control buttons frame
        btn_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        btn_frame.pack(fill=tk.X, pady=(0, 15))

        # Pause/Resume button
        self.pause_btn = ttk.Button(
            btn_frame, text="⏸ PAUSE", style="Big.TButton", command=self.toggle_pause
        )
        self.pause_btn.pack(fill=tk.X, pady=(0, 10))

        # Skip button
        self.skip_btn = ttk.Button(
            btn_frame,
            text="⏭ SKIP SCENARIO",
            style="Big.TButton",
            command=self.skip_scenario,
        )
        self.skip_btn.pack(fill=tk.X, pady=(0, 10))

        # Stop button
        self.stop_btn = ttk.Button(
            btn_frame, text="⏹ STOP DEMO", style="Big.TButton", command=self.stop_demo
        )
        self.stop_btn.pack(fill=tk.X)

        # Instructions
        inst_frame = ttk.LabelFrame(main_frame, text="Keyboard Shortcuts", padding="10")
        inst_frame.pack(fill=tk.X)

        instructions = [
            "SPACE - Pause/Resume",
            "S - Skip to next scenario",
            "Q or ESC - Stop demo",
        ]
        for inst in instructions:
            ttk.Label(inst_frame, text=inst, font=("Consolas", 10)).pack(anchor=tk.W)

        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.stop_demo)

    def toggle_pause(self):
        """Toggle pause state."""
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.pause_btn.config(text="▶ RESUME")
            self.status_var.set("⏸ PAUSED")
            self.status_label.config(foreground="orange")
        else:
            self.pause_btn.config(text="⏸ PAUSE")
            self.status_var.set("▶ Running")
            self.status_label.config(foreground="green")

    def skip_scenario(self):
        """Skip to next scenario."""
        self.should_skip = True
        self.is_paused = False  # Unpause if paused
        self.status_var.set("⏭ Skipping...")

    def stop_demo(self):
        """Stop the demo."""
        self.should_stop = True
        self.is_paused = False
        self.status_var.set("⏹ Stopping...")

    def update_status(self, scenario: str, mode: str, step: int, is_ai: bool):
        """Update status display."""
        if self.root:
            self.scenario_var.set(scenario)
            self.mode_var.set(mode)
            self.step_var.set(f"Step: {step}")

            # Update mode color
            if is_ai:
                self.mode_label.config(foreground="green")
            else:
                self.mode_label.config(foreground="red")

    def set_result(self, result: str, is_collision: bool):
        """Show result of scenario."""
        if is_collision:
            self.status_var.set(f"❌ {result}")
            self.status_label.config(foreground="red")
        else:
            self.status_var.set(f"✅ {result}")
            self.status_label.config(foreground="green")

    def reset_for_new_scenario(self):
        """Reset for new scenario."""
        self.should_skip = False
        if not self.should_stop:
            self.status_var.set("▶ Running")
            self.status_label.config(foreground="green")
            self.pause_btn.config(text="⏸ PAUSE")
            self.is_paused = False

    def update(self):
        """Update the tkinter window."""
        if self.root:
            try:
                self.root.update()
            except tk.TclError:
                pass

    def destroy(self):
        """Destroy the window."""
        if self.root:
            try:
                self.root.destroy()
            except:
                pass
            self.root = None


class CollisionAvoidanceDemo:
    """Demo showing AI vs No-AI collision avoidance."""

    def __init__(self):
        self.results = []
        self.control_panel = ControlPanel()

    def create_env(self, env_name: str):
        """Create highway environment with rendering."""
        config = {
            "simulation_frequency": 15,
            "policy_frequency": 5,
            "screen_width": 1000,
            "screen_height": 300,
            "scaling": 5.5,
            "show_trajectories": True,
            "real_time_rendering": True,
        }

        # Environment-specific configs - tuned for demo
        if "highway" in env_name:
            config.update(
                {
                    "lanes_count": 4,
                    "vehicles_count": 12,  # Moderate traffic
                    "duration": 60,
                    "vehicles_density": 0.9,  # Moderate density
                    "ego_spacing": 1.5,  # Closer initial spacing to create challenge
                    "initial_lane_id": 1,
                    "collision_reward": -1,
                    "high_speed_reward": 0.1,
                    "right_lane_reward": 0,
                    "initial_speed": 25,  # Start at moderate speed
                }
            )
        elif "intersection" in env_name:
            config.update(
                {
                    "initial_vehicle_count": 8,
                    "spawn_probability": 0.5,
                    "duration": 25,
                }
            )
        elif "merge" in env_name:
            config.update(
                {
                    "duration": 35,
                }
            )

        env = gym.make(env_name, render_mode="human", config=config)
        return env

    def get_ai_action(self, env, env_name: str = "highway") -> int:
        """
        AI Controller - Implements intelligent collision avoidance.
        Based on ISDT (Intention Sharing for Traffic Decision) principles:
        - Predict collisions using Time-To-Collision (TTC)
        - Maintain safe following distance
        - Proactive lane changes when safe
        - Conservative speed management

        Highway actions: 0=LANE_LEFT, 1=IDLE, 2=LANE_RIGHT, 3=FASTER, 4=SLOWER
        Intersection/Merge actions: 0=SLOWER, 1=IDLE, 2=FASTER
        """
        ego = env.vehicle

        # Determine action space based on environment
        is_simple_action = "intersection" in env_name or "merge" in env_name

        # Action mapping
        if is_simple_action:
            SLOWER, IDLE, FASTER = 0, 1, 2
        else:
            LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4

        # Safety thresholds (tuned for VERY safe driving)
        EMERGENCY_DISTANCE = 20  # Emergency brake threshold
        DANGER_DISTANCE = 35  # Start defensive action
        CAUTION_DISTANCE = 50  # Be cautious
        SAFE_DISTANCE = 80  # Safe to accelerate
        LANE_CHANGE_SAFE = 25  # Min distance for safe lane change
        TTC_CRITICAL = 3.0  # Critical time to collision
        TTC_WARNING = 5.0  # Warning time to collision

        # Find closest vehicles in all directions
        closest_front = float("inf")
        closest_front_speed = 0
        closest_rear = float("inf")
        closest_side = {"left": float("inf"), "right": float("inf")}
        closest_side_rear = {"left": float("inf"), "right": float("inf")}

        for vehicle in env.road.vehicles:
            if vehicle is ego:
                continue

            dx = vehicle.position[0] - ego.position[0]
            dy = vehicle.position[1] - ego.position[1]
            dist = np.sqrt(dx**2 + dy**2)

            # Vehicle ahead in same lane (wider lane tolerance for safety)
            if dx > 0 and abs(dy) < 4.0:
                if dist < closest_front:
                    closest_front = dist
                    closest_front_speed = vehicle.speed

            # Vehicle behind in same lane
            if dx < 0 and abs(dy) < 4.0:
                closest_rear = min(closest_rear, abs(dist))

            # Vehicles in adjacent lanes (check both front and rear)
            if dy < -1.5 and dy > -8:  # Left lane
                if dx > -20 and dx < 50:
                    closest_side["left"] = min(closest_side["left"], dist)
                if dx < 0 and dx > -25:
                    closest_side_rear["left"] = min(closest_side_rear["left"], dist)
            elif dy > 1.5 and dy < 8:  # Right lane
                if dx > -20 and dx < 50:
                    closest_side["right"] = min(closest_side["right"], dist)
                if dx < 0 and dx > -25:
                    closest_side_rear["right"] = min(closest_side_rear["right"], dist)

        # Calculate Time-To-Collision (TTC)
        relative_speed = ego.speed - closest_front_speed
        if relative_speed > 0.1 and closest_front < float("inf"):
            ttc = closest_front / relative_speed
        else:
            ttc = float("inf")

        # ============ AI DECISION LOGIC (Intention Sharing) ============

        # PRIORITY 1: CRITICAL - Emergency braking - collision imminent
        if closest_front < EMERGENCY_DISTANCE or ttc < TTC_CRITICAL:
            return SLOWER

        # For intersection/merge - be very conservative
        if is_simple_action:
            if closest_front < DANGER_DISTANCE or ttc < TTC_WARNING:
                return SLOWER
            elif closest_front < CAUTION_DISTANCE:
                return SLOWER  # Be extra safe
            elif closest_front > SAFE_DISTANCE:
                return FASTER
            return IDLE

        # HIGHWAY: Multi-lane decision making

        # PRIORITY 2: DANGER - Need immediate action
        if closest_front < DANGER_DISTANCE or ttc < TTC_WARNING:
            # First choice: slow down for safety
            # Second choice: change lanes if very safe
            left_safe = (
                closest_side.get("left", float("inf")) > LANE_CHANGE_SAFE + 10
                and closest_side_rear.get("left", float("inf")) > 20
            )
            right_safe = (
                closest_side.get("right", float("inf")) > LANE_CHANGE_SAFE + 10
                and closest_side_rear.get("right", float("inf")) > 20
            )

            # Try lane change if it's clearly safe
            if left_safe and hasattr(ego, "lane_index") and ego.lane_index[2] > 0:
                return LANE_LEFT
            elif right_safe:
                return LANE_RIGHT
            else:
                return SLOWER  # Always slow down if can't change lanes safely

        # PRIORITY 3: CAUTION - Approaching vehicle ahead
        if closest_front < CAUTION_DISTANCE:
            # Slow down as primary action
            return SLOWER

        # PRIORITY 4: SAFE - Can accelerate if road is very clear
        if closest_front > SAFE_DISTANCE and ttc > TTC_WARNING * 2:
            return FASTER

        # DEFAULT: Maintain current speed (stay safe)
        return IDLE

    def get_distracted_action(self, env, step: int, env_name: str = "highway") -> int:
        """
        Distracted Driver - No proper collision avoidance.
        Simulates inattentive driving behavior:
        - Rarely checks the road
        - Aggressive acceleration
        - Delayed reaction to obstacles
        - No intention sharing/prediction
        """
        ego = env.vehicle

        # Determine action space
        is_simple_action = "intersection" in env_name or "merge" in env_name
        if is_simple_action:
            SLOWER, IDLE, FASTER = 0, 1, 2
        else:
            LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4

        # Distracted driver rarely checks the road (every 20 steps instead of continuously)
        # This represents looking at phone, talking, etc.
        if step % 20 != 0:
            # Keep accelerating aggressively without checking
            return FASTER

        # When they finally look up, check if immediate danger
        closest = float("inf")
        for vehicle in env.road.vehicles:
            if vehicle is ego:
                continue
            dx = vehicle.position[0] - ego.position[0]
            dy = vehicle.position[1] - ego.position[1]
            if dx > 0 and abs(dy) < 3.0:
                dist = np.sqrt(dx**2 + dy**2)
                closest = min(closest, dist)

        # Only react when it's almost too late (< 10m instead of safe distance)
        # No time to change lanes, can only panic brake
        if closest < 10:
            return SLOWER  # Panic brake - often too late!

        # Otherwise keep speeding (no safe following distance)
        return FASTER

    def handle_pygame_events(self) -> bool:
        """Handle pygame keyboard events. Returns False if should quit."""
        if pygame.display.get_init():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                        self.control_panel.stop_demo()
                        return False
                    elif event.key == pygame.K_SPACE:
                        self.control_panel.toggle_pause()
                    elif event.key == pygame.K_s:
                        self.control_panel.skip_scenario()
        return True

    def run_scenario(self, env_name: str, ai_enabled: bool):
        """Run a single scenario."""
        mode = "WITH AI" if ai_enabled else "WITHOUT AI"
        env_type = env_name.split("-")[0].upper()
        title = f"{env_type} - {mode}"

        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"  AI Collision Avoidance: {'ENABLED' if ai_enabled else 'DISABLED'}")
        print(f"{'='*60}")

        # Reset control panel
        self.control_panel.reset_for_new_scenario()
        self.control_panel.update_status(env_type, mode, 0, ai_enabled)
        self.control_panel.update()

        env = self.create_env(env_name)
        obs, info = env.reset()

        steps = 0
        max_steps = 400
        collision = False
        total_reward = 0

        try:
            while steps < max_steps:
                # Update control panel
                self.control_panel.update()
                self.control_panel.update_status(env_type, mode, steps, ai_enabled)

                # Check for stop/skip
                if self.control_panel.should_stop:
                    env.close()
                    return None

                if self.control_panel.should_skip:
                    break

                # Handle pause
                while self.control_panel.is_paused:
                    self.control_panel.update()
                    if not self.handle_pygame_events():
                        env.close()
                        return None
                    if self.control_panel.should_stop or self.control_panel.should_skip:
                        break
                    time.sleep(0.05)

                if self.control_panel.should_stop:
                    env.close()
                    return None
                if self.control_panel.should_skip:
                    break

                # Handle pygame events
                if not self.handle_pygame_events():
                    env.close()
                    return None

                # Get action
                if ai_enabled:
                    action = self.get_ai_action(env.unwrapped, env_name)
                else:
                    action = self.get_distracted_action(env.unwrapped, steps, env_name)

                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                steps += 1

                # Check for collision
                if env.unwrapped.vehicle.crashed:
                    collision = True
                    self.control_panel.set_result("COLLISION!", True)
                    print(f"\n  ❌ COLLISION DETECTED at step {steps}!")

                    # Pause to show collision
                    pause_end = time.time() + 2
                    while time.time() < pause_end:
                        self.control_panel.update()
                        if not self.handle_pygame_events():
                            break
                        if self.control_panel.should_stop:
                            break
                        time.sleep(0.05)
                    break

                if terminated or truncated:
                    break

                # Render
                env.render()

                # Display status periodically in console
                if steps % 50 == 0:
                    status = "🤖 AI Active" if ai_enabled else "😴 Distracted"
                    print(f"  Step {steps}: {status}, Reward: {total_reward:.2f}")

                time.sleep(0.02)

            if not collision and not self.control_panel.should_skip:
                self.control_panel.set_result("SAFE - No collision!", False)
                print(f"\n  ✅ SAFE - Completed {steps} steps without collision!")

        except KeyboardInterrupt:
            print("\n  Demo interrupted.")
        except pygame.error as e:
            print(f"\n  Display error: {e}")
        finally:
            try:
                env.close()
            except:
                pass

        # Store result
        result = {
            "scenario": title,
            "ai_enabled": ai_enabled,
            "collision": collision,
            "steps": steps,
            "reward": total_reward,
        }
        self.results.append(result)

        # Brief pause between scenarios
        if not self.control_panel.should_stop:
            time.sleep(1)

        return result

    def print_summary(self):
        """Print comparison summary."""
        print("\n" + "=" * 70)
        print("  COMPARISON SUMMARY: AI vs No-AI Collision Avoidance")
        print("=" * 70)
        print(
            f"{'Scenario':<25} {'AI Mode':<12} {'Result':<15} {'Steps':<8} {'Reward'}"
        )
        print("-" * 70)

        for r in self.results:
            ai_str = "Enabled" if r["ai_enabled"] else "Disabled"
            result_str = "❌ COLLISION" if r["collision"] else "✅ SAFE"
            print(
                f"{r['scenario']:<25} {ai_str:<12} {result_str:<15} {r['steps']:<8} {r['reward']:.2f}"
            )

        print("=" * 70)

        # Analysis
        ai_results = [r for r in self.results if r["ai_enabled"]]
        no_ai_results = [r for r in self.results if not r["ai_enabled"]]

        ai_collisions = sum(1 for r in ai_results if r["collision"])
        no_ai_collisions = sum(1 for r in no_ai_results if r["collision"])

        if ai_results:
            print(
                f"\n  AI Enabled:  {len(ai_results) - ai_collisions}/{len(ai_results)} scenarios safe"
            )
        if no_ai_results:
            print(
                f"  AI Disabled: {len(no_ai_results) - no_ai_collisions}/{len(no_ai_results)} scenarios safe"
            )
        print(
            "\n  Conclusion: AI collision avoidance significantly reduces crash risk!"
        )
        print("=" * 70)

    def run(self, scenarios: list):
        """Run all scenarios."""
        # Create control panel
        self.control_panel.create_window()

        try:
            for env_name, ai_enabled in scenarios:
                if self.control_panel.should_stop:
                    break
                result = self.run_scenario(env_name, ai_enabled)
                if result is None:
                    break
        finally:
            self.control_panel.destroy()

        # Print summary
        if self.results:
            self.print_summary()


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  VISUAL AI COLLISION AVOIDANCE DEMO")
    print("  Using HighwayEnv Simulator")
    print("=" * 60)
    print("\n  A control panel will appear for easy demo control.")
    print("  Keyboard shortcuts also work in the simulation window.\n")

    # Parse arguments
    scenario_type = sys.argv[1].lower() if len(sys.argv) > 1 else "all"

    # Map scenario types to environment names
    env_map = {
        "highway": "highway-v0",
        "intersection": "intersection-v0",
        "merge": "merge-v0",
    }

    if scenario_type == "all":
        scenarios = [
            ("highway-v0", True),
            ("highway-v0", False),
            ("intersection-v0", True),
            ("intersection-v0", False),
            ("merge-v0", True),
            ("merge-v0", False),
        ]
    else:
        env_name = env_map.get(scenario_type, "highway-v0")
        scenarios = [
            (env_name, True),
            (env_name, False),
        ]

    # Run demo
    demo = CollisionAvoidanceDemo()
    demo.run(scenarios)

    pygame.quit()
    print("\nDemo complete! Thank you for watching.")


if __name__ == "__main__":
    main()
