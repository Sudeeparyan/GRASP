"""
Metrics Collection and Tracking
Monitors cooperative performance and other training metrics.
"""

import numpy as np
from typing import Dict, List
from collections import defaultdict


class MetricsCollector:
    """
    Collects and tracks metrics during training and evaluation.

    Paper Reference: Section VI - Evaluation Metrics
    - Cooperative Rate: % time vehicles in same lane/formation
    - Average Speed
    - Collision Rate
    - Lane Change Frequency
    """

    def __init__(self):
        """Initialize metrics collector"""
        self.reset()

    def reset(self):
        """Reset all metrics"""
        self.episode_returns = []
        self.episode_lengths = []
        self.cooperative_rates = []
        self.average_speeds = []
        self.collision_counts = []
        self.lane_change_counts = []
        self.fairness_scores = []

        # Per-episode tracking
        self.current_episode_return = 0.0
        self.current_episode_length = 0
        self.current_same_lane_steps = 0
        self.current_total_steps = 0
        self.current_speeds = []
        self.current_lane_changes = [0, 0]
        self.prev_lanes = [None, None]

    def update_step(
        self,
        rewards: Dict[int, float],
        observations: Dict[int, Dict],
        actions: Dict[int, int],
        infos: Dict[int, Dict],
    ):
        """
        Update metrics for one step.

        Args:
            rewards: Rewards for each agent
            observations: Observations for each agent
            actions: Actions taken
            infos: Additional info (crashes, etc.)
        """
        # Accumulate return
        self.current_episode_return += sum(rewards.values()) / len(rewards)
        self.current_episode_length += 1
        self.current_total_steps += 1

        # Track cooperative behavior
        # (Simplified: would need actual lane info from environment)
        # For now, track if agents took similar actions
        if len(set(actions.values())) == 1:  # Same action
            self.current_same_lane_steps += 1

        # Track speeds
        # (Would extract from observations in full implementation)

        # Track lane changes
        for agent_id in range(len(actions)):
            if actions[agent_id] in [0, 1]:  # Left or Right
                self.current_lane_changes[agent_id] += 1

    def end_episode(self, final_infos: Dict[int, Dict] = None):
        """
        Mark episode end and compute episode metrics.

        Args:
            final_infos: Final info dict from environment
        """
        # Store episode return
        self.episode_returns.append(self.current_episode_return)
        self.episode_lengths.append(self.current_episode_length)

        # Compute cooperative rate
        if self.current_total_steps > 0:
            coop_rate = self.current_same_lane_steps / self.current_total_steps
            self.cooperative_rates.append(coop_rate)

        # Average speed
        if len(self.current_speeds) > 0:
            avg_speed = np.mean(self.current_speeds)
            self.average_speeds.append(avg_speed)

        # Lane changes
        total_lane_changes = sum(self.current_lane_changes)
        self.lane_change_counts.append(total_lane_changes)

        # Collisions
        if final_infos is not None:
            collisions = sum(
                info.get("crashed", False) for info in final_infos.values()
            )
            self.collision_counts.append(collisions)

        # Reset episode tracking
        self.current_episode_return = 0.0
        self.current_episode_length = 0
        self.current_same_lane_steps = 0
        self.current_total_steps = 0
        self.current_speeds = []
        self.current_lane_changes = [0, 0]

    def get_episode_metrics(self) -> Dict[str, float]:
        """
        Get metrics for recent episodes.

        Returns:
            Dictionary of metric averages
        """
        n = min(100, len(self.episode_returns))  # Last 100 episodes

        if n == 0:
            return {}

        return {
            "episode_return": np.mean(self.episode_returns[-n:]),
            "episode_length": np.mean(self.episode_lengths[-n:]),
            "cooperative_rate": (
                np.mean(self.cooperative_rates[-n:]) if self.cooperative_rates else 0.0
            ),
            "average_speed": (
                np.mean(self.average_speeds[-n:]) if self.average_speeds else 0.0
            ),
            "collision_rate": (
                np.mean(self.collision_counts[-n:]) / n
                if self.collision_counts
                else 0.0
            ),
            "lane_changes_per_episode": (
                np.mean(self.lane_change_counts[-n:])
                if self.lane_change_counts
                else 0.0
            ),
        }

    def get_all_returns(self) -> np.ndarray:
        """Get all episode returns"""
        return np.array(self.episode_returns)

    def print_summary(self, window: int = 100):
        """
        Print summary statistics.

        Args:
            window: Number of recent episodes to summarize
        """
        metrics = self.get_episode_metrics()

        print("\n" + "=" * 60)
        print(f"Metrics Summary (last {window} episodes)")
        print("=" * 60)

        for key, value in metrics.items():
            print(f"{key:30s}: {value:10.4f}")

        print("=" * 60 + "\n")


class CooperativeMetrics:
    """
    Specialized metrics for cooperative behavior analysis.
    """

    def __init__(self):
        """Initialize cooperative metrics"""
        self.formation_times = []
        self.formation_breaks = []
        self.simultaneous_actions = []
        self.leader_follower_ratio = []

    def update(
        self,
        agent_lanes: List[int],
        agent_positions: List[np.ndarray],
        actions: Dict[int, int],
        expected_gap: float = 20.0,
    ):
        """
        Update cooperative metrics.

        Args:
            agent_lanes: Current lanes of agents
            agent_positions: Positions of agents
            actions: Actions taken
            expected_gap: Expected gap between vehicles
        """
        # Check if in formation (same lane, correct gap)
        same_lane = agent_lanes[0] == agent_lanes[1]

        if len(agent_positions) == 2:
            gap = np.linalg.norm(agent_positions[0] - agent_positions[1])
            correct_gap = abs(gap - expected_gap) < 5.0  # 5m tolerance
            in_formation = same_lane and correct_gap
            self.formation_times.append(int(in_formation))

        # Check simultaneous actions (fairness indicator)
        simultaneous = actions[0] != 2 and actions[1] != 2  # Both not idle
        self.simultaneous_actions.append(int(simultaneous))

    def get_metrics(self) -> Dict[str, float]:
        """Get cooperative metrics"""
        return {
            "formation_rate": (
                np.mean(self.formation_times) if self.formation_times else 0.0
            ),
            "simultaneous_action_rate": (
                np.mean(self.simultaneous_actions) if self.simultaneous_actions else 0.0
            ),
        }
