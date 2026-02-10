"""
Metrics collection and analysis for simulation runs
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np


@dataclass
class SimulationMetrics:
    """Metrics for a single simulation run"""

    # Run info
    run_id: str = ""
    model: str = ""
    scenario: str = ""
    timestamp: str = ""
    duration_seconds: float = 0.0

    # Safety metrics
    collision_count: int = 0
    near_miss_count: int = 0
    min_ttc: float = float("inf")  # Minimum time-to-collision observed
    avg_ttc: float = 0.0
    safety_violations: int = 0

    # Efficiency metrics
    total_distance: float = 0.0
    avg_speed: float = 0.0
    max_speed: float = 0.0
    min_speed: float = float("inf")
    speed_variance: float = 0.0
    throughput: float = 0.0  # vehicles reaching destination per minute

    # Coordination metrics (intention sharing)
    intention_match_rate: float = 0.0  # How often intentions matched actual actions
    coordination_conflicts: int = 0
    avg_communication_delay: float = 0.0
    packet_loss_rate: float = 0.0

    # Decision metrics
    total_decisions: int = 0
    avg_decision_time_ms: float = 0.0
    decision_confidence_avg: float = 0.0

    # Action distribution
    action_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str):
        """Save metrics to JSON file"""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "SimulationMetrics":
        """Load metrics from JSON file"""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)

    def summary(self) -> str:
        """Get human-readable summary"""
        return f"""
╔═══════════════════════════════════════════════════════════════╗
║            SIMULATION METRICS SUMMARY                         ║
╠═══════════════════════════════════════════════════════════════╣
║ Run: {self.run_id[:40]:<40}  ║
║ Model: {self.model:<20} Scenario: {self.scenario:<15} ║
║ Duration: {self.duration_seconds:.1f}s                                          ║
╠═══════════════════════════════════════════════════════════════╣
║ SAFETY                                                        ║
║   Collisions: {self.collision_count:<10} Near-misses: {self.near_miss_count:<10}        ║
║   Min TTC: {self.min_ttc:.2f}s          Avg TTC: {self.avg_ttc:.2f}s                 ║
╠═══════════════════════════════════════════════════════════════╣
║ EFFICIENCY                                                    ║
║   Total Distance: {self.total_distance:.1f}m                                   ║
║   Avg Speed: {self.avg_speed:.1f} m/s    Max: {self.max_speed:.1f} m/s             ║
║   Throughput: {self.throughput:.2f} veh/min                               ║
╠═══════════════════════════════════════════════════════════════╣
║ COORDINATION                                                  ║
║   Intention Match Rate: {self.intention_match_rate*100:.1f}%                           ║
║   Coordination Conflicts: {self.coordination_conflicts:<10}                    ║
║   Avg Decision Time: {self.avg_decision_time_ms:.1f}ms                          ║
╚═══════════════════════════════════════════════════════════════╝
"""


class MetricsRecorder:
    """Records and aggregates metrics during simulation"""

    def __init__(
        self,
        run_id: Optional[str] = None,
        model: str = "",
        scenario: str = "",
        output_dir: str = "./outputs",
    ):
        self.run_id = run_id or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.model = model
        self.scenario = scenario
        self.output_dir = output_dir

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Time tracking
        self.start_time: float = 0.0
        self.end_time: float = 0.0

        # Raw data collection
        self.speed_history: List[float] = []
        self.ttc_history: List[float] = []
        self.decision_times: List[float] = []
        self.action_history: List[str] = []
        self.confidence_history: List[float] = []

        # Event counters
        self.collision_count: int = 0
        self.near_miss_count: int = 0
        self.coordination_conflicts: int = 0

        # Intention tracking
        self.total_intentions: int = 0
        self.matched_intentions: int = 0

        # Distance tracking
        self.total_distance: float = 0.0
        self.vehicles_completed: int = 0

    def start(self):
        """Start recording"""
        self.start_time = time.time()

    def stop(self):
        """Stop recording"""
        self.end_time = time.time()

    def record_step(
        self,
        speeds: List[float],
        ttcs: List[float],
        distance_delta: float,
    ):
        """Record data for a single simulation step"""
        self.speed_history.extend(speeds)
        self.ttc_history.extend([t for t in ttcs if t is not None and t > 0])
        self.total_distance += distance_delta

    def record_decision(
        self,
        decision_time_ms: float,
        action: str,
        confidence: float,
    ):
        """Record a decision event"""
        self.decision_times.append(decision_time_ms)
        self.action_history.append(action)
        self.confidence_history.append(confidence)

    def record_collision(self):
        """Record a collision event"""
        self.collision_count += 1

    def record_near_miss(self):
        """Record a near-miss event"""
        self.near_miss_count += 1

    def record_coordination_conflict(self):
        """Record when two CAVs had conflicting intentions"""
        self.coordination_conflicts += 1

    def record_intention_result(self, matched: bool):
        """Record whether an intention matched the actual action"""
        self.total_intentions += 1
        if matched:
            self.matched_intentions += 1

    def record_vehicle_completed(self):
        """Record when a vehicle reaches its destination"""
        self.vehicles_completed += 1

    def get_metrics(self) -> SimulationMetrics:
        """Calculate and return final metrics"""

        duration = (
            self.end_time - self.start_time if self.end_time > self.start_time else 0.0
        )

        # Calculate aggregates
        speeds = np.array(self.speed_history) if self.speed_history else np.array([0.0])
        ttcs = (
            np.array(self.ttc_history) if self.ttc_history else np.array([float("inf")])
        )

        # Action distribution
        action_counts = {}
        for action in self.action_history:
            action_counts[action] = action_counts.get(action, 0) + 1

        metrics = SimulationMetrics(
            run_id=self.run_id,
            model=self.model,
            scenario=self.scenario,
            timestamp=datetime.now().isoformat(),
            duration_seconds=duration,
            # Safety
            collision_count=self.collision_count,
            near_miss_count=self.near_miss_count,
            min_ttc=float(np.min(ttcs)) if len(ttcs) > 0 else float("inf"),
            avg_ttc=float(np.mean(ttcs)) if len(ttcs) > 0 else 0.0,
            # Efficiency
            total_distance=self.total_distance,
            avg_speed=float(np.mean(speeds)),
            max_speed=float(np.max(speeds)),
            min_speed=float(np.min(speeds)),
            speed_variance=float(np.var(speeds)),
            throughput=(
                self.vehicles_completed / (duration / 60) if duration > 0 else 0.0
            ),
            # Coordination
            intention_match_rate=(
                self.matched_intentions / self.total_intentions
                if self.total_intentions > 0
                else 0.0
            ),
            coordination_conflicts=self.coordination_conflicts,
            avg_decision_time_ms=(
                float(np.mean(self.decision_times)) if self.decision_times else 0.0
            ),
            # Decisions
            total_decisions=len(self.decision_times),
            decision_confidence_avg=(
                float(np.mean(self.confidence_history))
                if self.confidence_history
                else 0.0
            ),
            action_counts=action_counts,
        )

        return metrics

    def save_metrics(self, filename: Optional[str] = None):
        """Save metrics to file"""
        metrics = self.get_metrics()

        if filename is None:
            filename = f"{self.run_id}_metrics.json"

        path = os.path.join(self.output_dir, filename)
        metrics.save(path)

        return path


def compare_metrics(metrics_list: List[SimulationMetrics]) -> Dict[str, Any]:
    """
    Compare metrics across multiple runs/models

    Args:
        metrics_list: List of SimulationMetrics from different runs

    Returns:
        Comparison summary
    """

    if not metrics_list:
        return {}

    comparison = {
        "num_runs": len(metrics_list),
        "models": [m.model for m in metrics_list],
        "scenarios": [m.scenario for m in metrics_list],
        "safety_comparison": {
            "collision_counts": [m.collision_count for m in metrics_list],
            "best_safety": min(metrics_list, key=lambda m: m.collision_count).model,
            "avg_collisions": np.mean([m.collision_count for m in metrics_list]),
        },
        "efficiency_comparison": {
            "avg_speeds": [m.avg_speed for m in metrics_list],
            "best_efficiency": max(metrics_list, key=lambda m: m.avg_speed).model,
            "avg_throughput": np.mean([m.throughput for m in metrics_list]),
        },
        "coordination_comparison": {
            "intention_match_rates": [m.intention_match_rate for m in metrics_list],
            "best_coordination": max(
                metrics_list, key=lambda m: m.intention_match_rate
            ).model,
        },
        "decision_comparison": {
            "avg_decision_times": [m.avg_decision_time_ms for m in metrics_list],
            "fastest_decisions": min(
                metrics_list, key=lambda m: m.avg_decision_time_ms
            ).model,
        },
    }

    return comparison
