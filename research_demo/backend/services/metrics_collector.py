"""
Metrics Collector for evaluation and comparison
"""

import time
from typing import Dict, List, Any
from collections import defaultdict
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ModelMetrics:
    """Metrics for a single model"""

    total_decisions: int = 0
    successful_decisions: int = 0
    total_response_time_ms: float = 0.0
    response_times: List[float] = field(default_factory=list)
    collision_count: int = 0
    coordination_scores: List[float] = field(default_factory=list)
    intention_clarity_scores: List[float] = field(default_factory=list)


class MetricsCollector:
    """
    Collects and aggregates metrics for model comparison
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics"""
        self.model_metrics: Dict[str, ModelMetrics] = defaultdict(ModelMetrics)
        self.total_simulations = 0
        self.start_time = time.time()

    def record_decision(
        self,
        model: str,
        response_time_ms: float,
        success: bool,
        collision: bool = False,
        coordination_score: float = None,
        intention_clarity: float = None,
    ):
        """
        Record a single decision result

        Args:
            model: Model identifier
            response_time_ms: Response time in milliseconds
            success: Whether decision was successful
            collision: Whether collision occurred
            coordination_score: Quality of coordination (0-1)
            intention_clarity: Clarity of communicated intentions (0-1)
        """
        metrics = self.model_metrics[model]
        metrics.total_decisions += 1

        if success:
            metrics.successful_decisions += 1

        metrics.total_response_time_ms += response_time_ms
        metrics.response_times.append(response_time_ms)

        if collision:
            metrics.collision_count += 1

        if coordination_score is not None:
            metrics.coordination_scores.append(coordination_score)

        if intention_clarity is not None:
            metrics.intention_clarity_scores.append(intention_clarity)

    def record_simulation(
        self,
        model: str,
        collision: bool,
        coordination_score: float,
        intention_clarity: float,
    ):
        """Record a complete simulation result"""
        self.total_simulations += 1

        metrics = self.model_metrics[model]

        if collision:
            metrics.collision_count += 1

        metrics.coordination_scores.append(coordination_score)
        metrics.intention_clarity_scores.append(intention_clarity)

    def get_model_summary(self, model: str) -> Dict[str, float]:
        """Get summary statistics for a single model"""
        metrics = self.model_metrics[model]

        if metrics.total_decisions == 0:
            return {
                "total_decisions": 0,
                "success_rate": 0.0,
                "avg_response_time_ms": 0.0,
                "collision_rate": 0.0,
                "avg_coordination_score": 0.0,
                "avg_intention_clarity": 0.0,
            }

        return {
            "total_decisions": metrics.total_decisions,
            "success_rate": metrics.successful_decisions / metrics.total_decisions,
            "avg_response_time_ms": metrics.total_response_time_ms
            / metrics.total_decisions,
            "p95_response_time_ms": (
                np.percentile(metrics.response_times, 95)
                if metrics.response_times
                else 0.0
            ),
            "p99_response_time_ms": (
                np.percentile(metrics.response_times, 99)
                if metrics.response_times
                else 0.0
            ),
            "collision_rate": metrics.collision_count / metrics.total_decisions,
            "avg_coordination_score": (
                np.mean(metrics.coordination_scores)
                if metrics.coordination_scores
                else 0.0
            ),
            "avg_intention_clarity": (
                np.mean(metrics.intention_clarity_scores)
                if metrics.intention_clarity_scores
                else 0.0
            ),
        }

    def get_summary(self) -> Dict[str, Any]:
        """Get overall summary across all models"""

        total_decisions = sum(m.total_decisions for m in self.model_metrics.values())
        total_collisions = sum(m.collision_count for m in self.model_metrics.values())

        all_response_times = []
        all_coordination_scores = []
        all_intention_clarity = []

        for m in self.model_metrics.values():
            all_response_times.extend(m.response_times)
            all_coordination_scores.extend(m.coordination_scores)
            all_intention_clarity.extend(m.intention_clarity_scores)

        return {
            "collision_rate": total_collisions / max(total_decisions, 1),
            "avg_response_time_ms": (
                np.mean(all_response_times) if all_response_times else 0.0
            ),
            "coordination_score": (
                np.mean(all_coordination_scores) if all_coordination_scores else 0.0
            ),
            "intention_clarity": (
                np.mean(all_intention_clarity) if all_intention_clarity else 0.0
            ),
            "total_simulations": self.total_simulations,
            "model_breakdown": {
                model: self.get_model_summary(model)
                for model in self.model_metrics.keys()
            },
        }

    def get_comparison_table(self) -> Dict[str, Dict[str, float]]:
        """
        Get comparison table matching research paper format

        Returns metrics similar to Table 1 in the research paper
        """
        results = {}

        for model in self.model_metrics.keys():
            summary = self.get_model_summary(model)

            # Calculate weighted score (similar to paper)
            accuracy = 1.0 - summary["collision_rate"]
            response_factor = 1.0 / (1.0 + summary["avg_response_time_ms"] / 1000.0)
            coordination = summary["avg_coordination_score"]

            weighted_score = 0.4 * accuracy + 0.3 * response_factor + 0.3 * coordination

            results[model] = {
                "avg_response_ms": round(summary["avg_response_time_ms"], 1),
                "accuracy": round(accuracy * 100, 1),
                "collision_avoidance": round((1 - summary["collision_rate"]) * 100, 1),
                "weighted_score": round(weighted_score, 3),
            }

        return results
