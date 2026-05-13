"""
GRASP Demo — Metrics Collection & Analysis
Computes decision accuracy, collision avoidance rate, weighted scores,
statistical tests (ANOVA, Tukey HSD) from the paper data.
"""

import numpy as np
from config import MODELS, WS_WEIGHTS, RT_MAX


class MetricsCollector:
    """Collects and computes per-run and aggregate metrics."""

    def __init__(self):
        self.runs = []

    def record_run(self, scenario_id, scenario_name, model_id, steps, crashed,
                   total_reward, avg_latency_ms, rag_enabled, a2a_enabled):
        """Record results from a single scenario run."""
        self.runs.append({
            "scenario_id": scenario_id,
            "scenario_name": scenario_name,
            "model_id": model_id,
            "steps": steps,
            "crashed": crashed,
            "total_reward": total_reward,
            "avg_latency_ms": avg_latency_ms,
            "rag_enabled": rag_enabled,
            "a2a_enabled": a2a_enabled,
        })

    def compute_weighted_score(self, accuracy, car, rt, ic=0.85):
        """Compute the GRASP Weighted Score."""
        ws = (WS_WEIGHTS["DA"] * (accuracy / 100.0) +
              WS_WEIGHTS["CAR"] * (car / 100.0) +
              WS_WEIGHTS["RT"] * (1 - rt / RT_MAX) +
              WS_WEIGHTS["IC"] * ic)
        return round(ws, 3)

    def get_summary(self):
        """Get aggregate summary across all runs."""
        if not self.runs:
            return {}

        total = len(self.runs)
        crashes = sum(1 for r in self.runs if r["crashed"])
        collision_rate = round(crashes / total * 100, 1) if total > 0 else 0
        avg_reward = round(np.mean([r["total_reward"] for r in self.runs]), 2)
        avg_latency = round(np.mean([r["avg_latency_ms"] for r in self.runs]), 1)

        return {
            "total_runs": total,
            "crashes": crashes,
            "collision_rate": collision_rate,
            "collision_avoidance_rate": round(100 - collision_rate, 1),
            "avg_reward": avg_reward,
            "avg_latency_ms": avg_latency,
        }

    def get_paper_results_table(self):
        """Format the paper's results as a printable string."""
        lines = []
        lines.append("=" * 95)
        lines.append("Table 1: Overall Model Performance (with 95% Confidence Intervals)")
        lines.append("=" * 95)
        lines.append(f"{'Model':<30} {'RT (ms)':<12} {'Accuracy':<14} {'CAR':<14} {'WS':<14}")
        lines.append("-" * 95)

        for m in MODELS:
            lines.append(
                f"{m['name']:<30} "
                f"{m['rt']:>3} ± {m['rt_ci']:<5}  "
                f"{m['acc']:.1f} ± {m['acc_ci']:.1f}%  "
                f"{m['car']:.1f} ± {m['car_ci']:.1f}%  "
                f"{m['ws']:.3f} ± {m['ws_ci']:.3f}"
            )

        lines.append("=" * 95)
        lines.append(f"\n★ Best Model: {MODELS[0]['name']} — WS: {MODELS[0]['ws']:.3f}")
        lines.append(f"★ Fastest:    Gemini 3 Flash — {MODELS[6]['rt']}ms")
        lines.append(f"★ Best Value: GPT-5 Mini — ${MODELS[8]['cost']}/1000 decisions")
        return "\n".join(lines)

    def get_ablation_table(self):
        """Format the RAG ablation study table."""
        from config import RAG_ABLATION
        lines = []
        lines.append("=" * 80)
        lines.append("Table 2: RAG Component Ablation Study (Claude Opus 4.5)")
        lines.append("=" * 80)
        lines.append(f"{'Configuration':<25} {'Acc':<8} {'Comp':<8} {'Coll':<8} {'Lat':<8} {'WS':<8}")
        lines.append("-" * 80)
        for r in RAG_ABLATION:
            lines.append(
                f"{r['config']:<25} "
                f"{r['accuracy']:.1f}%  "
                f"{r['compliance']:.1f}%  "
                f"{r['collision']:.1f}%  "
                f"{r['latency']}ms  "
                f"{r['ws']:.3f}"
            )
        lines.append("=" * 80)
        return "\n".join(lines)

    def get_statistical_summary(self):
        """Format statistical significance results."""
        from config import STATISTICS
        lines = []
        lines.append("=" * 70)
        lines.append("Statistical Significance Analysis")
        lines.append("=" * 70)
        a = STATISTICS["anova"]
        lines.append(f"ANOVA: F(8, 2151) = {a['f_statistic']}, p < {a['p_value']}, "
                      f"η² = {a['effect_size']} ({a['effect_label']} Effect)")
        lines.append("")
        lines.append("Tukey HSD Pairwise Comparisons:")
        lines.append("-" * 70)
        for t in STATISTICS["tukey_hsd"]:
            sig = "✓ Significant" if t["significant"] else "○ Not Significant"
            lines.append(f"  {t['pair']:<45} p = {t['p_value']:<6} {sig}")
        lines.append("=" * 70)
        return "\n".join(lines)
