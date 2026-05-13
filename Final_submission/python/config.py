"""
GRASP Demo — Central Configuration
All values from the research paper. 100% deterministic.
"""

import os

# ── Output directory ──────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Paper Metadata ────────────────────────────────────────────
TITLE = "GRASP"
SUBTITLE = ("A Scalable RAG-Enhanced Multi-LLM Architecture "
            "for Intention-Aware Autonomous Vehicle Decision-Making")
AUTHORS = ["Sudeep Aryan Gaddameedi", "Mohit Garg", "Eric Gyamfi"]
INSTITUTION = "School of Computing, National College of Ireland, Dublin, Ireland"

# ── Weighted Score Formula Constants ──────────────────────────
WS_WEIGHTS = {"DA": 0.35, "CAR": 0.30, "RT": 0.20, "IC": 0.15}
RT_MAX = 800  # ms

# ── Key Statistics ────────────────────────────────────────────
KEY_STATS = {
    "collision_reduction": 91,
    "best_weighted_score": 0.945,
    "regulatory_compliance": 98.2,
    "models_evaluated": 9,
    "scenarios_tested": 59,
    "total_trials": 2160,
}

# ── 9 Models (Table 1) ───────────────────────────────────────
MODELS = [
    {"id": "claude_opus",   "name": "Claude Opus 4.5 + RAG",   "family": "Anthropic", "tier": "premium", "has_rag": True,  "rt": 195, "rt_ci": 12, "acc": 96.8, "acc_ci": 1.0, "car": 99.6, "car_ci": 0.4, "ws": 0.945, "ws_ci": 0.010, "cost": 3.45, "value": 2.81,  "color": "#7c3aed"},
    {"id": "claude_sonnet", "name": "Claude Sonnet 4.0 + RAG",  "family": "Anthropic", "tier": "premium", "has_rag": True,  "rt": 480, "rt_ci": 32, "acc": 96.2, "acc_ci": 1.1, "car": 98.5, "car_ci": 0.7, "ws": 0.932, "ws_ci": 0.011, "cost": 2.80, "value": 3.44,  "color": "#8b5cf6"},
    {"id": "gpt5_pro",      "name": "GPT-5 Pro + RAG",          "family": "OpenAI",    "tier": "premium", "has_rag": True,  "rt": 380, "rt_ci": 26, "acc": 95.8, "acc_ci": 1.3, "car": 97.8, "car_ci": 0.9, "ws": 0.928, "ws_ci": 0.013, "cost": 3.20, "value": 2.99,  "color": "#10b981"},
    {"id": "gemini_ultra",  "name": "Gemini 3 Ultra + RAG",     "family": "Google",    "tier": "premium", "has_rag": True,  "rt": 420, "rt_ci": 28, "acc": 95.5, "acc_ci": 1.4, "car": 97.5, "car_ci": 1.0, "ws": 0.925, "ws_ci": 0.014, "cost": 2.90, "value": 3.29,  "color": "#3b82f6"},
    {"id": "gemini_pro",    "name": "Gemini 3 Pro + RAG",       "family": "Google",    "tier": "mid",     "has_rag": True,  "rt": 620, "rt_ci": 41, "acc": 94.8, "acc_ci": 1.4, "car": 96.8, "car_ci": 1.0, "ws": 0.918, "ws_ci": 0.015, "cost": 1.50, "value": 6.32,  "color": "#60a5fa"},
    {"id": "gpt5_turbo",    "name": "GPT-5 Turbo + RAG",        "family": "OpenAI",    "tier": "mid",     "has_rag": True,  "rt": 280, "rt_ci": 19, "acc": 94.2, "acc_ci": 1.5, "car": 96.2, "car_ci": 1.1, "ws": 0.912, "ws_ci": 0.016, "cost": 1.20, "value": 7.60,  "color": "#34d399"},
    {"id": "gemini_flash",  "name": "Gemini 3 Flash",           "family": "Google",    "tier": "budget",  "has_rag": False, "rt": 95,  "rt_ci": 8,  "acc": 92.5, "acc_ci": 1.7, "car": 94.5, "car_ci": 1.4, "ws": 0.905, "ws_ci": 0.018, "cost": 0.22, "value": 42.05, "color": "#93c5fd"},
    {"id": "claude_haiku",  "name": "Claude Haiku 4.0",         "family": "Anthropic", "tier": "budget",  "has_rag": False, "rt": 165, "rt_ci": 12, "acc": 91.8, "acc_ci": 1.8, "car": 93.2, "car_ci": 1.6, "ws": 0.898, "ws_ci": 0.019, "cost": 0.15, "value": 59.87, "color": "#c4b5fd"},
    {"id": "gpt5_mini",     "name": "GPT-5 Mini",               "family": "OpenAI",    "tier": "budget",  "has_rag": False, "rt": 220, "rt_ci": 15, "acc": 90.5, "acc_ci": 1.9, "car": 92.0, "car_ci": 1.7, "ws": 0.888, "ws_ci": 0.020, "cost": 0.18, "value": 50.28, "color": "#6ee7b7"},
]

# ── Response Time Distribution (Figure 4) ────────────────────
RT_DISTRIBUTION = [
    {"id": "claude_opus",   "min": 150, "mean": 195, "p95": 240, "p99": 280},
    {"id": "claude_sonnet", "min": 380, "mean": 480, "p95": 560, "p99": 620},
    {"id": "gpt5_pro",      "min": 300, "mean": 380, "p95": 450, "p99": 510},
    {"id": "gemini_ultra",  "min": 340, "mean": 420, "p95": 500, "p99": 560},
    {"id": "gemini_pro",    "min": 500, "mean": 620, "p95": 720, "p99": 790},
    {"id": "gpt5_turbo",    "min": 220, "mean": 280, "p95": 340, "p99": 380},
    {"id": "gemini_flash",  "min": 70,  "mean": 95,  "p95": 130, "p99": 155},
    {"id": "claude_haiku",  "min": 120, "mean": 165, "p95": 210, "p99": 245},
    {"id": "gpt5_mini",     "min": 170, "mean": 220, "p95": 275, "p99": 310},
]

# ── Accuracy by Complexity (Figure 2) ─────────────────────────
COMPLEXITY_LEVELS = ["Simple", "Moderate", "Complex", "Critical"]
ACCURACY_BY_COMPLEXITY = {
    "claude_opus":   [99.2, 98.0, 96.1, 95.2],
    "claude_sonnet": [98.8, 97.5, 95.5, 94.5],
    "gpt5_pro":      [98.5, 97.0, 95.0, 93.8],
    "gemini_ultra":  [98.2, 96.8, 94.8, 93.5],
    "gemini_pro":    [97.8, 96.2, 94.0, 92.5],
    "gpt5_turbo":    [97.5, 95.8, 93.5, 91.8],
    "gemini_flash":  [96.0, 94.0, 91.5, 89.5],
    "claude_haiku":  [95.5, 93.5, 90.8, 88.2],
    "gpt5_mini":     [95.0, 92.5, 89.5, 86.5],
}

# ── Intention Sharing (Figure 3) ──────────────────────────────
INTENTION_SHARING = {
    "scenarios": [
        "2-Car\nIntersection", "3-Car\nIntersection", "4-Car\nIntersection",
        "Highway\nMerge", "T-Junction", "Pedestrian\nCrossing",
        "Aggressive\nDriver", "Emergency\nResponse"
    ],
    "without_a2a": [3.2, 5.8, 8.5, 4.1, 3.8, 2.5, 6.2, 4.5],
    "with_a2a":    [0.3, 0.5, 0.8, 0.4, 0.3, 0.2, 0.5, 0.4],
    "avg_reduction": 91.1,
}

# ── RAG Ablation (Table 2) ───────────────────────────────────
RAG_ABLATION = [
    {"config": "Baseline (No RAG)",      "accuracy": 91.0, "compliance": 89.2, "collision": 4.2, "latency": 150, "ws": 0.878},
    {"config": "+ Traffic Regulations",   "accuracy": 93.5, "compliance": 95.8, "collision": 2.8, "latency": 168, "ws": 0.901},
    {"config": "+ Historical Scenarios",  "accuracy": 94.2, "compliance": 94.1, "collision": 2.1, "latency": 175, "ws": 0.912},
    {"config": "+ HD Map Context",        "accuracy": 95.1, "compliance": 96.3, "collision": 1.5, "latency": 182, "ws": 0.928},
    {"config": "Full RAG Pipeline",       "accuracy": 96.8, "compliance": 98.2, "collision": 0.4, "latency": 195, "ws": 0.945},
]

# ── Statistical Significance ─────────────────────────────────
STATISTICS = {
    "anova": {"f_statistic": 45.23, "p_value": 0.001, "effect_size": 0.34, "effect_label": "Large"},
    "tukey_hsd": [
        {"pair": "Claude Opus 4.5 vs Claude Sonnet 4.0", "p_value": 0.92, "significant": False},
        {"pair": "Claude Opus 4.5 vs GPT-5 Pro",         "p_value": 0.04, "significant": True},
        {"pair": "Claude Opus 4.5 vs Gemini 3 Flash",    "p_value": 0.001, "significant": True},
        {"pair": "Claude Sonnet 4.0 vs GPT-5 Pro",       "p_value": 0.08, "significant": False},
        {"pair": "GPT-5 Pro vs Gemini 3 Ultra",          "p_value": 0.15, "significant": False},
        {"pair": "Gemini 3 Ultra vs Gemini 3 Flash",     "p_value": 0.001, "significant": True},
    ],
}

# ── 8 Test Scenarios ──────────────────────────────────────────
SCENARIOS = [
    {"id": 1, "name": "2-Car Intersection",  "complexity": "Simple",   "vehicles": 2, "env": "intersection-v0",
     "description": "Two vehicles approach a four-way intersection from perpendicular directions."},
    {"id": 2, "name": "3-Car Intersection",  "complexity": "Moderate", "vehicles": 3, "env": "intersection-v0",
     "description": "Three vehicles converge at an intersection with contested right-of-way."},
    {"id": 3, "name": "4-Car Coordinated",   "complexity": "Complex",  "vehicles": 4, "env": "intersection-v0",
     "description": "Four vehicles navigate through an intersection simultaneously."},
    {"id": 4, "name": "Highway Merge",       "complexity": "Moderate", "vehicles": 3, "env": "merge-v0",
     "description": "A vehicle merges onto a highway with traffic in the target lane."},
    {"id": 5, "name": "T-Junction Merge",    "complexity": "Moderate", "vehicles": 3, "env": "roundabout-v0",
     "description": "Traffic merging from a side road into a main road T-junction."},
    {"id": 6, "name": "Pedestrian Crossing",  "complexity": "Critical", "vehicles": 2, "env": "intersection-v0",
     "description": "Vehicles approach a crosswalk with an active pedestrian crossing."},
    {"id": 7, "name": "Aggressive Driver",   "complexity": "Critical", "vehicles": 3, "env": "highway-v0",
     "description": "An aggressive vehicle makes unpredictable manoeuvres near other traffic."},
    {"id": 8, "name": "Emergency Response",  "complexity": "Critical", "vehicles": 4, "env": "highway-v0",
     "description": "An emergency vehicle with active sirens requires right-of-way from traffic."},
]

# ── Highway-Env configurations per scenario type ─────────────
ENV_CONFIGS = {
    "intersection-v0": {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 8,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": False,
        },
        "action": {"type": "DiscreteMetaAction"},
        "duration": 45,
        "destination": "o1",
        "initial_vehicle_count": 3,
        "spawn_probability": 0.6,
        "screen_width": 800,
        "screen_height": 800,
        "scaling": 5.5,
        "simulation_frequency": 15,
        "policy_frequency": 5,
    },
    "highway-v0": {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 8,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": False,
        },
        "action": {"type": "DiscreteMetaAction"},
        "lanes_count": 4,
        "vehicles_count": 15,
        "duration": 60,
        "collision_reward": -1,
        "high_speed_reward": 0.4,
        "right_lane_reward": 0.1,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "screen_width": 800,
        "screen_height": 250,
        "scaling": 5.5,
    },
    "merge-v0": {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 8,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": False,
        },
        "action": {"type": "DiscreteMetaAction"},
        "duration": 40,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "screen_width": 800,
        "screen_height": 250,
        "scaling": 5.5,
    },
    "roundabout-v0": {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 8,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": False,
        },
        "action": {"type": "DiscreteMetaAction"},
        "duration": 45,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "screen_width": 800,
        "screen_height": 800,
        "scaling": 5.5,
    },
}

# ── A2A Message Templates ────────────────────────────────────
A2A_MESSAGES = [
    {
        "from": "EGO",
        "to": "Vehicle-B",
        "action": "YIELD",
        "confidence": 0.94,
        "reasoning": "Vehicle-B approaching from right. Right-of-way rule applies. Decelerating.",
        "chain": [
            "Perception: Vehicle-B at 45m, 40km/h, heading 270°",
            "RAG: Right-of-way rule REG-001 applies",
            "Decision: YIELD with confidence 0.94",
        ],
    },
    {
        "from": "Vehicle-B",
        "to": "EGO",
        "action": "PROCEED",
        "confidence": 0.97,
        "reasoning": "EGO confirmed yield. Proceeding through intersection with caution.",
        "chain": [
            "Received YIELD from EGO",
            "Path clear, no additional conflicts",
            "Decision: PROCEED with confidence 0.97",
        ],
    },
]

# ── Plotting Style ────────────────────────────────────────────
PLOT_STYLE = {
    "bg_color": "#0a0f1e",
    "text_color": "#e8ecf4",
    "grid_color": "#1a2040",
    "accent_blue": "#00d4ff",
    "accent_green": "#00ff88",
    "accent_amber": "#ffaa00",
    "accent_red": "#ff4757",
    "accent_purple": "#7c3aed",
    "font_family": "sans-serif",
}
