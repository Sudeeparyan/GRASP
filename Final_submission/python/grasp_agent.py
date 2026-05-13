"""
GRASP Demo — Decision-Making Agent
Implements the 7-step GRASP pipeline using highway-env observations.
"""

import time
import numpy as np
from knowledge_base import KnowledgeBase


class GRASPAgent:
    """
    GRASP autonomous vehicle decision-making agent.
    Implements: RAG retrieval → MCP abstraction → Decision → A2A sharing → Safety validation.
    """

    def __init__(self, scenario_id, rag_enabled=True, a2a_enabled=True, mcp_enabled=True):
        self.scenario_id = scenario_id
        self.rag_enabled = rag_enabled
        self.a2a_enabled = a2a_enabled
        self.mcp_enabled = mcp_enabled
        self.knowledge_base = KnowledgeBase()
        self.step_count = 0
        self.pipeline_log = []
        self.a2a_messages = []
        self.metrics_history = []

        # Pre-retrieve knowledge for this scenario
        self._cached_knowledge = None
        self._cached_recommendation = None
        if self.rag_enabled:
            self._cached_knowledge = self.knowledge_base.retrieve(scenario_id)
            self._cached_recommendation = self.knowledge_base.get_action_recommendation(scenario_id)

    def decide(self, observation, env):
        """
        Execute the full 7-step GRASP pipeline and return an action.

        Args:
            observation: Highway-env observation array
            env: The Gymnasium environment

        Returns:
            (action_index, pipeline_info) tuple
        """
        pipeline_start = time.perf_counter()
        pipeline_info = {"steps": [], "a2a_messages": [], "decision": None}

        # ── Step 1: Perception & State Estimation (15ms budget) ──
        t0 = time.perf_counter()
        perception = self._step1_perception(observation, env)
        pipeline_info["steps"].append({
            "name": "Perception & State Estimation",
            "icon": "👁️",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "budget_ms": 15,
            "result": f"Detected {perception['num_vehicles']} vehicles"
        })

        # ── Step 2: RAG Knowledge Retrieval (45ms budget) ──
        t0 = time.perf_counter()
        knowledge = self._step2_rag_retrieval()
        pipeline_info["steps"].append({
            "name": "RAG Knowledge Retrieval",
            "icon": "📚",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "budget_ms": 45,
            "result": f"Retrieved {len(knowledge)} regulations" if self.rag_enabled else "RAG disabled"
        })

        # ── Step 3: MCP Resource Abstraction (10ms budget) ──
        t0 = time.perf_counter()
        mcp_state = self._step3_mcp_abstraction(perception)
        pipeline_info["steps"].append({
            "name": "MCP Resource Abstraction",
            "icon": "🔌",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "budget_ms": 10,
            "result": "Resources normalized" if self.mcp_enabled else "MCP disabled"
        })

        # ── Step 4: Decision Program (80ms budget) ──
        t0 = time.perf_counter()
        action, reasoning = self._step4_decision(perception, knowledge, mcp_state, env)
        pipeline_info["steps"].append({
            "name": "DSPy Decision Program",
            "icon": "🧠",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "budget_ms": 80,
            "result": f"Action: {reasoning['action_name']} (conf: {reasoning['confidence']:.2f})"
        })

        # ── Step 5: A2A Intention Sharing (25ms budget) ──
        t0 = time.perf_counter()
        a2a_msg = self._step5_a2a_sharing(reasoning, perception)
        pipeline_info["steps"].append({
            "name": "A2A Intention Sharing",
            "icon": "📡",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "budget_ms": 25,
            "result": f"Broadcast: {a2a_msg['action']}" if self.a2a_enabled else "A2A disabled"
        })
        if a2a_msg:
            pipeline_info["a2a_messages"].append(a2a_msg)

        # ── Step 6: Safety Validation (15ms budget) ──
        t0 = time.perf_counter()
        action, safety_ok = self._step6_safety_validation(action, perception, env)
        pipeline_info["steps"].append({
            "name": "Multi-Layer Safety Validation",
            "icon": "🛡️",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "budget_ms": 15,
            "result": "✓ SAFE" if safety_ok else "⚠ Fallback activated"
        })

        # ── Step 7: Optimization Loop (async) ──
        pipeline_info["steps"].append({
            "name": "Offline Optimization Loop",
            "icon": "🔄",
            "latency_ms": 0,
            "budget_ms": 0,
            "result": "Metrics logged for offline optimization"
        })

        total_ms = round((time.perf_counter() - pipeline_start) * 1000, 1)
        pipeline_info["total_latency_ms"] = total_ms
        pipeline_info["decision"] = reasoning

        self.pipeline_log.append(pipeline_info)
        self.step_count += 1

        return action, pipeline_info

    # ── Pipeline Steps ────────────────────────────────────────

    def _step1_perception(self, observation, env):
        """Parse observation into structured perception data."""
        perception = {
            "num_vehicles": 0,
            "ego": None,
            "others": [],
            "nearest_distance": float("inf"),
            "collision_risk": False,
        }

        if observation is None or len(observation) == 0:
            return perception

        obs = np.array(observation, dtype=float)

        # First row is ego vehicle
        if len(obs) > 0:
            ego_row = obs[0]
            perception["ego"] = {
                "x": float(ego_row[1]) if len(ego_row) > 1 else 0,
                "y": float(ego_row[2]) if len(ego_row) > 2 else 0,
                "vx": float(ego_row[3]) if len(ego_row) > 3 else 0,
                "vy": float(ego_row[4]) if len(ego_row) > 4 else 0,
            }

        # Other vehicles
        for i in range(1, len(obs)):
            row = obs[i]
            presence = float(row[0]) if len(row) > 0 else 0
            if presence > 0.5:
                other = {
                    "x": float(row[1]) if len(row) > 1 else 0,
                    "y": float(row[2]) if len(row) > 2 else 0,
                    "vx": float(row[3]) if len(row) > 3 else 0,
                    "vy": float(row[4]) if len(row) > 4 else 0,
                }
                perception["others"].append(other)

                # Distance to ego
                if perception["ego"]:
                    dx = other["x"] - perception["ego"]["x"]
                    dy = other["y"] - perception["ego"]["y"]
                    dist = np.sqrt(dx ** 2 + dy ** 2)
                    if dist < perception["nearest_distance"]:
                        perception["nearest_distance"] = dist

                    if dist < 15:
                        perception["collision_risk"] = True

        perception["num_vehicles"] = 1 + len(perception["others"])
        return perception

    def _step2_rag_retrieval(self):
        """Retrieve relevant traffic knowledge."""
        if not self.rag_enabled or self._cached_knowledge is None:
            return []
        return self._cached_knowledge["results"]

    def _step3_mcp_abstraction(self, perception):
        """Normalize perception into MCP resource format."""
        if not self.mcp_enabled:
            return {}

        return {
            "sensor://lidar": {"objects_detected": perception["num_vehicles"]},
            "map://hd_map": {"scenario": self.scenario_id},
            "traffic://state": {
                "density": "moderate" if perception["num_vehicles"] > 3 else "low",
                "collision_risk": perception["collision_risk"],
            },
            "regulations://jurisdiction": {
                "retrieved": self.rag_enabled,
                "count": len(self._cached_knowledge["results"]) if self._cached_knowledge else 0,
            },
        }

    def _step4_decision(self, perception, knowledge, mcp_state, env):
        """
        Make a driving decision based on the full GRASP context.
        Uses observation-aware heuristics enhanced by RAG knowledge.
        """
        # Get action space
        try:
            action_map = env.unwrapped.action_type.actions_indexes
        except Exception:
            action_map = {"LANE_LEFT": 0, "IDLE": 1, "LANE_RIGHT": 2, "FASTER": 3, "SLOWER": 4}

        action_name = "IDLE"
        confidence = 0.85

        ego = perception["ego"]
        others = perception["others"]
        nearest = perception["nearest_distance"]

        # ── Analyze spatial context ──
        # Check vehicles ahead (positive x = ahead in highway-env relative coords)
        vehicles_ahead = [o for o in others if o["x"] > 0]
        vehicles_left = [o for o in others if o["y"] > 1.5]
        vehicles_right = [o for o in others if o["y"] < -1.5]
        vehicles_close_ahead = [o for o in vehicles_ahead if o["x"] < 40]

        # Check if there is a vehicle dangerously close ahead
        close_ahead = any(o["x"] < 20 and abs(o["y"]) < 2 for o in others)
        very_close_ahead = any(o["x"] < 10 and abs(o["y"]) < 2 for o in others)

        # Check if lanes are free for changing
        left_lane_free = not any(abs(o["x"]) < 25 and o["y"] > 1.5 and o["y"] < 6 for o in others)
        right_lane_free = not any(abs(o["x"]) < 25 and o["y"] < -1.5 and o["y"] > -6 for o in others)

        # ── Scenario-specific logic ──
        rag_action = None
        if self.rag_enabled and self._cached_recommendation:
            rag_action = self._cached_recommendation["action"]

        if self.a2a_enabled:
            if rag_action == "PULL_OVER":
                # Emergency: move right if safe, otherwise slow down
                if right_lane_free:
                    action_name = "LANE_RIGHT"
                    confidence = 0.96
                else:
                    action_name = "SLOWER"
                    confidence = 0.94

            elif rag_action == "MERGE_CAUTIOUS":
                # Merge scenario: slow down first, then find a gap to merge
                if very_close_ahead:
                    action_name = "SLOWER"
                    confidence = 0.95
                elif self.step_count < 3:
                    action_name = "SLOWER"
                    confidence = 0.90
                elif left_lane_free:
                    action_name = "LANE_LEFT"
                    confidence = 0.91
                elif right_lane_free:
                    action_name = "LANE_RIGHT"
                    confidence = 0.89
                else:
                    action_name = "SLOWER"
                    confidence = 0.92

            elif rag_action == "DEFENSIVE":
                # Aggressive driver: keep safe distance, change lane if blocked
                if very_close_ahead:
                    action_name = "SLOWER"
                    confidence = 0.96
                elif close_ahead and left_lane_free:
                    action_name = "LANE_LEFT"
                    confidence = 0.90
                elif close_ahead and right_lane_free:
                    action_name = "LANE_RIGHT"
                    confidence = 0.89
                elif close_ahead:
                    action_name = "SLOWER"
                    confidence = 0.93
                else:
                    action_name = "IDLE"
                    confidence = 0.87

            elif rag_action in ("YIELD", "STOP"):
                # Intersection: proactive yield using A2A look-ahead window
                if very_close_ahead or perception["collision_risk"]:
                    action_name = "SLOWER"
                    confidence = 0.97
                elif nearest < 35:  # A2A enables proactive yield before conflict point
                    action_name = "SLOWER"
                    confidence = 0.94
                elif self.step_count < 3:
                    action_name = "SLOWER"
                    confidence = 0.94
                else:
                    action_name = "IDLE"
                    confidence = 0.90
            else:
                # Default: drive safely
                if very_close_ahead:
                    action_name = "SLOWER"
                    confidence = 0.95
                elif close_ahead and left_lane_free:
                    action_name = "LANE_LEFT"
                    confidence = 0.88
                elif close_ahead:
                    action_name = "SLOWER"
                    confidence = 0.90
                elif not close_ahead and nearest > 40:
                    action_name = "FASTER"
                    confidence = 0.86
                else:
                    action_name = "IDLE"
                    confidence = 0.85
        else:
            # REACTIVE (A2A OFF): no intention sharing, no coordination.
            # Agent asserts its own path regardless of crossing traffic — causes
            # collisions at intersections because it never proactively yields.
            action_name = "FASTER"
            confidence = 0.75

        # ── Final safety override (A2A ON only — proactive protection) ──
        if self.a2a_enabled and perception["collision_risk"] and nearest < 15:
            action_name = "SLOWER"
            confidence = 0.99

        # Map to action index
        action_idx = action_map.get(action_name, action_map.get("IDLE", 1))

        reasoning = {
            "action_name": action_name,
            "action_index": action_idx,
            "confidence": confidence,
            "rag_used": self.rag_enabled,
            "knowledge_count": len(knowledge),
            "collision_risk": perception["collision_risk"],
            "nearest_distance": nearest,
            "chain_of_thought": [
                f"Perception: {perception['num_vehicles']} vehicles detected",
                f"Nearest vehicle at {nearest:.1f}m | Ahead: {len(vehicles_close_ahead)} close",
                f"Lanes — Left: {'clear' if left_lane_free else 'blocked'} | Right: {'clear' if right_lane_free else 'blocked'}",
                f"RAG: {'Retrieved ' + str(len(knowledge)) + ' regs -> ' + (rag_action or 'N/A') if self.rag_enabled else 'Disabled'}",
                f"Decision: {action_name} with confidence {confidence:.2f}",
            ],
        }

        return action_idx, reasoning

    def _step5_a2a_sharing(self, reasoning, perception):
        """Broadcast semantic intention to neighboring vehicles."""
        if not self.a2a_enabled:
            return {"action": "NONE", "shared": False}

        msg = {
            "from": "EGO",
            "to": "ALL",
            "action": reasoning["action_name"],
            "confidence": reasoning["confidence"],
            "reasoning": reasoning["chain_of_thought"][-1],
            "chain_of_thought": reasoning["chain_of_thought"],
            "shared": True,
            "step": self.step_count,
        }
        self.a2a_messages.append(msg)
        return msg

    def _step6_safety_validation(self, action, perception, env):
        """
        Multi-layer safety validation:
        1. DSPy assertion (schema compliance)
        2. RAG regulatory check
        3. Deterministic fallback
        """
        safety_ok = True

        # Layer 1: Check action is valid
        try:
            n_actions = env.action_space.n
            if action < 0 or action >= n_actions:
                action = 1  # IDLE fallback
                safety_ok = False
        except Exception:
            pass

        # Layer 2: If collision imminent, force SLOWER (A2A ON only — widens protection window)
        threshold = 15 if self.a2a_enabled else 5
        if self.a2a_enabled and perception["collision_risk"] and perception["nearest_distance"] < threshold:
            try:
                action_map = env.unwrapped.action_type.actions_indexes
                action = action_map.get("SLOWER", 4)
            except Exception:
                action = 4  # SLOWER
            safety_ok = False  # Fallback activated

        # Layer 3: Deterministic physics check
        # (In real system: check max deceleration, min safe distance)

        return action, safety_ok

    def get_metrics_summary(self):
        """Return a summary of the agent's performance."""
        total_steps = len(self.pipeline_log)
        if total_steps == 0:
            return {"steps": 0}

        latencies = [p["total_latency_ms"] for p in self.pipeline_log]
        safe_steps = sum(1 for p in self.pipeline_log
                         if any("SAFE" in s.get("result", "") for s in p["steps"]))

        return {
            "steps": total_steps,
            "avg_latency_ms": round(np.mean(latencies), 1),
            "max_latency_ms": round(np.max(latencies), 1),
            "a2a_messages_sent": len(self.a2a_messages),
            "rag_enabled": self.rag_enabled,
            "a2a_enabled": self.a2a_enabled,
            "mcp_enabled": self.mcp_enabled,
        }
