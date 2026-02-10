"""
Unified Decision Service
Integrates LLM, ISDT, and MAPPO models for autonomous vehicle decision-making
"""

import asyncio
import logging
import time
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from config import Config, ModelType, ScenarioType

logger = logging.getLogger(__name__)


@dataclass
class IntentionMessage:
    """Vehicle intention for broadcasting"""

    vehicle_id: str
    action: str
    confidence: float
    target_lane: Optional[int] = None
    expected_position: Optional[Dict[str, float]] = None


class UnifiedDecisionService:
    """
    Unified service for all AI decision-making models

    Supports:
    1. LLM-based decisions (GPT-4, Claude, Gemini)
    2. ISDT (Intention-aware Stackelberg Decision Transformer)
    3. MAPPO (Multi-Agent PPO with distribution-based mapping)
    """

    def __init__(self, config: Config):
        self.config = config
        self.device = config.device

        # Model instances (loaded lazily)
        self._llm_service = None
        self._isdt_agent = None
        self._mappo_agent = None

        # Model availability flags
        self.llm_available = False
        self.isdt_available = False
        self.mappo_available = False

    async def load_models(self):
        """Load all available models"""

        # Load LLM service
        try:
            from services.llm_service import LLMService

            self._llm_service = LLMService(self.config.llm)
            self.llm_available = True
            logger.info("✅ LLM service loaded")
        except Exception as e:
            logger.warning(f"⚠️ LLM service unavailable: {e}")

        # Load ISDT model
        try:
            from services.isdt_service import ISDTService

            self._isdt_agent = ISDTService(self.config.isdt, self.device)
            await self._isdt_agent.load_checkpoint()
            self.isdt_available = True
            logger.info("✅ ISDT model loaded")
        except Exception as e:
            logger.warning(f"⚠️ ISDT model unavailable: {e}")

        # Load MAPPO model
        try:
            from services.mappo_service import MAPPOService

            self._mappo_agent = MAPPOService(self.config.mappo, self.device)
            await self._mappo_agent.load_checkpoint()
            self.mappo_available = True
            logger.info("✅ MAPPO model loaded")
        except Exception as e:
            logger.warning(f"⚠️ MAPPO model unavailable: {e}")

    async def cleanup(self):
        """Cleanup resources"""
        if self._llm_service:
            await self._llm_service.cleanup()

    async def get_decision(
        self,
        vehicles: List[Dict],
        scenario: str,
        model_type,  # Accept either ModelType enum or string
        intention_sharing: bool = True,
        packet_loss_rate: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Get decision from the specified model

        Args:
            vehicles: List of vehicle states
            scenario: Scenario type
            model_type: Model to use for decision (enum or string)
            intention_sharing: Whether to use intention sharing protocol
            packet_loss_rate: Packet loss rate for V2V communication (MAPPO)

        Returns:
            Dictionary with decisions, reasoning, and coordination info
        """

        # Convert to string for consistent comparison
        model_str = (
            model_type.value if hasattr(model_type, "value") else str(model_type)
        )

        # Route to appropriate service based on model string prefix
        if model_str.startswith(("gpt", "claude", "gemini", "deepseek")):
            return await self._get_llm_decision(
                vehicles, scenario, model_str, intention_sharing
            )

        elif model_str == "isdt":
            return await self._get_isdt_decision(vehicles, scenario, intention_sharing)

        elif model_str in ["mappo", "mappo-dist"]:
            return await self._get_mappo_decision(vehicles, scenario, packet_loss_rate)

        elif model_str == "hybrid-llm-isdt":
            return await self._get_hybrid_decision(
                vehicles, scenario, intention_sharing
            )

        elif model_str == "no-ai":
            return self._get_baseline_decision(vehicles, scenario)

        else:
            # Default to LLM if model looks like an LLM model name
            logger.warning(f"Unknown model type: {model_str}, defaulting to LLM")
            return await self._get_llm_decision(
                vehicles, scenario, model_str, intention_sharing
            )

    async def _get_llm_decision(
        self,
        vehicles: List[Dict],
        scenario: str,
        model_type: str,  # Changed to accept string
        intention_sharing: bool,
    ) -> Dict[str, Any]:
        """Get decision from LLM service"""

        if not self.llm_available:
            # Fallback to heuristic
            return self._get_heuristic_decision(vehicles, scenario)

        # Build prompt for LLM
        prompt = self._build_llm_prompt(vehicles, scenario, intention_sharing)

        # Get LLM response
        response = await self._llm_service.get_decision(
            prompt=prompt,
            model=model_type,  # Pass string directly
        )

        # Parse response
        decisions = self._parse_llm_response(response, vehicles)

        return {
            "decisions": decisions,
            "reasoning": response.get("reasoning", ""),
            "coordination_info": {
                "intention_sharing": intention_sharing,
                "broadcast_messages": (
                    self._generate_intentions(decisions) if intention_sharing else []
                ),
            },
        }

    async def _get_isdt_decision(
        self,
        vehicles: List[Dict],
        scenario: str,
        intention_sharing: bool,
    ) -> Dict[str, Any]:
        """
        Get decision from ISDT (Intention-aware Stackelberg Decision Transformer)

        ISDT uses:
        1. Role-based action decomposition (9 roles from Table 1)
        2. Sequential Stackelberg coordination
        3. Latent intention conditioning
        """

        if not self.isdt_available:
            return self._get_heuristic_decision(vehicles, scenario)

        # Convert vehicles to ISDT state format
        global_state = self._build_global_state(vehicles)
        observations = self._build_observations(vehicles)

        # Get ISDT decision
        result = await self._isdt_agent.act(
            global_state=global_state,
            observations=observations,
            deterministic=True,
        )

        # Convert ISDT output to standard format
        decisions = []
        for i, vehicle in enumerate(vehicles):
            if vehicle["type"] == "CAV" and i < len(result.steering):
                steering = float(result.steering[i])
                acceleration = float(result.acceleration[i])
                role = int(result.roles[i])

                # Map role to action name
                action = self._role_to_action(role, acceleration)

                decisions.append(
                    {
                        "vehicle_id": vehicle["id"],
                        "action": action,
                        "steering": steering,
                        "acceleration": acceleration,
                        "intention": f"Role {role}: {self._get_role_name(role)}",
                        "confidence": (
                            float(np.exp(result.log_probs[i]))
                            if hasattr(result, "log_probs")
                            else 1.0
                        ),
                    }
                )

        return {
            "decisions": decisions,
            "reasoning": f"ISDT sequential Stackelberg coordination with {len(vehicles)} agents",
            "coordination_info": {
                "priority_order": (
                    result.priority_order
                    if hasattr(result, "priority_order")
                    else list(range(len(vehicles)))
                ),
                "roles": (
                    [int(r) for r in result.roles] if hasattr(result, "roles") else []
                ),
                "latent_controls": {
                    "c_steer": (
                        [float(c) for c in result.c_steer]
                        if hasattr(result, "c_steer")
                        else []
                    ),
                    "c_accel": (
                        [float(c) for c in result.c_accel]
                        if hasattr(result, "c_accel")
                        else []
                    ),
                },
            },
        }

    async def _get_mappo_decision(
        self,
        vehicles: List[Dict],
        scenario: str,
        packet_loss_rate: float,
    ) -> Dict[str, Any]:
        """
        Get decision from MAPPO (Multi-Agent PPO with distribution-based mapping)

        MAPPO uses:
        1. Distribution-based action selection (N(μ, σ²))
        2. Centralized training, decentralized execution
        3. Robust to packet loss in V2V communication
        """

        if not self.mappo_available:
            return self._get_heuristic_decision(vehicles, scenario)

        # Build state vector [v1, x1, v2, x2, ..., vn, xn]
        state = self._build_mappo_state(vehicles)

        # Apply packet loss (simulate unreliable communication)
        if packet_loss_rate > 0:
            state = self._apply_packet_loss(state, packet_loss_rate)

        # Get MAPPO decision
        actions, log_probs = await self._mappo_agent.get_action(
            state=state,
            deterministic=True,
        )

        # Convert to standard format
        decisions = []
        cav_idx = 0
        for vehicle in vehicles:
            if vehicle["type"] == "CAV":
                if cav_idx < len(actions):
                    acceleration = float(actions[cav_idx])
                    action = (
                        "accelerate"
                        if acceleration > 0.5
                        else "brake" if acceleration < -0.5 else "maintain"
                    )

                    decisions.append(
                        {
                            "vehicle_id": vehicle["id"],
                            "action": action,
                            "steering": 0.0,  # MAPPO is longitudinal control only
                            "acceleration": acceleration,
                            "intention": f"Acceleration: {acceleration:.2f} m/s²",
                            "confidence": (
                                float(np.exp(log_probs[cav_idx]))
                                if log_probs is not None
                                else 1.0
                            ),
                        }
                    )
                    cav_idx += 1

        return {
            "decisions": decisions,
            "reasoning": f"MAPPO distribution-based control with {packet_loss_rate*100:.0f}% packet loss",
            "coordination_info": {
                "packet_loss_rate": packet_loss_rate,
                "communication_reliability": 1.0 - packet_loss_rate,
            },
        }

    async def _get_hybrid_decision(
        self,
        vehicles: List[Dict],
        scenario: str,
        intention_sharing: bool,
    ) -> Dict[str, Any]:
        """
        Hybrid decision combining LLM reasoning with ISDT execution

        LLM provides high-level coordination strategy
        ISDT provides precise continuous control
        """

        # Get LLM high-level strategy
        llm_result = await self._get_llm_decision(
            vehicles, scenario, ModelType.GEMINI_2_0_FLASH, intention_sharing
        )

        # Get ISDT precise control
        isdt_result = await self._get_isdt_decision(
            vehicles, scenario, intention_sharing
        )

        # Combine: Use ISDT actions with LLM reasoning
        decisions = []
        for isdt_dec in isdt_result["decisions"]:
            llm_dec = next(
                (
                    d
                    for d in llm_result["decisions"]
                    if d["vehicle_id"] == isdt_dec["vehicle_id"]
                ),
                None,
            )

            decisions.append(
                {
                    **isdt_dec,
                    "action": llm_dec["action"] if llm_dec else isdt_dec["action"],
                    "intention": f"Strategy: {llm_dec['intention'] if llm_dec else 'ISDT'}, Control: {isdt_dec['intention']}",
                }
            )

        return {
            "decisions": decisions,
            "reasoning": f"Hybrid: {llm_result['reasoning']}\n\nISDT: {isdt_result['reasoning']}",
            "coordination_info": {
                "llm_strategy": llm_result.get("coordination_info", {}),
                "isdt_control": isdt_result.get("coordination_info", {}),
            },
        }

    def _get_baseline_decision(
        self,
        vehicles: List[Dict],
        scenario: str,
    ) -> Dict[str, Any]:
        """Baseline decision without AI (maintains current behavior)"""

        decisions = []
        for vehicle in vehicles:
            decisions.append(
                {
                    "vehicle_id": vehicle["id"],
                    "action": "maintain",
                    "steering": 0.0,
                    "acceleration": 0.0,
                    "intention": "No communication - maintaining speed",
                    "confidence": 1.0,
                }
            )

        return {
            "decisions": decisions,
            "reasoning": "Baseline: No AI coordination, vehicles maintain current trajectory",
            "coordination_info": None,
        }

    def _get_heuristic_decision(
        self,
        vehicles: List[Dict],
        scenario: str,
    ) -> Dict[str, Any]:
        """Fallback heuristic decision when models unavailable"""

        decisions = []

        # Simple collision avoidance heuristic
        for i, vehicle in enumerate(vehicles):
            if vehicle["type"] != "CAV":
                continue

            # Check for nearby vehicles
            min_distance = float("inf")
            for j, other in enumerate(vehicles):
                if i == j:
                    continue
                dist = np.sqrt(
                    (vehicle["x"] - other["x"]) ** 2 + (vehicle["y"] - other["y"]) ** 2
                )
                min_distance = min(min_distance, dist)

            # Decide based on distance
            if min_distance < 10:
                action = "brake"
                acceleration = -3.0
            elif min_distance < 20:
                action = "maintain"
                acceleration = 0.0
            else:
                action = "accelerate"
                acceleration = 1.0

            decisions.append(
                {
                    "vehicle_id": vehicle["id"],
                    "action": action,
                    "steering": 0.0,
                    "acceleration": acceleration,
                    "intention": f"Heuristic: Distance {min_distance:.1f}m",
                    "confidence": 0.8,
                }
            )

        return {
            "decisions": decisions,
            "reasoning": "Heuristic fallback: Distance-based collision avoidance",
            "coordination_info": None,
        }

    # --- Helper Methods ---

    def _build_llm_prompt(
        self,
        vehicles: List[Dict],
        scenario: str,
        intention_sharing: bool,
    ) -> str:
        """Build prompt for LLM decision-making"""

        vehicle_info = "\n".join(
            [
                f"- Vehicle {v['id']}: Position ({v['x']:.1f}, {v['y']:.1f}), "
                f"Velocity ({v['vx']:.1f}, {v['vy']:.1f}) m/s, "
                f"Type: {v['type']}, Lane: {v['lane_id']}"
                + (
                    f", Intention: {v['intention']}"
                    if v.get("intention") and intention_sharing
                    else ""
                )
                for v in vehicles
            ]
        )

        prompt = f"""You are an AI coordinator for autonomous vehicles in a {scenario} scenario.

Current Vehicle States:
{vehicle_info}

{"Intention sharing is ENABLED - vehicles can communicate their plans." if intention_sharing else "Intention sharing is DISABLED - vehicles cannot communicate."}

For each AI-controlled vehicle (CAV), provide a decision:
- action: accelerate, brake, maintain, lane_left, or lane_right
- intention: What the vehicle plans to do

Prioritize:
1. Collision avoidance (safety first)
2. Traffic flow efficiency
3. Smooth coordination between vehicles

Respond in JSON format:
{{
    "decisions": [
        {{"vehicle_id": "A", "action": "...", "intention": "..."}},
        ...
    ],
    "reasoning": "Brief explanation of coordination strategy"
}}
"""
        return prompt

    def _parse_llm_response(
        self,
        response: Dict,
        vehicles: List[Dict],
    ) -> List[Dict]:
        """Parse LLM response into standard decision format"""

        decisions = []
        llm_decisions = response.get("decisions", [])

        for vehicle in vehicles:
            if vehicle["type"] != "CAV":
                continue

            llm_dec = next(
                (d for d in llm_decisions if d.get("vehicle_id") == vehicle["id"]), None
            )

            if llm_dec:
                action = llm_dec.get("action", "maintain")
                acceleration = (
                    2.0
                    if action == "accelerate"
                    else -3.0 if action == "brake" else 0.0
                )

                decisions.append(
                    {
                        "vehicle_id": vehicle["id"],
                        "action": action,
                        "steering": 0.0,
                        "acceleration": acceleration,
                        "intention": llm_dec.get("intention", ""),
                        "confidence": 0.95,
                    }
                )
            else:
                decisions.append(
                    {
                        "vehicle_id": vehicle["id"],
                        "action": "maintain",
                        "steering": 0.0,
                        "acceleration": 0.0,
                        "intention": "Default: maintain",
                        "confidence": 0.5,
                    }
                )

        return decisions

    def _build_global_state(self, vehicles: List[Dict]) -> np.ndarray:
        """Build global state for ISDT"""
        # Flatten all vehicle states
        state = []
        for v in vehicles:
            state.extend([v["x"], v["y"], v["vx"], v["vy"], v["heading"], v["lane_id"]])
        # Pad to fixed size
        state = state[:100]
        while len(state) < 100:
            state.append(0.0)
        return np.array(state, dtype=np.float32)

    def _build_observations(self, vehicles: List[Dict]) -> np.ndarray:
        """Build observations for ISDT"""
        observations = []
        for v in vehicles:
            if v["type"] == "CAV":
                obs = [
                    v["x"],
                    v["y"],
                    v["vx"],
                    v["vy"],
                    v["heading"],
                    v["lane_id"],
                    0.0,  # relative_x placeholder
                ]
                observations.append(obs)
        return np.array(observations, dtype=np.float32)

    def _build_mappo_state(self, vehicles: List[Dict]) -> np.ndarray:
        """Build state vector for MAPPO [v1, x1, v2, x2, ...]"""
        state = []
        for v in vehicles:
            speed = np.sqrt(v["vx"] ** 2 + v["vy"] ** 2)
            state.extend([speed, v["x"]])
        return np.array(state, dtype=np.float32)

    def _apply_packet_loss(self, state: np.ndarray, rate: float) -> np.ndarray:
        """Simulate packet loss by zeroing random state elements"""
        mask = np.random.random(len(state)) > rate
        return state * mask

    def _role_to_action(self, role: int, acceleration: float) -> str:
        """Convert ISDT role index to action name"""
        # Based on Table 1 in ISDT paper
        if acceleration > 0.5:
            return "accelerate"
        elif acceleration < -0.5:
            return "brake"
        else:
            return "maintain"

    def _get_role_name(self, role: int) -> str:
        """Get human-readable role name from ISDT Table 1"""
        role_names = [
            "Turn Left & Decelerate",
            "Turn Left & Idle",
            "Turn Left & Accelerate",
            "Straight & Decelerate",
            "Straight & Idle",
            "Straight & Accelerate",
            "Turn Right & Decelerate",
            "Turn Right & Idle",
            "Turn Right & Accelerate",
        ]
        return role_names[role] if 0 <= role < len(role_names) else f"Unknown ({role})"

    def _generate_intentions(self, decisions: List[Dict]) -> List[IntentionMessage]:
        """Generate intention broadcast messages"""
        return [
            IntentionMessage(
                vehicle_id=d["vehicle_id"],
                action=d["action"],
                confidence=d.get("confidence", 1.0),
            )
            for d in decisions
        ]

    # --- Simulation Methods ---

    async def run_merge_simulation(
        self,
        model_type: ModelType,
        intention_sharing: bool,
        num_steps: int,
    ) -> Dict[str, Any]:
        """Run a complete highway merge simulation"""

        # Initialize vehicles
        vehicles = [
            {
                "id": "A",
                "x": 0,
                "y": 0,
                "vx": 20,
                "vy": 0,
                "heading": 0,
                "lane_id": 0,
                "type": "CAV",
                "intention": "",
            },
            {
                "id": "B",
                "x": -50,
                "y": 4,
                "vx": 15,
                "vy": 0,
                "heading": 0,
                "lane_id": 1,
                "type": "CAV",
                "intention": "",
            },
            {
                "id": "C",
                "x": 30,
                "y": 0,
                "vx": 18,
                "vy": 0,
                "heading": 0,
                "lane_id": 0,
                "type": "HDV",
                "intention": "",
            },
        ]

        history = []
        collision = False
        collision_time = None

        dt = 0.1
        for step in range(num_steps):
            # Get decision
            result = await self.get_decision(
                vehicles=vehicles,
                scenario=ScenarioType.HIGHWAY_MERGE.value,
                model_type=model_type,
                intention_sharing=intention_sharing,
            )

            # Apply actions
            for decision in result["decisions"]:
                vehicle = next(
                    (v for v in vehicles if v["id"] == decision["vehicle_id"]), None
                )
                if vehicle:
                    vehicle["vx"] += decision["acceleration"] * dt
                    vehicle["x"] += vehicle["vx"] * dt
                    vehicle["intention"] = decision["intention"]

            # Check collision
            for i, v1 in enumerate(vehicles):
                for j, v2 in enumerate(vehicles):
                    if i >= j:
                        continue
                    dist = np.sqrt((v1["x"] - v2["x"]) ** 2 + (v1["y"] - v2["y"]) ** 2)
                    if dist < 4.0:  # Collision threshold
                        collision = True
                        collision_time = step * dt
                        break
                if collision:
                    break

            history.append(
                {
                    "step": step,
                    "time": step * dt,
                    "vehicles": [v.copy() for v in vehicles],
                    "decisions": result["decisions"],
                }
            )

            if collision:
                break

        return {
            "model": model_type.value,
            "intention_sharing": intention_sharing,
            "collision": collision,
            "collision_time": collision_time,
            "total_steps": len(history),
            "total_time": len(history) * dt,
            "history": history,
        }

    async def run_platoon_simulation(
        self,
        model_type: ModelType,
        packet_loss_rate: float,
        duration_seconds: float,
    ) -> Dict[str, Any]:
        """Run a platoon control simulation"""

        # Initialize platoon (1 HDV leader + 5 CAV followers)
        vehicles = [
            {
                "id": "HDV",
                "x": 100,
                "y": 0,
                "vx": 10,
                "vy": 0,
                "heading": 0,
                "lane_id": 0,
                "type": "HDV",
                "intention": "",
            },
        ]
        for i in range(5):
            vehicles.append(
                {
                    "id": f"CAV{i}",
                    "x": 100 - (i + 1) * 20,  # 20m initial gap
                    "y": 0,
                    "vx": 10,
                    "vy": 0,
                    "heading": 0,
                    "lane_id": 0,
                    "type": "CAV",
                    "intention": "",
                }
            )

        history = []
        dt = 0.1
        num_steps = int(duration_seconds / dt)

        for step in range(num_steps):
            # HDV behavior (Krauss model with randomness)
            hdv = vehicles[0]
            hdv_accel = np.random.normal(0, 0.7)  # sigma = 0.7 from paper
            hdv["vx"] = max(0, min(30, hdv["vx"] + hdv_accel * dt))
            hdv["x"] += hdv["vx"] * dt

            # Get CAV decisions from MAPPO
            result = await self.get_decision(
                vehicles=vehicles,
                scenario=ScenarioType.PLATOON_CONTROL.value,
                model_type=model_type,
                intention_sharing=True,
                packet_loss_rate=packet_loss_rate,
            )

            # Apply CAV actions
            for decision in result["decisions"]:
                vehicle = next(
                    (v for v in vehicles if v["id"] == decision["vehicle_id"]), None
                )
                if vehicle and vehicle["type"] == "CAV":
                    vehicle["vx"] = max(
                        0, min(30, vehicle["vx"] + decision["acceleration"] * dt)
                    )
                    vehicle["x"] += vehicle["vx"] * dt

            # Calculate spacing metrics
            spacings = []
            for i in range(1, len(vehicles)):
                spacing = vehicles[i - 1]["x"] - vehicles[i]["x"]
                spacings.append(spacing)

            history.append(
                {
                    "step": step,
                    "time": step * dt,
                    "vehicles": [
                        {"id": v["id"], "x": v["x"], "vx": v["vx"]} for v in vehicles
                    ],
                    "spacings": spacings,
                    "avg_spacing": np.mean(spacings),
                    "spacing_std": np.std(spacings),
                }
            )

        return {
            "model": model_type.value,
            "packet_loss_rate": packet_loss_rate,
            "duration_seconds": duration_seconds,
            "avg_spacing": np.mean([h["avg_spacing"] for h in history]),
            "spacing_stability": np.mean([h["spacing_std"] for h in history]),
            "history": history,
        }
