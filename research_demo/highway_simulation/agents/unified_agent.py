"""
Unified Multi-Model Agent
Combines ISDT, MAPPO, Q-FAIR-MIX, and LLM for enhanced intention-sharing and collision avoidance

This agent implements:
1. ISDT - Sequential decision-making with Stackelberg coordination
2. MAPPO - Multi-agent proximal policy optimization
3. Q-FAIR-MIX - Fair multi-agent Q-learning with mixing network
4. LLM - Gemini-based intention reasoning and safety validation

Main Focus: AI-driven intention sharing to prevent accidents
"""

import asyncio
import torch
import numpy as np
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class DecisionMode(Enum):
    """Decision-making mode selection"""

    ISDT = "isdt"  # Stackelberg sequential
    MAPPO = "mappo"  # Multi-agent PPO
    Q_FAIR_MIX = "q_fair_mix"  # Fair Q-learning
    LLM = "llm"  # Language model reasoning
    HYBRID = "hybrid"  # Combination of all
    AUTO = "auto"  # Automatic selection based on situation


@dataclass
class IntentionData:
    """Enhanced intention data with multi-model predictions"""

    vehicle_id: str
    timestamp: float
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    heading: float

    # Actions from different models
    isdt_action: Optional[Dict[str, float]] = None
    mappo_action: Optional[Dict[str, float]] = None
    qfairmix_action: Optional[Dict[str, float]] = None
    llm_action: Optional[Dict[str, float]] = None

    # Unified action (final decision)
    unified_action: Optional[Dict[str, float]] = None

    # Safety metrics
    collision_risk: float = 0.0
    ttc: float = float("inf")  # Time to collision
    safety_score: float = 1.0

    # Intention description
    intention_text: str = ""
    confidence: float = 1.0

    # Predicted trajectory
    predicted_trajectory: List[Tuple[float, float]] = field(default_factory=list)


class UnifiedMultiModelAgent:
    """
    Unified agent combining ISDT, MAPPO, Q-FAIR-MIX, and LLM

    Features:
    - Multi-model consensus for robust decisions
    - Enhanced collision avoidance through intention sharing
    - Adaptive model selection based on scenario
    - Safety-first decision validation
    """

    def __init__(
        self,
        llm_model: str = "gemini-3-flash",
        device: str = "cpu",
        enable_isdt: bool = True,
        enable_mappo: bool = True,
        enable_qfairmix: bool = True,
        enable_llm: bool = True,
        default_mode: DecisionMode = DecisionMode.HYBRID,
        safety_threshold: float = 0.7,
    ):
        """
        Initialize unified multi-model agent

        Args:
            llm_model: LLM model name
            device: Torch device
            enable_isdt: Enable ISDT model
            enable_mappo: Enable MAPPO model
            enable_qfairmix: Enable Q-FAIR-MIX model
            enable_llm: Enable LLM reasoning
            default_mode: Default decision mode
            safety_threshold: Minimum safety score threshold
        """
        self.device = torch.device(device)
        self.default_mode = default_mode
        self.safety_threshold = safety_threshold

        # Model enablement flags
        self.enable_isdt = enable_isdt
        self.enable_mappo = enable_mappo
        self.enable_qfairmix = enable_qfairmix
        self.enable_llm = enable_llm

        # Initialize sub-agents
        self.isdt_agent = None
        self.mappo_agent = None
        self.qfairmix_agent = None
        self.llm_agent = None

        # Initialize enabled models
        self._initialize_models(llm_model)

        # Decision history for learning
        self.decision_history: List[Dict[str, Any]] = []

        # Collision avoidance parameters
        self.min_safe_distance = 10.0  # meters
        self.min_safe_ttc = 3.0  # seconds
        self.emergency_brake_ttc = 1.5  # seconds

        logger.info(f"UnifiedMultiModelAgent initialized in {default_mode.value} mode")
        logger.info(
            f"Enabled models: ISDT={enable_isdt}, MAPPO={enable_mappo}, "
            f"QFAIRMIX={enable_qfairmix}, LLM={enable_llm}"
        )

    def _initialize_models(self, llm_model: str):
        """Initialize enabled models"""

        # LLM Agent (always available for safety validation)
        if self.enable_llm:
            try:
                from .llm_agent import IntentionSharingLLMAgent

                self.llm_agent = IntentionSharingLLMAgent(
                    model=llm_model,
                    temperature=0.3,
                    max_tokens=1024,
                )
                logger.info(f"LLM agent initialized: {llm_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM agent: {e}")
                self.enable_llm = False

        # ISDT Agent (Stackelberg sequential decision-making)
        if self.enable_isdt:
            try:
                self._init_isdt_agent()
                logger.info("ISDT agent initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize ISDT agent: {e}")
                self.enable_isdt = False

        # MAPPO Agent (Multi-agent PPO)
        if self.enable_mappo:
            try:
                self._init_mappo_agent()
                logger.info("MAPPO agent initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize MAPPO agent: {e}")
                self.enable_mappo = False

        # Q-FAIR-MIX Agent (Fair Q-learning)
        if self.enable_qfairmix:
            try:
                self._init_qfairmix_agent()
                logger.info("Q-FAIR-MIX agent initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Q-FAIR-MIX agent: {e}")
                self.enable_qfairmix = False

    def _init_isdt_agent(self):
        """Initialize ISDT agent (simplified for integration)"""
        # Placeholder - will use trained model or simplified version
        self.isdt_agent = ISDTSimplifiedAgent(device=self.device)

    def _init_mappo_agent(self):
        """Initialize MAPPO agent (simplified for integration)"""
        # Placeholder - will use trained model or simplified version
        self.mappo_agent = MAPPOSimplifiedAgent(device=self.device)

    def _init_qfairmix_agent(self):
        """Initialize Q-FAIR-MIX agent (simplified for integration)"""
        # Placeholder - will use trained model or simplified version
        self.qfairmix_agent = QFairMixSimplifiedAgent(device=self.device)

    async def get_unified_decision(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
        scenario: str = "highway",
        mode: Optional[DecisionMode] = None,
    ) -> Tuple[Dict[str, float], IntentionData]:
        """
        Get unified decision from all models with collision avoidance

        Args:
            vehicle_state: Current vehicle state
            nearby_vehicles: Nearby vehicles' states
            shared_intentions: Intentions shared by other vehicles
            scenario: Current scenario
            mode: Decision mode (uses default if None)

        Returns:
            (action, intention_data) tuple
        """
        mode = mode or self.default_mode

        # Calculate collision risks
        collision_risk, ttc = self._calculate_collision_risk(
            vehicle_state, nearby_vehicles, shared_intentions
        )

        # Emergency brake if immediate danger
        if ttc < self.emergency_brake_ttc:
            logger.warning(f"EMERGENCY BRAKE! TTC={ttc:.2f}s")
            return self._emergency_brake_action(), self._create_emergency_intention(
                vehicle_state, collision_risk, ttc
            )

        # Get decisions from enabled models
        decisions = await self._gather_model_decisions(
            vehicle_state,
            nearby_vehicles,
            shared_intentions,
            scenario,
            collision_risk,
            ttc,
        )

        # Combine decisions based on mode
        if mode == DecisionMode.HYBRID:
            final_action = self._hybrid_decision(decisions, collision_risk, ttc)
        elif mode == DecisionMode.AUTO:
            final_action = self._auto_select_decision(decisions, collision_risk, ttc)
        else:
            final_action = decisions.get(mode.value, self._safe_default_action())

        # Validate safety
        final_action = self._validate_safety(
            final_action, vehicle_state, nearby_vehicles, collision_risk, ttc
        )

        # Create intention data
        intention = self._create_intention_data(
            vehicle_state, final_action, decisions, collision_risk, ttc
        )

        # Record decision
        self._record_decision(vehicle_state, decisions, final_action, intention)

        return final_action, intention

    async def _gather_model_decisions(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
        scenario: str,
        collision_risk: float,
        ttc: float,
    ) -> Dict[str, Dict[str, float]]:
        """Gather decisions from all enabled models"""
        decisions = {}

        # Prepare tasks for parallel execution
        tasks = []

        # LLM decision (with enhanced collision avoidance prompt)
        if self.enable_llm and self.llm_agent:
            tasks.append(
                self._get_llm_decision(
                    vehicle_state,
                    nearby_vehicles,
                    shared_intentions,
                    scenario,
                    collision_risk,
                    ttc,
                )
            )
        else:
            tasks.append(asyncio.create_task(asyncio.sleep(0)))

        # ISDT decision
        if self.enable_isdt and self.isdt_agent:
            tasks.append(
                self._get_isdt_decision(
                    vehicle_state, nearby_vehicles, shared_intentions
                )
            )
        else:
            tasks.append(asyncio.create_task(asyncio.sleep(0)))

        # MAPPO decision
        if self.enable_mappo and self.mappo_agent:
            tasks.append(
                self._get_mappo_decision(
                    vehicle_state, nearby_vehicles, shared_intentions
                )
            )
        else:
            tasks.append(asyncio.create_task(asyncio.sleep(0)))

        # Q-FAIR-MIX decision
        if self.enable_qfairmix and self.qfairmix_agent:
            tasks.append(
                self._get_qfairmix_decision(
                    vehicle_state, nearby_vehicles, shared_intentions
                )
            )
        else:
            tasks.append(asyncio.create_task(asyncio.sleep(0)))

        # Execute in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect results
        if self.enable_llm and not isinstance(results[0], Exception):
            decisions["llm"] = results[0]
        if self.enable_isdt and not isinstance(results[1], Exception):
            decisions["isdt"] = results[1]
        if self.enable_mappo and not isinstance(results[2], Exception):
            decisions["mappo"] = results[2]
        if self.enable_qfairmix and not isinstance(results[3], Exception):
            decisions["qfairmix"] = results[3]

        # Ensure at least one decision
        if not decisions:
            decisions["default"] = self._safe_default_action()

        return decisions

    async def _get_llm_decision(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
        scenario: str,
        collision_risk: float,
        ttc: float,
    ) -> Dict[str, float]:
        """Get LLM-based decision with enhanced collision avoidance"""
        try:
            # Enhanced prompt for collision avoidance
            safety_context = {
                "collision_risk": collision_risk,
                "time_to_collision": ttc,
                "nearby_vehicles": len(nearby_vehicles),
                "shared_intentions": [
                    {
                        "vehicle": i.vehicle_id,
                        "action": i.intention_text,
                        "confidence": i.confidence,
                    }
                    for i in shared_intentions
                ],
                "safety_priority": "MAXIMUM - Avoid collision at all costs",
            }

            decision = await self.llm_agent.get_decision(
                vehicle_state=vehicle_state,
                nearby_vehicles=nearby_vehicles,
                scenario=scenario,
                shared_intentions=shared_intentions,
                safety_context=safety_context,
            )

            return decision
        except Exception as e:
            logger.error(f"LLM decision failed: {e}")
            return self._safe_default_action()

    async def _get_isdt_decision(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
    ) -> Dict[str, float]:
        """Get ISDT-based decision"""
        try:
            return await asyncio.to_thread(
                self.isdt_agent.get_action,
                vehicle_state,
                nearby_vehicles,
                shared_intentions,
            )
        except Exception as e:
            logger.error(f"ISDT decision failed: {e}")
            return self._safe_default_action()

    async def _get_mappo_decision(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
    ) -> Dict[str, float]:
        """Get MAPPO-based decision"""
        try:
            return await asyncio.to_thread(
                self.mappo_agent.get_action,
                vehicle_state,
                nearby_vehicles,
                shared_intentions,
            )
        except Exception as e:
            logger.error(f"MAPPO decision failed: {e}")
            return self._safe_default_action()

    async def _get_qfairmix_decision(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
    ) -> Dict[str, float]:
        """Get Q-FAIR-MIX decision"""
        try:
            return await asyncio.to_thread(
                self.qfairmix_agent.get_action,
                vehicle_state,
                nearby_vehicles,
                shared_intentions,
            )
        except Exception as e:
            logger.error(f"Q-FAIR-MIX decision failed: {e}")
            return self._safe_default_action()

    def _calculate_collision_risk(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
    ) -> Tuple[float, float]:
        """
        Calculate collision risk and time-to-collision

        Returns:
            (collision_risk, ttc) - risk in [0, 1], ttc in seconds
        """
        if not nearby_vehicles:
            return 0.0, float("inf")

        ego_pos = np.array([vehicle_state["x"], vehicle_state["y"]])
        ego_vel = np.array([vehicle_state["vx"], vehicle_state["vy"]])

        min_ttc = float("inf")
        max_risk = 0.0

        for other in nearby_vehicles:
            other_pos = np.array([other["x"], other["y"]])
            other_vel = np.array([other["vx"], other["vy"]])

            # Distance
            distance = np.linalg.norm(ego_pos - other_pos)

            # Relative velocity
            rel_vel = ego_vel - other_vel
            rel_speed = np.linalg.norm(rel_vel)

            # Time to collision
            if rel_speed > 0.1:
                ttc = distance / rel_speed
                min_ttc = min(min_ttc, ttc)

            # Risk based on distance and velocity
            if distance < self.min_safe_distance:
                risk = 1.0 - (distance / self.min_safe_distance)
                max_risk = max(max_risk, risk)

        return max_risk, min_ttc

    def _hybrid_decision(
        self,
        decisions: Dict[str, Dict[str, float]],
        collision_risk: float,
        ttc: float,
    ) -> Dict[str, float]:
        """Combine decisions from all models using weighted average"""

        if not decisions:
            return self._safe_default_action()

        # Weights based on collision risk
        # High risk: Favor LLM (reasoning) and defensive actions
        # Low risk: Balance all models
        weights = {
            "llm": 0.4 if collision_risk > 0.5 else 0.25,
            "isdt": 0.2 if collision_risk > 0.5 else 0.25,
            "mappo": 0.2 if collision_risk > 0.5 else 0.25,
            "qfairmix": 0.2 if collision_risk > 0.5 else 0.25,
        }

        # Normalize weights for available models
        available_weight = sum(weights[k] for k in decisions.keys() if k in weights)
        if available_weight > 0:
            for k in decisions.keys():
                if k in weights:
                    weights[k] /= available_weight

        # Weighted average
        action = {"steering": 0.0, "acceleration": 0.0}
        for model_name, model_action in decisions.items():
            weight = weights.get(model_name, 0.0)
            action["steering"] += weight * model_action.get("steering", 0.0)
            action["acceleration"] += weight * model_action.get("acceleration", 0.0)

        return action

    def _auto_select_decision(
        self,
        decisions: Dict[str, Dict[str, float]],
        collision_risk: float,
        ttc: float,
    ) -> Dict[str, float]:
        """Automatically select best decision based on situation"""

        # High risk: Use LLM or most conservative
        if collision_risk > 0.7:
            if "llm" in decisions:
                return decisions["llm"]
            # Select most conservative (strongest brake)
            return min(decisions.values(), key=lambda x: x.get("acceleration", 0.0))

        # Medium risk: Use ISDT (sequential coordination)
        if collision_risk > 0.3:
            if "isdt" in decisions:
                return decisions["isdt"]

        # Low risk: Use Q-FAIR-MIX (fair coordination)
        if "qfairmix" in decisions:
            return decisions["qfairmix"]

        # Fallback to any available
        return next(iter(decisions.values()), self._safe_default_action())

    def _validate_safety(
        self,
        action: Dict[str, float],
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        collision_risk: float,
        ttc: float,
    ) -> Dict[str, float]:
        """Validate and modify action for safety"""

        # If high risk, ensure deceleration
        if collision_risk > 0.7:
            action["acceleration"] = min(action["acceleration"], -2.0)

        # If very close to collision, force hard brake
        if ttc < 2.0:
            action["acceleration"] = min(action["acceleration"], -4.0)

        # Limit steering in high-speed situations
        speed = np.sqrt(vehicle_state["vx"] ** 2 + vehicle_state["vy"] ** 2)
        if speed > 25.0:  # ~90 km/h
            action["steering"] = np.clip(action["steering"], -0.2, 0.2)

        return action

    def _create_intention_data(
        self,
        vehicle_state: Dict[str, Any],
        action: Dict[str, float],
        decisions: Dict[str, Dict[str, float]],
        collision_risk: float,
        ttc: float,
    ) -> IntentionData:
        """Create intention data for broadcasting"""

        # Determine intention text
        if collision_risk > 0.7:
            intention_text = "EMERGENCY_BRAKE - High collision risk"
        elif ttc < 2.0:
            intention_text = "DEFENSIVE_BRAKE - Close proximity"
        elif action["acceleration"] < -1.0:
            intention_text = "BRAKING - Decelerating"
        elif action["acceleration"] > 1.0:
            intention_text = "ACCELERATING - Speeding up"
        elif abs(action["steering"]) > 0.1:
            direction = "LEFT" if action["steering"] < 0 else "RIGHT"
            intention_text = f"LANE_CHANGE_{direction} - Changing lane"
        else:
            intention_text = "MAINTAIN - Continuing current path"

        # Calculate confidence
        confidence = 1.0 - (collision_risk * 0.5)  # Lower confidence with higher risk

        # Safety score
        safety_score = max(0.0, 1.0 - collision_risk)

        return IntentionData(
            vehicle_id=vehicle_state.get("id", "ego"),
            timestamp=vehicle_state.get("timestamp", 0.0),
            position=(vehicle_state["x"], vehicle_state["y"]),
            velocity=(vehicle_state["vx"], vehicle_state["vy"]),
            heading=vehicle_state.get("heading", 0.0),
            isdt_action=decisions.get("isdt"),
            mappo_action=decisions.get("mappo"),
            qfairmix_action=decisions.get("qfairmix"),
            llm_action=decisions.get("llm"),
            unified_action=action,
            collision_risk=collision_risk,
            ttc=ttc,
            safety_score=safety_score,
            intention_text=intention_text,
            confidence=confidence,
        )

    def _emergency_brake_action(self) -> Dict[str, float]:
        """Emergency brake action"""
        return {"steering": 0.0, "acceleration": -8.0}

    def _safe_default_action(self) -> Dict[str, float]:
        """Safe default action (gentle brake)"""
        return {"steering": 0.0, "acceleration": -1.0}

    def _create_emergency_intention(
        self,
        vehicle_state: Dict[str, Any],
        collision_risk: float,
        ttc: float,
    ) -> IntentionData:
        """Create emergency intention"""
        return IntentionData(
            vehicle_id=vehicle_state.get("id", "ego"),
            timestamp=vehicle_state.get("timestamp", 0.0),
            position=(vehicle_state["x"], vehicle_state["y"]),
            velocity=(vehicle_state["vx"], vehicle_state["vy"]),
            heading=vehicle_state.get("heading", 0.0),
            unified_action=self._emergency_brake_action(),
            collision_risk=collision_risk,
            ttc=ttc,
            safety_score=0.0,
            intention_text="EMERGENCY_BRAKE - Imminent collision",
            confidence=1.0,
        )

    def _record_decision(
        self,
        vehicle_state: Dict[str, Any],
        decisions: Dict[str, Dict[str, float]],
        final_action: Dict[str, float],
        intention: IntentionData,
    ):
        """Record decision for analysis"""
        self.decision_history.append(
            {
                "timestamp": vehicle_state.get("timestamp", 0.0),
                "position": (vehicle_state["x"], vehicle_state["y"]),
                "decisions": decisions,
                "final_action": final_action,
                "collision_risk": intention.collision_risk,
                "ttc": intention.ttc,
                "safety_score": intention.safety_score,
            }
        )

        # Keep last 1000 decisions
        if len(self.decision_history) > 1000:
            self.decision_history = self.decision_history[-1000:]


# Simplified agent implementations (placeholders for integration)


class ISDTSimplifiedAgent:
    """Simplified ISDT agent for integration"""

    def __init__(self, device: str = "cpu"):
        self.device = device

    def get_action(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
    ) -> Dict[str, float]:
        """Simple rule-based ISDT-inspired action"""
        # Placeholder: Simple priority-based decision
        speed = np.sqrt(vehicle_state["vx"] ** 2 + vehicle_state["vy"] ** 2)

        if speed > 28:
            return {"steering": 0.0, "acceleration": -1.0}
        elif speed < 20:
            return {"steering": 0.0, "acceleration": 2.0}
        else:
            return {"steering": 0.0, "acceleration": 0.0}


class MAPPOSimplifiedAgent:
    """Simplified MAPPO agent for integration"""

    def __init__(self, device: str = "cpu"):
        self.device = device

    def get_action(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
    ) -> Dict[str, float]:
        """Simple cooperative action"""
        # Placeholder: Maintain speed with slight cooperation
        return {"steering": 0.0, "acceleration": 0.5}


class QFairMixSimplifiedAgent:
    """Simplified Q-FAIR-MIX agent for integration"""

    def __init__(self, device: str = "cpu"):
        self.device = device

    def get_action(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        shared_intentions: List[IntentionData],
    ) -> Dict[str, float]:
        """Fair action selection"""
        # Placeholder: Fair speed maintenance
        return {"steering": 0.0, "acceleration": 0.0}
