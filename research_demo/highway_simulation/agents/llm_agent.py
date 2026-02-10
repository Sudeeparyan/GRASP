"""
LLM-based Decision Agent for HighwayEnv
Integrates with existing research_demo LLM service
"""

import asyncio
import json
import logging
import sys
import os
import time
from typing import Dict, Any, List, Optional

# Add parent paths for imports
parent_path = os.path.join(os.path.dirname(__file__), "..", "..")
if parent_path not in sys.path:
    sys.path.insert(0, parent_path)

from backend.services.llm_service import LLMService
from backend.config import LLMConfig

logger = logging.getLogger(__name__)


class RateLimiter:
    """Simple rate limiter for API calls"""

    def __init__(self, calls_per_minute: int = 4, min_interval: float = 15.0):
        self.calls_per_minute = calls_per_minute
        self.min_interval = min_interval
        self.last_call_time = 0.0
        self.call_times: List[float] = []

    async def wait_if_needed(self):
        """Wait if we're exceeding rate limits"""
        now = time.time()

        # Clean old call times
        self.call_times = [t for t in self.call_times if now - t < 60]

        # If we've hit the limit, wait
        if len(self.call_times) >= self.calls_per_minute:
            wait_time = 60 - (now - self.call_times[0]) + 1
            if wait_time > 0:
                logger.info(f"Rate limiting: waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time)

        # Ensure minimum interval between calls
        time_since_last = now - self.last_call_time
        if time_since_last < self.min_interval:
            await asyncio.sleep(self.min_interval - time_since_last)

        self.last_call_time = time.time()
        self.call_times.append(self.last_call_time)


class LLMDecisionAgent:
    """
    LLM-based decision agent for autonomous vehicles
    Uses the existing research_demo LLM service
    """

    # Action mapping for HighwayEnv - Enhanced for better collision avoidance
    ACTION_MAP = {
        "accelerate": {"steering": 0.0, "acceleration": 3.0},
        "brake": {"steering": 0.0, "acceleration": -4.0},  # Stronger brake
        "maintain": {"steering": 0.0, "acceleration": 0.0},
        "lane_left": {"steering": -0.3, "acceleration": 0.5},
        "lane_right": {"steering": 0.3, "acceleration": 0.5},
        "hard_brake": {"steering": 0.0, "acceleration": -6.0},  # Emergency brake
        "emergency_brake": {"steering": 0.0, "acceleration": -8.0},  # Maximum brake
        "slight_left": {"steering": -0.15, "acceleration": 0.0},
        "slight_right": {"steering": 0.15, "acceleration": 0.0},
        "yield": {"steering": 0.0, "acceleration": -2.0},  # Gentle slow down
        "defensive_brake": {"steering": 0.0, "acceleration": -3.0},  # Defensive driving
    }

    # Shared rate limiter across all instances
    _rate_limiter = RateLimiter(calls_per_minute=4, min_interval=12.0)

    # Use smart fallback mode when API is rate limited
    _use_smart_fallback = True
    _consecutive_api_failures = 0
    _max_failures_before_fallback = 3

    def __init__(
        self,
        model: str = "gemini-3-flash",
        temperature: float = 0.3,
        max_tokens: int = 1024,
        api_key: Optional[str] = None,
        use_fallback_mode: bool = False,
    ):
        """
        Initialize the LLM agent

        Args:
            model: LLM model to use
            temperature: Sampling temperature
            max_tokens: Maximum response tokens
            api_key: API key (if not in environment)
            use_fallback_mode: Use intelligent fallback instead of LLM
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_fallback_mode = use_fallback_mode

        # Initialize LLM service using existing config
        if not use_fallback_mode:
            self._init_llm_service(api_key)

        # Decision cache for rapid queries
        self._decision_cache: Dict[str, Dict] = {}

        # Initialize LLM service (may be None in fallback mode)
        self.llm_service = None

        # Initialize LLM service using existing config
        if not use_fallback_mode:
            try:
                self._init_llm_service(api_key)
            except Exception as e:
                logger.warning(
                    f"Failed to initialize LLM service: {e}. Using fallback mode."
                )
                self.use_fallback_mode = True

        logger.info(
            f"LLMDecisionAgent initialized with model: {model} (fallback={self.use_fallback_mode})"
        )

    def _init_llm_service(self, api_key: Optional[str] = None):
        """Initialize the LLM service"""

        from dotenv import load_dotenv

        # Load env from backend
        backend_env = os.path.join(
            os.path.dirname(__file__), "..", "..", "backend", ".env"
        )
        if os.path.exists(backend_env):
            load_dotenv(backend_env)

        # Load env from current directory (highway_simulation)
        current_env = os.path.join(os.path.dirname(__file__), "..", ".env")
        if os.path.exists(current_env):
            load_dotenv(current_env, override=True)

        # Create config
        config = LLMConfig(
            google_api_key=api_key or os.getenv("GOOGLE_API_KEY"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY"),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        self.llm_service = LLMService(config)

    async def get_decision(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        scenario: str = "highway",
        intention_sharing: bool = True,
        shared_intentions: Optional[List[Any]] = None,
        safety_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Get decision for a single vehicle with enhanced collision avoidance

        Args:
            vehicle_state: Current vehicle state
            nearby_vehicles: States of nearby vehicles
            scenario: Current scenario type
            intention_sharing: Whether to include intention info
            shared_intentions: Intentions from other vehicles
            safety_context: Additional safety context (TTC, collision risk, etc.)

        Returns:
            Decision dict with action, steering, acceleration, intention
        """

        # Pre-check for emergency situations
        if safety_context:
            collision_risk = safety_context.get("collision_risk", 0.0)
            ttc = safety_context.get("time_to_collision", float("inf"))

            # Immediate emergency brake if critical
            if ttc < 1.0 or collision_risk > 0.9:
                logger.warning(
                    f"EMERGENCY OVERRIDE: TTC={ttc:.1f}s, Risk={collision_risk:.2f}"
                )
                return {
                    "action": "emergency_brake",
                    "steering": 0.0,
                    "acceleration": -8.0,
                    "intention": "emergency_collision_avoidance",
                    "confidence": 1.0,
                    "reasoning": "Emergency override: Imminent collision",
                    "collision_risk": collision_risk,
                }

        # Use intelligent fallback if in fallback mode or too many API failures
        if (
            self.use_fallback_mode
            or LLMDecisionAgent._consecutive_api_failures
            >= LLMDecisionAgent._max_failures_before_fallback
        ):
            return self._get_intelligent_fallback(vehicle_state, nearby_vehicles)

        # Build enhanced prompt with safety context
        prompt = self._build_decision_prompt(
            vehicle_state,
            nearby_vehicles,
            scenario,
            intention_sharing,
            shared_intentions,
            safety_context,
        )

        try:
            # Wait for rate limiter
            await LLMDecisionAgent._rate_limiter.wait_if_needed()

            # Query LLM with enhanced prompt
            response = await self.llm_service.get_decision(prompt, self._get_model_id())

            # Reset failure counter on success
            LLMDecisionAgent._consecutive_api_failures = 0

            # Parse and validate response
            decision = self._parse_decision(response)

            # Safety validation layer
            decision = self._validate_decision_safety(
                decision, vehicle_state, nearby_vehicles, safety_context
            )

            return decision

        except Exception as e:
            logger.error(f"LLM decision error: {e}")
            # Increment failure counter
            LLMDecisionAgent._consecutive_api_failures += 1
            # Use intelligent fallback instead of simple maintain
            return self._get_intelligent_fallback(vehicle_state, nearby_vehicles)

    def _get_intelligent_fallback(
        self, vehicle_state: Dict[str, Any], nearby_vehicles: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Intelligent fallback decision when LLM is unavailable.
        Uses rule-based collision avoidance logic.
        """
        my_x = vehicle_state.get("x", 0)
        my_y = vehicle_state.get("y", 0)
        my_speed = vehicle_state.get("speed", 0)
        my_lane = vehicle_state.get("lane_id", 0)
        my_vx = vehicle_state.get("vx", 0)

        # Analyze nearby vehicles for collision risk
        closest_ahead_dist = float("inf")
        closest_ahead_speed = 0
        collision_imminent = False

        for v in nearby_vehicles:
            dx = v["x"] - my_x
            dy = v["y"] - my_y
            dist = (dx**2 + dy**2) ** 0.5

            # Check same lane or adjacent
            same_lane = abs(v.get("lane_id", 0) - my_lane) < 1

            if same_lane and dx > 0 and dx < closest_ahead_dist:
                # Vehicle ahead in same lane
                closest_ahead_dist = dx
                closest_ahead_speed = v.get("vx", 0)

                # Check for collision risk
                relative_speed = my_vx - v.get("vx", 0)
                if dist < 15 and relative_speed > 0:
                    collision_imminent = True

            # Check for very close vehicles
            if dist < 8:
                collision_imminent = True

        # Decision logic
        if collision_imminent:
            return {
                "action": "hard_brake",
                "steering": 0.0,
                "acceleration": -6.0,
                "intention": "emergency_collision_avoidance",
                "confidence": 0.9,
                "reasoning": "Fallback: Collision risk detected, emergency braking",
            }
        elif closest_ahead_dist < 20:
            return {
                "action": "brake",
                "steering": 0.0,
                "acceleration": -3.0,
                "intention": "maintaining_safe_distance",
                "confidence": 0.8,
                "reasoning": "Fallback: Vehicle ahead, reducing speed",
            }
        elif closest_ahead_dist < 40:
            return {
                "action": "yield",
                "steering": 0.0,
                "acceleration": -1.5,
                "intention": "cautious_approach",
                "confidence": 0.7,
                "reasoning": "Fallback: Approaching vehicle, slowing down",
            }
        else:
            return {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.0,
                "intention": "maintaining_speed",
                "confidence": 0.6,
                "reasoning": "Fallback: No immediate risk, maintaining speed",
            }

    async def get_multi_vehicle_decision(
        self,
        vehicles: List[Dict[str, Any]],
        scenario: str = "highway",
        intention_sharing: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Get coordinated decisions for multiple CAVs

        Args:
            vehicles: List of all vehicle states
            scenario: Current scenario type
            intention_sharing: Whether to use intention sharing

        Returns:
            Dict mapping vehicle_id to decision
        """

        # Build coordinated prompt
        prompt = self._build_coordination_prompt(vehicles, scenario, intention_sharing)

        try:
            response = await self.llm_service.get_decision(prompt, self._get_model_id())

            # Parse multi-vehicle response
            decisions = self._parse_multi_vehicle_decision(response, vehicles)

            return decisions

        except Exception as e:
            logger.error(f"Multi-vehicle decision error: {e}")
            # Use intelligent fallback for each CAV
            decisions = {}
            for v in vehicles:
                if v.get("type") == "CAV":
                    nearby = [other for other in vehicles if other["id"] != v["id"]]
                    decisions[v["id"]] = self._get_intelligent_fallback(v, nearby)
            return decisions

    def _get_model_id(self) -> str:
        """Get the model identifier for the LLM service"""
        model_map = {
            "gemini-2.0-flash": "gemini-2.0-flash",
            "gemini-1.5-pro": "gemini-1.5-pro",
            "gemini-1.5-flash": "gemini-1.5-flash",
            "gpt-4o": "gpt-4o",
            "gpt-4o-mini": "gpt-4o-mini",
            "gpt-4-turbo": "gpt-4-turbo",
            "claude-3-5-sonnet": "claude-3-5-sonnet",
            "claude-3-opus": "claude-3-opus",
            "claude-3-haiku": "claude-3-haiku",
        }
        return model_map.get(self.model, self.model)

    def _build_decision_prompt(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        scenario: str,
        intention_sharing: bool,
        shared_intentions: Optional[List[Any]] = None,
        safety_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build enhanced decision prompt with collision avoidance focus"""

        # Calculate safety metrics
        safety_warnings = self._analyze_collision_risks(vehicle_state, nearby_vehicles)

        prompt = f"""You are an ADVANCED AI controlling an autonomous vehicle in a {scenario} scenario.

⚠️ CRITICAL MISSION: COLLISION AVOIDANCE IS YOUR ABSOLUTE PRIORITY ⚠️

Your vehicle is equipped with:
- V2V communication for intention sharing
- Multi-model decision fusion (ISDT, MAPPO, Q-FAIR-MIX, LLM)
- Advanced collision prediction and avoidance systems

## Current Vehicle State (YOU)
- ID: {vehicle_state['id']}
- Position: ({vehicle_state['x']:.1f}, {vehicle_state['y']:.1f})
- Velocity: ({vehicle_state['vx']:.1f}, {vehicle_state['vy']:.1f}) m/s
- Speed: {vehicle_state.get('speed', 0):.1f} m/s
- Lane: {vehicle_state['lane_id']}
- Heading: {vehicle_state['heading']:.2f} rad
"""

        # Add safety context if provided
        if safety_context:
            prompt += f"""
## 🚨 REAL-TIME SAFETY ANALYSIS 🚨
- Collision Risk: {safety_context.get('collision_risk', 0.0):.2%}
- Time to Collision (TTC): {safety_context.get('time_to_collision', float('inf')):.1f} seconds
- Nearby Vehicles: {safety_context.get('nearby_vehicles', 0)}
- Safety Priority: {safety_context.get('safety_priority', 'HIGH')}
"""
            if safety_context.get("shared_intentions"):
                prompt += "\n## V2V Shared Intentions:\n"
                for intent in safety_context["shared_intentions"]:
                    prompt += f"- {intent.get('vehicle', 'unknown')}: {intent.get('action', 'unknown')} (confidence: {intent.get('confidence', 0.0):.0%})\n"

        prompt += f"""
## ⚠️ COLLISION RISK ASSESSMENT
"""
        if safety_warnings:
            prompt += "\n".join(safety_warnings) + "\n"
        else:
            prompt += "✓ No immediate collision risks detected\n"

        # Add shared intentions if available
        if shared_intentions:
            prompt += "\n## V2V Communication - Other Vehicles' Intentions:\n"
            for intent in shared_intentions:
                prompt += f"- {getattr(intent, 'vehicle_id', 'unknown')}: {getattr(intent, 'intention_text', 'unknown')} "
                prompt += f"(TTC: {getattr(intent, 'ttc', float('inf')):.1f}s, Risk: {getattr(intent, 'collision_risk', 0.0):.2%})\n"

        prompt += f"""
## Nearby Vehicles ({len(nearby_vehicles)} total)
"""

        for v in nearby_vehicles[:8]:  # Limit to 8 nearby vehicles
            # Calculate relative position and risk
            dx = v["x"] - vehicle_state["x"]
            dy = v["y"] - vehicle_state["y"]
            distance = (dx**2 + dy**2) ** 0.5

            relative_vx = v["vx"] - vehicle_state["vx"]
            relative_speed = (
                (v["vx"] - vehicle_state["vx"]) ** 2
                + (v["vy"] - vehicle_state["vy"]) ** 2
            ) ** 0.5

            # Estimate TTC
            ttc_str = ""
            if distance > 0 and relative_vx != 0:
                if dx * relative_vx < 0:  # Approaching
                    ttc = (
                        abs(distance / relative_speed)
                        if relative_speed > 0.1
                        else float("inf")
                    )
                    if ttc < 3.0:
                        ttc_str = f" ⚠️ TTC={ttc:.1f}s!"

            risk_level = (
                "🔴 HIGH RISK"
                if distance < 10
                else ("🟡 CAUTION" if distance < 25 else "")
            )

            prompt += f"""
- {v['id']} ({v['type']}): dist={distance:.1f}m, pos=({v['x']:.1f}, {v['y']:.1f}), vel=({v['vx']:.1f}, {v['vy']:.1f}), lane={v['lane_id']} {risk_level}{ttc_str}"""

            # Add intentions if available
            if intention_sharing and "received_intentions" in v:
                for intent in v.get("received_intentions", []):
                    prompt += f", INTENTION: {intent.get('intended_action', 'unknown')}"

        prompt += f"""

## Available Actions (SAFETY-FIRST HIERARCHY)
1. "emergency_brake": (-8.0 m/s²) - IMMEDIATE COLLISION THREAT (TTC < 1s)
2. "hard_brake": (-6.0 m/s²) - CRITICAL SITUATION (TTC < 2s or dist < 10m)
3. "defensive_brake": (-3.0 m/s²) - DEFENSIVE MANEUVER (TTC < 3s or dist < 15m)
4. "brake": (-4.0 m/s²) - NORMAL BRAKING (vehicle ahead)
5. "yield": (-2.0 m/s²) - LET OTHERS PASS (merging scenario)
6. "maintain": (0.0 m/s²) - SAFE TO MAINTAIN SPEED
7. "accelerate": (+3.0 m/s²) - ONLY IF NEEDED for safety
8. "lane_left": (steering -0.3) - CHANGE LEFT (verify safe!)
9. "lane_right": (steering +0.3) - CHANGE RIGHT (verify safe!)

## MANDATORY SAFETY RULES (NEVER VIOLATE)
1. TTC < 1.0s → EMERGENCY_BRAKE immediately, no exceptions
2. TTC < 2.0s → HARD_BRAKE or emergency lane change if safe
3. Vehicle within 10m AND approaching → DEFENSIVE_BRAKE minimum
4. Vehicle within 5m → EMERGENCY_BRAKE
5. Before ANY lane change: verify NO vehicle in target lane within 20m
6. Speed > 90 km/h → limit steering to ±0.2 for stability
7. NEVER accelerate if vehicle ahead within 25m
{"8. If other CAVs share BRAKE intention → coordinate and brake too" if intention_sharing else ""}
{"9. Use shared intentions to predict conflicts 2-3 seconds ahead" if intention_sharing else ""}

## Decision Process (FOLLOW THIS ORDER)
Step 1: Identify immediate threats (TTC < 2s, dist < 10m)
Step 2: If threat exists → select defensive action (emergency_brake, hard_brake, defensive_brake)
Step 3: If no threat → check for medium-term risks (TTC < 5s, dist < 25m)
Step 4: If risk exists → select cautious action (brake, yield, maintain)
Step 5: Only if completely safe → consider lane change or acceleration
Step 6: Validate final decision against safety rules above

## Response Format (JSON ONLY)
{{
    "action": "one of the available actions above",
    "steering": float (-0.5 to 0.5, negative=left, positive=right),
    "acceleration": float (-8 to 5, m/s²),
    "intention": "clear description of planned maneuver",
    "confidence": float (0 to 1),
    "reasoning": "safety-focused explanation with TTC/distance analysis",
    "collision_risk": float (0 to 1, your collision probability assessment),
    "safety_check": "confirmation that all safety rules are satisfied"
}}

REMEMBER: Better to brake too much than too little. SAFETY FIRST, ALWAYS!
"""
        return prompt

    def _analyze_collision_risks(
        self, vehicle_state: Dict[str, Any], nearby_vehicles: List[Dict[str, Any]]
    ) -> List[str]:
        """Analyze collision risks for the prompt"""
        warnings = []

        for v in nearby_vehicles:
            dx = v["x"] - vehicle_state["x"]
            dy = v["y"] - vehicle_state["y"]
            distance = (dx**2 + dy**2) ** 0.5

            # Same lane check
            same_lane = v.get("lane_id") == vehicle_state.get("lane_id")

            # Calculate relative velocity
            dvx = v["vx"] - vehicle_state["vx"]
            dvy = v["vy"] - vehicle_state["vy"]
            relative_speed = (dvx**2 + dvy**2) ** 0.5

            # Check if approaching
            if distance > 0:
                closing_rate = -(dx * dvx + dy * dvy) / distance

                if closing_rate > 0:  # Approaching
                    ttc = (
                        distance / closing_rate if closing_rate > 0.1 else float("inf")
                    )

                    if ttc < 1.5:
                        warnings.append(
                            f"🔴 CRITICAL: {v['id']} at {distance:.1f}m, TTC={ttc:.1f}s - IMMEDIATE ACTION REQUIRED!"
                        )
                    elif ttc < 3.0:
                        warnings.append(
                            f"🟡 WARNING: {v['id']} approaching, TTC={ttc:.1f}s - Prepare evasive action"
                        )
                    elif same_lane and distance < 20:
                        warnings.append(
                            f"🟡 CAUTION: {v['id']} ahead in same lane at {distance:.1f}m"
                        )

            # Check for vehicles very close
            if distance < 8:
                warnings.append(
                    f"⚠️ PROXIMITY ALERT: {v['id']} only {distance:.1f}m away!"
                )

        return warnings

    def _build_coordination_prompt(
        self,
        vehicles: List[Dict[str, Any]],
        scenario: str,
        intention_sharing: bool,
    ) -> str:
        """Build prompt for coordinated multi-vehicle decision"""

        cavs = [v for v in vehicles if v.get("type") == "CAV"]
        hdvs = [v for v in vehicles if v.get("type") == "HDV"]

        prompt = f"""You are an AI coordinator for {len(cavs)} Connected Autonomous Vehicles (CAVs) in a {scenario} scenario.

## CAVs Under Your Control
"""
        for cav in cavs:
            prompt += f"""
### {cav['id']}
- Position: ({cav['x']:.1f}, {cav['y']:.1f})
- Velocity: ({cav['vx']:.1f}, {cav['vy']:.1f}) m/s
- Lane: {cav['lane_id']}
"""
            if intention_sharing and "received_intentions" in cav:
                prompt += f"- Received intentions from: {[i.get('vehicle_id') for i in cav.get('received_intentions', [])]}\n"

        prompt += f"""
## Human-Driven Vehicles (HDVs) - Predict their behavior
"""
        for hdv in hdvs[:6]:
            prompt += f"""
- {hdv['id']}: pos=({hdv['x']:.1f}, {hdv['y']:.1f}), vel=({hdv['vx']:.1f}, {hdv['vy']:.1f}), lane={hdv['lane_id']}
"""

        prompt += f"""
## Task
Provide coordinated decisions for ALL CAVs to:
1. Avoid collisions between ALL vehicles
2. Coordinate lane changes and merges
3. Maximize overall traffic flow efficiency
{"4. Use intention sharing to coordinate maneuvers" if intention_sharing else ""}

## Response Format
Return a JSON object with decisions for each CAV:
{{
    "decisions": [
        {{
            "vehicle_id": "CAV_0",
            "action": "maintain|accelerate|brake|lane_left|lane_right",
            "steering": 0.0,
            "acceleration": 0.0,
            "intention": "brief description",
            "confidence": 0.9
        }},
        // ... decisions for other CAVs
    ],
    "coordination_strategy": "brief description of overall strategy",
    "reasoning": "explanation of decisions"
}}
"""
        return prompt

    def _parse_decision(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Parse and validate LLM response for single vehicle"""

        action = response.get("action", "maintain")

        # Map action to controls if not provided
        if "steering" not in response or "acceleration" not in response:
            controls = self.ACTION_MAP.get(action, self.ACTION_MAP["maintain"])
            response["steering"] = controls["steering"]
            response["acceleration"] = controls["acceleration"]

        # Clamp values to safe ranges
        response["steering"] = max(-0.5, min(0.5, response.get("steering", 0.0)))
        response["acceleration"] = max(
            -8.0, min(5.0, response.get("acceleration", 0.0))
        )
        response["confidence"] = max(0.0, min(1.0, response.get("confidence", 0.8)))

        return response

    def _validate_decision_safety(
        self,
        decision: Dict[str, Any],
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        safety_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Validate decision against safety rules and override if necessary
        This prevents Gemini from making unsafe decisions that cause accidents
        """

        # Check collision risk
        collision_risk = 0.0
        min_ttc = float("inf")

        if safety_context:
            collision_risk = safety_context.get("collision_risk", 0.0)
            min_ttc = safety_context.get("time_to_collision", float("inf"))
        else:
            # Calculate from nearby vehicles
            for v in nearby_vehicles:
                dx = v["x"] - vehicle_state["x"]
                dy = v["y"] - vehicle_state["y"]
                distance = (dx**2 + dy**2) ** 0.5

                if distance < 15:
                    dvx = v["vx"] - vehicle_state["vx"]
                    dvy = v["vy"] - vehicle_state["vy"]
                    rel_speed = (dvx**2 + dvy**2) ** 0.5

                    if rel_speed > 0.1:
                        ttc = distance / rel_speed
                        min_ttc = min(min_ttc, ttc)

                    if distance < 10:
                        collision_risk = max(collision_risk, 1.0 - distance / 10.0)

        # SAFETY OVERRIDE RULES

        # Rule 1: Emergency brake for imminent collision
        if min_ttc < 1.0 or collision_risk > 0.9:
            logger.warning(
                f"SAFETY OVERRIDE: Emergency brake (TTC={min_ttc:.1f}s, Risk={collision_risk:.2f})"
            )
            decision["action"] = "emergency_brake"
            decision["steering"] = 0.0
            decision["acceleration"] = -8.0
            decision["reasoning"] = (
                f"Safety override: TTC={min_ttc:.1f}s, Risk={collision_risk:.2%}"
            )
            return decision

        # Rule 2: Hard brake for critical situation
        if min_ttc < 2.0 or collision_risk > 0.7:
            if decision.get("acceleration", 0.0) > -4.0:
                logger.warning(
                    f"SAFETY OVERRIDE: Hard brake (TTC={min_ttc:.1f}s, Risk={collision_risk:.2f})"
                )
                decision["acceleration"] = max(decision.get("acceleration", 0.0), -6.0)
                decision["reasoning"] = (
                    f"Safety override: Enforced braking, TTC={min_ttc:.1f}s"
                )

        # Rule 3: Prevent acceleration in high-risk situations
        if collision_risk > 0.5 and decision.get("acceleration", 0.0) > 0:
            logger.warning(
                f"SAFETY OVERRIDE: Blocked acceleration (Risk={collision_risk:.2f})"
            )
            decision["acceleration"] = -2.0
            decision["action"] = "brake"

        # Rule 4: Check lane change safety
        if "lane" in decision.get("action", ""):
            # Verify no vehicles in target lane
            target_lane_safe = True
            current_lane = vehicle_state.get("lane_id", 0)
            target_lane = current_lane + (1 if "right" in decision["action"] else -1)

            for v in nearby_vehicles:
                if abs(v.get("lane_id", 0) - target_lane) < 0.5:
                    dx = v["x"] - vehicle_state["x"]
                    dy = v["y"] - vehicle_state["y"]
                    distance = (dx**2 + dy**2) ** 0.5

                    if distance < 20:  # Too close for lane change
                        target_lane_safe = False
                        break

            if not target_lane_safe:
                logger.warning("SAFETY OVERRIDE: Unsafe lane change blocked")
                decision["action"] = "brake"
                decision["steering"] = 0.0
                decision["acceleration"] = -2.0
                decision["reasoning"] = "Safety override: Unsafe lane change blocked"

        # Rule 5: Limit steering at high speeds
        speed = (vehicle_state["vx"] ** 2 + vehicle_state["vy"] ** 2) ** 0.5
        if speed > 25.0:  # ~90 km/h
            max_steering = 0.2
            if abs(decision.get("steering", 0.0)) > max_steering:
                logger.warning(
                    f"SAFETY OVERRIDE: Reduced steering at high speed ({speed:.1f} m/s)"
                )
                decision["steering"] = max(
                    -max_steering, min(max_steering, decision["steering"])
                )

        # Rule 6: Always maintain minimum deceleration if vehicle ahead
        closest_ahead = float("inf")
        for v in nearby_vehicles:
            if v.get("lane_id") == vehicle_state.get("lane_id"):
                dx = v["x"] - vehicle_state["x"]
                if dx > 0 and dx < closest_ahead:
                    closest_ahead = dx

        if closest_ahead < 20 and decision.get("acceleration", 0.0) > 0:
            logger.warning(
                f"SAFETY OVERRIDE: Prevented acceleration with vehicle {closest_ahead:.1f}m ahead"
            )
            decision["acceleration"] = min(decision.get("acceleration", 0.0), -1.0)

        return decision

    def _parse_multi_vehicle_decision(
        self,
        response: Dict[str, Any],
        vehicles: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Parse multi-vehicle decision response"""

        decisions = {}

        raw_decisions = response.get("decisions", [])

        for dec in raw_decisions:
            vehicle_id = dec.get("vehicle_id")
            if vehicle_id:
                decisions[vehicle_id] = self._parse_decision(dec)

        # Ensure all CAVs have decisions
        for v in vehicles:
            if v.get("type") == "CAV" and v["id"] not in decisions:
                decisions[v["id"]] = {
                    "action": "maintain",
                    "steering": 0.0,
                    "acceleration": 0.0,
                    "intention": "default_maintain",
                    "confidence": 0.5,
                }

        return decisions

    async def cleanup(self):
        """Cleanup resources"""
        if hasattr(self.llm_service, "cleanup"):
            await self.llm_service.cleanup()


class IntentionSharingLLMAgent(LLMDecisionAgent):
    """
    Enhanced LLM agent with explicit intention sharing protocol
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.intention_history: Dict[str, List[Dict]] = {}

    async def get_decision_with_intention(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        received_intentions: List[Dict[str, Any]],
        scenario: str = "highway",
    ) -> Dict[str, Any]:
        """
        Get decision with explicit intention reasoning

        Args:
            vehicle_state: Current vehicle state
            nearby_vehicles: States of nearby vehicles
            received_intentions: Intentions received from other CAVs
            scenario: Current scenario type

        Returns:
            Decision with intention to broadcast
        """

        prompt = self._build_intention_aware_prompt(
            vehicle_state, nearby_vehicles, received_intentions, scenario
        )

        try:
            response = await self.llm_service.get_decision(prompt, self._get_model_id())
            decision = self._parse_intention_decision(response)

            # Store intention history
            vehicle_id = vehicle_state["id"]
            if vehicle_id not in self.intention_history:
                self.intention_history[vehicle_id] = []
            self.intention_history[vehicle_id].append(decision)

            return decision

        except Exception as e:
            logger.error(f"Intention-aware decision error: {e}")
            return {
                "action": "maintain",
                "steering": 0.0,
                "acceleration": 0.0,
                "intention": "maintaining_due_to_error",
                "broadcast_intention": {
                    "action": "maintain",
                    "target_lane": vehicle_state.get("lane_id", 0),
                    "confidence": 0.5,
                },
                "confidence": 0.5,
            }

    def _build_intention_aware_prompt(
        self,
        vehicle_state: Dict[str, Any],
        nearby_vehicles: List[Dict[str, Any]],
        received_intentions: List[Dict[str, Any]],
        scenario: str,
    ) -> str:
        """Build prompt with explicit intention reasoning"""

        prompt = f"""You are an AI controlling CAV {vehicle_state['id']} in a {scenario} with V2V intention sharing.

## Your Vehicle State
- Position: ({vehicle_state['x']:.1f}, {vehicle_state['y']:.1f}) meters
- Velocity: ({vehicle_state['vx']:.1f}, {vehicle_state['vy']:.1f}) m/s  
- Current Lane: {vehicle_state['lane_id']}
- Speed: {vehicle_state.get('speed', 0):.1f} m/s

## Nearby Vehicles
"""
        for v in nearby_vehicles[:8]:
            prompt += f"- {v['id']}: pos=({v['x']:.1f}, {v['y']:.1f}), lane={v['lane_id']}, type={v['type']}\n"

        prompt += """
## RECEIVED INTENTIONS FROM OTHER CAVs
These are intentions broadcast by other Connected Autonomous Vehicles. Use them to coordinate!
"""
        if received_intentions:
            for intent in received_intentions:
                prompt += f"""
- {intent.get('vehicle_id', 'unknown')}: 
  - Intended Action: {intent.get('intended_action', 'unknown')}
  - Target Lane: {intent.get('target_lane', 'N/A')}
  - Confidence: {intent.get('confidence', 0.5):.1%}
"""
        else:
            prompt += "- No intentions received from other CAVs yet.\n"

        prompt += f"""
## Decision Requirements
1. Consider other CAVs' intentions to avoid conflicts
2. If another CAV intends to change to your lane, yield or accelerate
3. Coordinate merging/lane changes to avoid collisions
4. Broadcast YOUR intention clearly for other CAVs

## Response Format (JSON)
{{
    "action": "accelerate|brake|maintain|lane_left|lane_right|hard_brake",
    "steering": float (-0.5 to 0.5),
    "acceleration": float (-5.0 to 5.0 m/s²),
    "intention": "brief description of your maneuver",
    "broadcast_intention": {{
        "action": "your intended action",
        "target_lane": int (lane you're moving to, or current lane),
        "confidence": float (0-1, how certain you are)
    }},
    "reasoning": "how you considered other CAVs' intentions"
}}
"""
        return prompt

    def _parse_intention_decision(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Parse decision with broadcast intention"""

        decision = self._parse_decision(response)

        # Ensure broadcast_intention exists
        if "broadcast_intention" not in decision:
            decision["broadcast_intention"] = {
                "action": decision.get("action", "maintain"),
                "target_lane": None,
                "confidence": decision.get("confidence", 0.8),
            }

        return decision
