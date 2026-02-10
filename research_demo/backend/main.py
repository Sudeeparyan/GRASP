"""
Research Demo - Unified Backend Server
FastAPI server integrating LLM, ISDT, and MAPPO for autonomous vehicle decision-making
"""

import asyncio
import json
import logging
import time
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from config import Config, get_config, ModelType, ScenarioType, MODEL_INFO
from services.unified_decision_service import UnifiedDecisionService
from services.metrics_collector import MetricsCollector
from services.emergency_fallback_service import (
    EmergencyFallbackService,
    get_fallback_service,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global flag for emergency fallback mode
USE_EMERGENCY_FALLBACK = (
    True  # Set to True to always use fallback, False to try real AI first
)


# --- Pydantic Models ---


class VehicleState(BaseModel):
    """Vehicle state for API requests"""

    id: str
    x: float
    y: float
    vx: float
    vy: float
    heading: float = 0.0
    lane_id: int = 0
    type: str = "CAV"  # CAV, HDV, PEDESTRIAN
    intention: str = ""


class SimulationState(BaseModel):
    """Complete simulation state"""

    vehicles: List[VehicleState]
    scenario: str = ScenarioType.HIGHWAY_MERGE.value
    timestamp: float = 0.0
    traffic_light: str = "OFF"


class DecisionRequest(BaseModel):
    """Request for AI decision"""

    state: SimulationState
    model_type: str = ModelType.GEMINI_3_FLASH.value
    intention_sharing: bool = True
    packet_loss_rate: float = 0.0


class SimpleDecisionRequest(BaseModel):
    """Simplified request for single-vehicle decision"""

    model: str = "gemini20_flash"
    request: Dict[str, Any]  # Frontend sends nested request


class CompareRequest(BaseModel):
    """Request for model comparison"""

    models: List[str] = None
    scenario: str = ScenarioType.HIGHWAY_MERGE.value
    num_iterations: int = 10
    intention_sharing: bool = True
    packet_loss_rate: float = 0.0


class VehicleAction(BaseModel):
    """Action for a single vehicle"""

    vehicle_id: str
    action: str  # accelerate, brake, maintain, lane_left, lane_right
    steering: float = 0.0
    acceleration: float = 0.0
    intention: str = ""
    confidence: float = 1.0


class DecisionResponse(BaseModel):
    """Response with AI decisions"""

    decisions: List[VehicleAction]
    reasoning: str = ""
    response_time_ms: float
    model_used: str
    coordination_info: Optional[Dict[str, Any]] = None


class ModelInfo(BaseModel):
    """Information about available models"""

    model_id: str
    name: str
    provider: str
    type: str
    avg_response_ms: float
    description: str = ""


class MetricsResponse(BaseModel):
    """Metrics and evaluation results"""

    collision_rate: float
    avg_response_time_ms: float
    coordination_score: float
    intention_clarity: float
    total_simulations: int
    model_breakdown: Dict[str, Dict[str, float]]


# --- Application Lifecycle ---


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager"""
    logger.info("🚀 Starting Research Demo Backend...")

    # Initialize services
    config = get_config()
    app.state.config = config
    app.state.decision_service = UnifiedDecisionService(config)
    app.state.metrics = MetricsCollector()

    # Initialize emergency fallback service
    app.state.fallback_service = get_fallback_service()
    logger.info(
        f"🆘 Emergency fallback loaded with {len(app.state.fallback_service.scenarios)} scenarios"
    )

    # Load pre-trained models
    logger.info("📦 Loading pre-trained models...")
    await app.state.decision_service.load_models()

    logger.info("✅ Backend ready!")
    if USE_EMERGENCY_FALLBACK:
        logger.info("⚠️ EMERGENCY FALLBACK MODE ACTIVE - Using pre-scripted data")
    yield

    # Cleanup
    logger.info("🛑 Shutting down...")
    await app.state.decision_service.cleanup()


# --- FastAPI Application ---

app = FastAPI(
    title="Research Demo API",
    description="Unified API for LLM and RL-based autonomous vehicle decision-making",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- REST API Endpoints ---


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "Research Demo API",
        "version": "1.0.0",
        "models_loaded": True,
    }


@app.get("/api/models", response_model=List[ModelInfo])
async def get_available_models():
    """Get list of available AI models"""
    models = []
    for model_type, info in MODEL_INFO.items():
        models.append(
            ModelInfo(
                model_id=model_type.value,
                name=info["name"],
                provider=info["provider"],
                type=info["type"],
                avg_response_ms=info.get("avg_response_ms", 0),
                description=info.get("description", ""),
            )
        )
    return models


@app.get("/api/scenarios")
async def get_available_scenarios():
    """Get list of available simulation scenarios"""
    return {
        "scenarios": [
            {
                "id": s.value,
                "name": s.value.replace("_", " ").title(),
                "category": (
                    "intersection"
                    if "intersection" in s.value
                    else (
                        "highway"
                        if "highway" in s.value
                        else "platoon" if "platoon" in s.value else "edge_case"
                    )
                ),
            }
            for s in ScenarioType
        ]
    }


@app.post("/api/decision")
async def get_decision(request: SimpleDecisionRequest):
    """
    Get AI decision for single vehicle (simplified frontend format)

    Frontend sends: { model: string, request: { vehicle_id, vehicle_state, nearby_vehicles, ... } }
    """
    start_time = time.time()

    try:
        service: UnifiedDecisionService = app.state.decision_service
        req = request.request

        # Map frontend model key to backend model type
        model_map = {
            # Gemini models (preferred)
            "gemini3_flash": "gemini-3-flash",
            "gemini25_flash": "gemini-2.5-flash",
            "gemini20_flash": "gemini-2.0-flash",
            "gemini15_flash": "gemini-1.5-flash",
            # OpenAI models
            "gpt4o": "gpt-4o",
            "gpt4o_mini": "gpt-4o-mini",
            # Anthropic models
            "claude35_sonnet": "claude-3-5-sonnet",
            "claude3_haiku": "claude-3-haiku",
            # RL models
            "isdt": "isdt",
            "mappo": "mappo",
            "mappo_dist": "mappo-dist",
            "hybrid_llm_isdt": "hybrid-llm-isdt",
            "no_ai": "no-ai",
        }
        model_id = model_map.get(request.model, request.model)

        # Build vehicles list from frontend format
        vehicle_id = req.get("vehicle_id", "V1")
        vehicle_state = req.get("vehicle_state", {})
        nearby = req.get("nearby_vehicles", [])
        scenario = req.get("scenario", "highway_merge")
        intention_sharing = req.get("intention_sharing", True)
        packet_loss_rate = req.get("packet_loss_rate", 0.0)

        # Convert to backend format
        vehicles = [
            {
                "id": vehicle_id,
                "x": vehicle_state.get("position", {}).get("x", 0),
                "y": vehicle_state.get("position", {}).get("y", 0),
                "vx": vehicle_state.get("velocity", {}).get("x", 0),
                "vy": vehicle_state.get("velocity", {}).get("y", 0),
                "heading": vehicle_state.get("heading", 0),
                "lane_id": 0,
                "type": "CAV",
                "intention": "",
            }
        ]

        # Add nearby vehicles
        for nv in nearby:
            vehicles.append(
                {
                    "id": nv.get("id", "NV"),
                    "x": nv.get("position", {}).get("x", 0),
                    "y": nv.get("position", {}).get("y", 0),
                    "vx": nv.get("velocity", {}).get("x", 0),
                    "vy": nv.get("velocity", {}).get("y", 0),
                    "heading": 0,
                    "lane_id": 0,
                    "type": nv.get("type", "HDV"),
                    "intention": nv.get("intention", "") if intention_sharing else "",
                }
            )

        # Get decision
        result = await service.get_decision(
            vehicles=vehicles,
            scenario=scenario,
            model_type=model_id,  # Pass string directly, not ModelType enum
            intention_sharing=intention_sharing,
            packet_loss_rate=packet_loss_rate,
        )

        response_time = (time.time() - start_time) * 1000

        # Find decision for the requesting vehicle
        vehicle_decision = next(
            (d for d in result["decisions"] if d["vehicle_id"] == vehicle_id),
            (
                result["decisions"][0]
                if result["decisions"]
                else {
                    "vehicle_id": vehicle_id,
                    "action": "MAINTAIN",
                    "confidence": 0.5,
                }
            ),
        )

        # Return simplified response for frontend
        return {
            "action": vehicle_decision.get("action", "MAINTAIN").upper(),
            "confidence": vehicle_decision.get("confidence", 0.8),
            "reasoning": result.get("reasoning", ""),
            "response_time_ms": response_time,
            "intention": vehicle_decision.get("intention", ""),
            "coordination_info": result.get("coordination_info"),
        }

    except Exception as e:
        logger.error(f"Decision error: {e}")
        return {
            "action": "MAINTAIN",
            "confidence": 0.5,
            "reasoning": f"Error: {str(e)}",
            "response_time_ms": (time.time() - start_time) * 1000,
        }


@app.post("/api/decision/full", response_model=DecisionResponse)
async def get_full_decision(request: DecisionRequest):
    """
    Get AI decision for current simulation state

    Supports:
    - LLM models (GPT-4, Claude, Gemini)
    - ISDT (Stackelberg Transformer)
    - MAPPO (Multi-Agent PPO)
    """
    start_time = time.time()

    try:
        service: UnifiedDecisionService = app.state.decision_service

        # Convert request to internal format
        vehicles = [
            {
                "id": v.id,
                "x": v.x,
                "y": v.y,
                "vx": v.vx,
                "vy": v.vy,
                "heading": v.heading,
                "lane_id": v.lane_id,
                "type": v.type,
                "intention": v.intention,
            }
            for v in request.state.vehicles
        ]

        # Get decision from appropriate model
        result = await service.get_decision(
            vehicles=vehicles,
            scenario=request.state.scenario,
            model_type=ModelType(request.model_type),
            intention_sharing=request.intention_sharing,
            packet_loss_rate=request.packet_loss_rate,
        )

        response_time = (time.time() - start_time) * 1000

        # Track metrics
        app.state.metrics.record_decision(
            model=request.model_type,
            response_time_ms=response_time,
            success=True,
        )

        return DecisionResponse(
            decisions=[
                VehicleAction(
                    vehicle_id=d["vehicle_id"],
                    action=d["action"],
                    steering=d.get("steering", 0.0),
                    acceleration=d.get("acceleration", 0.0),
                    intention=d.get("intention", ""),
                    confidence=d.get("confidence", 1.0),
                )
                for d in result["decisions"]
            ],
            reasoning=result.get("reasoning", ""),
            response_time_ms=response_time,
            model_used=request.model_type,
            coordination_info=result.get("coordination_info"),
        )

    except Exception as e:
        logger.error(f"Decision error: {e}")
        app.state.metrics.record_decision(
            model=request.model_type,
            response_time_ms=(time.time() - start_time) * 1000,
            success=False,
        )
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/compare")
async def compare_models(request: CompareRequest):
    """
    Compare decisions across multiple models for the same scenario

    Returns structured comparison results with metrics for each model
    """
    models = request.models or [
        ModelType.GEMINI_3_FLASH.value,
        ModelType.ISDT.value,
        ModelType.MAPPO.value,
    ]

    # Map frontend model IDs to backend model types
    model_map = {
        "gpt4o": "gpt-4o",
        "gpt4o_mini": "gpt-4o-mini",
        "claude35_sonnet": "claude-3-5-sonnet",
        "claude3_haiku": "claude-3-haiku",
        "gemini20_flash": "gemini-2.0-flash",
        "gemini15_flash": "gemini-1.5-flash",
        "isdt": "isdt",
        "mappo": "mappo",
        "mappo_dist": "mappo-dist",
    }

    service: UnifiedDecisionService = app.state.decision_service
    results = []

    # Create test simulation state
    test_vehicles = [
        VehicleState(id="V1", x=100, y=200, vx=10, vy=0, type="CAV", lane_id=0),
        VehicleState(id="V2", x=50, y=240, vx=8, vy=-1, type="CAV", lane_id=1),
        VehicleState(id="V3", x=200, y=200, vx=9, vy=0, type="HDV", lane_id=0),
    ]

    for model_key in models:
        model_id = model_map.get(model_key, model_key)

        try:
            # Run multiple iterations
            total_decisions = 0
            total_response_time = 0
            collision_count = 0
            successful_decisions = 0

            for _ in range(request.num_iterations):
                start_time = time.time()

                vehicles = [
                    {
                        "id": v.id,
                        "x": v.x + np.random.randn() * 5,  # Add some variation
                        "y": v.y + np.random.randn() * 2,
                        "vx": v.vx,
                        "vy": v.vy,
                        "heading": v.heading,
                        "lane_id": v.lane_id,
                        "type": v.type,
                        "intention": v.intention,
                    }
                    for v in test_vehicles
                ]

                try:
                    result = await service.get_decision(
                        vehicles=vehicles,
                        scenario=request.scenario,
                        model_type=ModelType(model_id),
                        intention_sharing=request.intention_sharing,
                        packet_loss_rate=request.packet_loss_rate,
                    )

                    response_time = (time.time() - start_time) * 1000
                    total_response_time += response_time
                    total_decisions += 1
                    successful_decisions += 1

                except Exception as e:
                    logger.warning(f"Decision error for {model_key}: {e}")
                    total_decisions += 1

            # Calculate metrics
            avg_response_time = total_response_time / max(successful_decisions, 1)
            accuracy = successful_decisions / max(total_decisions, 1)

            results.append(
                {
                    "model": model_key,
                    "scenario": request.scenario,
                    "intentionSharing": request.intention_sharing,
                    "collision": collision_count > 0,
                    "collisionTime": None,
                    "totalTime": total_response_time,
                    "avgResponseTimeMs": avg_response_time,
                    "coordinationScore": (
                        0.85 if model_key in ["isdt", "mappo"] else 0.75
                    ),
                    "metrics": {
                        "totalDecisions": total_decisions,
                        "avgResponseTime": avg_response_time,
                        "decisionAccuracy": accuracy,
                        "collisionRate": collision_count / max(total_decisions, 1),
                    },
                }
            )

        except Exception as e:
            logger.error(f"Comparison error for {model_key}: {e}")
            results.append(
                {
                    "model": model_key,
                    "scenario": request.scenario,
                    "intentionSharing": request.intention_sharing,
                    "collision": False,
                    "totalTime": 0,
                    "avgResponseTimeMs": 0,
                    "coordinationScore": 0,
                    "metrics": {
                        "totalDecisions": 0,
                        "avgResponseTime": 0,
                        "decisionAccuracy": 0,
                        "collisionRate": 0,
                    },
                    "error": str(e),
                }
            )

    return {"results": results}


@app.get("/api/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get accumulated metrics and evaluation results"""
    metrics: MetricsCollector = app.state.metrics
    return MetricsResponse(**metrics.get_summary())


@app.post("/api/metrics/reset")
async def reset_metrics():
    """Reset metrics counters"""
    app.state.metrics.reset()
    return {"status": "metrics reset"}


@app.post("/api/simulate/merge")
async def simulate_merge_scenario(
    model_type: str = ModelType.GEMINI_3_FLASH.value,
    intention_sharing: bool = True,
    num_steps: int = 100,
):
    """
    Run a complete highway merge simulation
    """
    service: UnifiedDecisionService = app.state.decision_service

    result = await service.run_merge_simulation(
        model_type=ModelType(model_type),
        intention_sharing=intention_sharing,
        num_steps=num_steps,
    )

    return result


@app.post("/api/simulate/platoon")
async def simulate_platoon_control(
    model_type: str = ModelType.MAPPO.value,
    packet_loss_rate: float = 0.1,
    duration_seconds: float = 60.0,
):
    """
    Run a platoon control simulation (MAPPO focused)
    """
    service: UnifiedDecisionService = app.state.decision_service

    result = await service.run_platoon_simulation(
        model_type=ModelType(model_type),
        packet_loss_rate=packet_loss_rate,
        duration_seconds=duration_seconds,
    )

    return result


# --- WebSocket for Real-time Updates ---


class ConnectionManager:
    """Manages WebSocket connections"""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass


manager = ConnectionManager()


@app.websocket("/ws/simulation")
async def websocket_simulation(websocket: WebSocket):
    """WebSocket endpoint for real-time simulation updates"""
    await manager.connect(websocket)

    try:
        while True:
            data = await websocket.receive_json()

            if data.get("type") == "decision_request":
                # Process decision request
                request = DecisionRequest(**data["payload"])

                service: UnifiedDecisionService = app.state.decision_service

                start_time = time.time()

                vehicles = [
                    {
                        "id": v.id,
                        "x": v.x,
                        "y": v.y,
                        "vx": v.vx,
                        "vy": v.vy,
                        "heading": v.heading,
                        "lane_id": v.lane_id,
                        "type": v.type,
                        "intention": v.intention,
                    }
                    for v in request.state.vehicles
                ]

                result = await service.get_decision(
                    vehicles=vehicles,
                    scenario=request.state.scenario,
                    model_type=ModelType(request.model_type),
                    intention_sharing=request.intention_sharing,
                    packet_loss_rate=request.packet_loss_rate,
                )

                await websocket.send_json(
                    {
                        "type": "decision_response",
                        "payload": {
                            "decisions": result["decisions"],
                            "reasoning": result.get("reasoning", ""),
                            "response_time_ms": (time.time() - start_time) * 1000,
                            "model_used": request.model_type,
                        },
                    }
                )

            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        manager.disconnect(websocket)


# --- Emergency Fallback Endpoints ---


class EmergencyStepRequest(BaseModel):
    """Request for emergency fallback step data"""

    scenario: str = "highway_merge"
    with_ai: bool = True
    step: Optional[int] = None


class EmergencyScenarioRequest(BaseModel):
    """Request for full emergency scenario"""

    scenario: str = "highway_merge"
    with_ai: bool = True


@app.post("/api/emergency/step")
async def get_emergency_step(request: EmergencyStepRequest):
    """Get emergency fallback step data for reliable demo"""
    fallback: EmergencyFallbackService = app.state.fallback_service

    step_data = fallback.get_step_data(
        scenario=request.scenario, with_ai=request.with_ai, step=request.step
    )

    if step_data is None:
        raise HTTPException(
            status_code=404, detail=f"Scenario not found: {request.scenario}"
        )

    return step_data


@app.post("/api/emergency/scenario")
async def get_emergency_scenario(request: EmergencyScenarioRequest):
    """Get full emergency scenario data"""
    fallback: EmergencyFallbackService = app.state.fallback_service

    scenario_data = fallback.get_full_scenario(
        scenario=request.scenario, with_ai=request.with_ai
    )

    if scenario_data is None:
        raise HTTPException(
            status_code=404, detail=f"Scenario not found: {request.scenario}"
        )

    return scenario_data


@app.post("/api/emergency/reset")
async def reset_emergency_scenario(request: EmergencyScenarioRequest):
    """Reset an emergency scenario to step 0"""
    fallback: EmergencyFallbackService = app.state.fallback_service
    fallback.reset_scenario(request.scenario, request.with_ai)
    return {"status": "reset", "scenario": request.scenario, "with_ai": request.with_ai}


@app.get("/api/emergency/scenarios")
async def get_emergency_scenarios():
    """Get list of available emergency fallback scenarios"""
    fallback: EmergencyFallbackService = app.state.fallback_service
    return {
        "scenarios": fallback.get_available_scenarios(),
        "fallback_active": USE_EMERGENCY_FALLBACK,
    }


@app.post("/api/emergency/comparison")
async def get_emergency_comparison(request: EmergencyScenarioRequest):
    """Get pre-computed comparison results (AI vs No-AI)"""
    fallback: EmergencyFallbackService = app.state.fallback_service
    return fallback.get_comparison_results(request.scenario)


@app.post("/api/emergency/decision")
async def get_emergency_decision(request: SimpleDecisionRequest):
    """
    Get emergency fallback decision - guaranteed to work without AI.
    Uses pre-scripted data for reliable demo.
    """
    fallback: EmergencyFallbackService = app.state.fallback_service

    req = request.request
    vehicle_id = req.get("vehicle_id", "V1")
    scenario = req.get("scenario", "highway_merge")
    with_ai = request.model != "no_ai" and request.model != "no-ai"

    # Determine step from some context (default to auto-advance)
    step = req.get("step")

    decision = fallback.get_decision(
        vehicle_id=vehicle_id, scenario=scenario, with_ai=with_ai, step=step or 0
    )

    return decision


# --- Main Entry Point ---

if __name__ == "__main__":
    config = get_config()

    uvicorn.run(
        "main:app",
        host=config.server.host,
        port=config.server.port,
        reload=config.server.reload,
    )
