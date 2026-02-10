"""
========================================
EMERGENCY FALLBACK VERSION - main.py
========================================

This is the EMERGENCY COPY for demo presentations.
It uses pre-scripted data and does NOT require AI/API services.

HOW TO USE:
1. Copy this file to: backend/main.py
2. Run: python main.py
3. Backend will serve pre-scripted fallback data

TO RESTORE NORMAL CODE:
1. Copy main_NORMAL.py back to backend/main.py
========================================
"""

import asyncio
import json
import logging
import time
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ========================================
# EMERGENCY MODE - ALWAYS USE FALLBACK DATA
# ========================================
USE_EMERGENCY_FALLBACK = True


# --- Pre-scripted Emergency Data ---

EMERGENCY_DATA = {
    "highway_merge_with_ai": {
        "scenario": "highway_merge",
        "total_steps": 100,
        "collision": False,
        "safety_score": 100.0,
        "steps": [
            {
                "step": i,
                "vehicles": [
                    {
                        "id": "CAV_1",
                        "x": 50 + i * 5,
                        "y": 200,
                        "vx": 25,
                        "vy": 0,
                        "type": "CAV",
                    },
                    {
                        "id": "HDV_1",
                        "x": 20 + i * 4,
                        "y": 240,
                        "vx": 20,
                        "vy": -0.3,
                        "type": "HDV",
                    },
                    {
                        "id": "CAV_2",
                        "x": 150 + i * 5,
                        "y": 200,
                        "vx": 25,
                        "vy": 0,
                        "type": "CAV",
                    },
                ],
                "ai_decision": {
                    "action": "DECELERATE" if 20 <= i <= 40 else "MAINTAIN",
                    "confidence": 0.95,
                    "reasoning": (
                        "Yielding to merging vehicle"
                        if 20 <= i <= 40
                        else "Safe to maintain speed"
                    ),
                },
                "collision": False,
            }
            for i in range(100)
        ],
    },
    "highway_merge_without_ai": {
        "scenario": "highway_merge",
        "total_steps": 50,
        "collision": True,
        "collision_step": 25,
        "safety_score": 0.0,
        "steps": [
            {
                "step": i,
                "vehicles": [
                    {
                        "id": "CAV_1",
                        "x": 50 + i * 5,
                        "y": 200,
                        "vx": 25,
                        "vy": 0,
                        "type": "CAV",
                    },
                    {
                        "id": "HDV_1",
                        "x": 20 + i * 5,
                        "y": 240 - i * 1.6,
                        "vx": 25,
                        "vy": -1.6,
                        "type": "HDV",
                    },
                    {
                        "id": "CAV_2",
                        "x": 150 + i * 5,
                        "y": 200,
                        "vx": 25,
                        "vy": 0,
                        "type": "CAV",
                    },
                ],
                "ai_decision": None,
                "collision": i >= 25,
                "collision_type": "SIDE_COLLISION" if i >= 25 else None,
            }
            for i in range(50)
        ],
    },
    "intersection_with_ai": {
        "scenario": "intersection",
        "total_steps": 100,
        "collision": False,
        "safety_score": 100.0,
        "steps": [
            {
                "step": i,
                "vehicles": [
                    {
                        "id": "CAV_1",
                        "x": 300,
                        "y": 100 + i * 4,
                        "vx": 0,
                        "vy": 20,
                        "type": "CAV",
                    },
                    {
                        "id": "HDV_1",
                        "x": 100 + i * 4,
                        "y": 300,
                        "vx": 20,
                        "vy": 0,
                        "type": "HDV",
                    },
                ],
                "ai_decision": {
                    "action": (
                        "STOP"
                        if 20 <= i <= 50
                        else "ACCELERATE" if i > 50 else "MAINTAIN"
                    ),
                    "confidence": 0.98,
                    "reasoning": (
                        "Stopping for cross traffic"
                        if 20 <= i <= 50
                        else "Safe to proceed"
                    ),
                },
                "collision": False,
            }
            for i in range(100)
        ],
    },
    "intersection_without_ai": {
        "scenario": "intersection",
        "total_steps": 50,
        "collision": True,
        "collision_step": 30,
        "safety_score": 0.0,
        "steps": [
            {
                "step": i,
                "vehicles": [
                    {
                        "id": "CAV_1",
                        "x": 300,
                        "y": 100 + i * 4,
                        "vx": 0,
                        "vy": 20,
                        "type": "CAV",
                    },
                    {
                        "id": "HDV_1",
                        "x": 100 + i * 4,
                        "y": 300,
                        "vx": 20,
                        "vy": 0,
                        "type": "HDV",
                    },
                ],
                "ai_decision": None,
                "collision": i >= 30,
                "collision_type": "T_BONE_COLLISION" if i >= 30 else None,
            }
            for i in range(50)
        ],
    },
}


# --- Pydantic Models ---


class VehicleState(BaseModel):
    id: str
    x: float
    y: float
    vx: float
    vy: float
    heading: float = 0.0
    type: str = "CAV"


class SimpleDecisionRequest(BaseModel):
    model: str = "gemini20_flash"
    request: Dict[str, Any]


class EmergencyStepRequest(BaseModel):
    scenario: str = "highway_merge"
    with_ai: bool = True
    step: Optional[int] = None


class EmergencyScenarioRequest(BaseModel):
    scenario: str = "highway_merge"
    with_ai: bool = True


# --- Application Lifecycle ---


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager"""
    logger.info("🚀 Starting EMERGENCY FALLBACK Backend...")
    logger.info("⚠️  EMERGENCY MODE ACTIVE - Using pre-scripted data only")
    logger.info(f"📦 Loaded {len(EMERGENCY_DATA)} emergency scenarios")
    yield
    logger.info("🛑 Shutting down...")


# --- FastAPI Application ---

app = FastAPI(
    title="Research Demo API - EMERGENCY MODE",
    description="Emergency fallback server using pre-scripted data",
    version="1.0.0-emergency",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- State Management ---

step_counters = {}


def get_scenario_key(scenario: str, with_ai: bool) -> str:
    suffix = "with_ai" if with_ai else "without_ai"
    return f"{scenario}_{suffix}"


def get_current_step(scenario: str, with_ai: bool) -> int:
    key = get_scenario_key(scenario, with_ai)
    return step_counters.get(key, 0)


def advance_step(scenario: str, with_ai: bool) -> int:
    key = get_scenario_key(scenario, with_ai)
    current = step_counters.get(key, 0)
    data = EMERGENCY_DATA.get(key)
    if data:
        max_steps = data["total_steps"]
        step_counters[key] = min(current + 1, max_steps - 1)
    return step_counters.get(key, 0)


def reset_step(scenario: str, with_ai: bool):
    key = get_scenario_key(scenario, with_ai)
    step_counters[key] = 0


# --- REST API Endpoints ---


@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "Research Demo API - EMERGENCY MODE",
        "version": "1.0.0-emergency",
        "emergency_mode": True,
        "message": "Using pre-scripted fallback data",
    }


@app.get("/api/models")
async def get_available_models():
    return [
        {
            "model_id": "gemini3_flash",
            "name": "Gemini 3 Flash",
            "provider": "Google",
            "type": "llm",
            "avg_response_ms": 45,
        },
        {
            "model_id": "isdt",
            "name": "ISDT",
            "provider": "Research",
            "type": "rl",
            "avg_response_ms": 12,
        },
        {
            "model_id": "mappo",
            "name": "MAPPO",
            "provider": "Research",
            "type": "rl",
            "avg_response_ms": 8,
        },
        {
            "model_id": "no_ai",
            "name": "No AI (Baseline)",
            "provider": "None",
            "type": "baseline",
            "avg_response_ms": 0,
        },
    ]


@app.get("/api/scenarios")
async def get_available_scenarios():
    return {
        "scenarios": [
            {"id": "highway_merge", "name": "Highway Merge", "category": "highway"},
            {"id": "intersection", "name": "Intersection", "category": "intersection"},
        ]
    }


@app.post("/api/decision")
async def get_decision(request: SimpleDecisionRequest):
    """Get AI decision using emergency fallback data"""
    start_time = time.time()

    req = request.request
    scenario = req.get("scenario", "highway_merge")
    with_ai = request.model != "no_ai" and request.model != "no-ai"

    key = get_scenario_key(scenario, with_ai)
    data = EMERGENCY_DATA.get(key)

    if not data:
        key = get_scenario_key("highway_merge", with_ai)
        data = EMERGENCY_DATA.get(key)

    step = get_current_step(scenario, with_ai)
    advance_step(scenario, with_ai)

    step_data = data["steps"][min(step, len(data["steps"]) - 1)]
    ai_decision = step_data.get("ai_decision")

    response_time = (time.time() - start_time) * 1000

    if ai_decision:
        return {
            "action": ai_decision["action"],
            "confidence": ai_decision["confidence"],
            "reasoning": ai_decision["reasoning"],
            "response_time_ms": response_time,
            "intention": f"Step {step}: {ai_decision['action']}",
            "emergency_fallback": True,
        }
    else:
        return {
            "action": "MAINTAIN",
            "confidence": 0.5,
            "reasoning": "No AI - baseline behavior",
            "response_time_ms": response_time,
            "intention": "",
            "emergency_fallback": True,
        }


@app.post("/api/emergency/step")
async def get_emergency_step(request: EmergencyStepRequest):
    """Get emergency fallback step data"""
    key = get_scenario_key(request.scenario, request.with_ai)
    data = EMERGENCY_DATA.get(key)

    if not data:
        raise HTTPException(
            status_code=404, detail=f"Scenario not found: {request.scenario}"
        )

    step = (
        request.step
        if request.step is not None
        else get_current_step(request.scenario, request.with_ai)
    )
    step = min(step, len(data["steps"]) - 1)

    return data["steps"][step]


@app.post("/api/emergency/scenario")
async def get_emergency_scenario(request: EmergencyScenarioRequest):
    """Get full emergency scenario data"""
    key = get_scenario_key(request.scenario, request.with_ai)
    data = EMERGENCY_DATA.get(key)

    if not data:
        raise HTTPException(
            status_code=404, detail=f"Scenario not found: {request.scenario}"
        )

    return data


@app.post("/api/emergency/reset")
async def reset_emergency_scenario(request: EmergencyScenarioRequest):
    """Reset scenario to step 0"""
    reset_step(request.scenario, request.with_ai)
    return {"status": "reset", "scenario": request.scenario, "with_ai": request.with_ai}


@app.get("/api/emergency/scenarios")
async def get_emergency_scenarios():
    """Get list of available emergency scenarios"""
    return {
        "scenarios": list(EMERGENCY_DATA.keys()),
        "fallback_active": True,
    }


@app.post("/api/emergency/comparison")
async def get_emergency_comparison(request: EmergencyScenarioRequest):
    """Get pre-computed comparison results"""
    with_ai_key = get_scenario_key(request.scenario, True)
    without_ai_key = get_scenario_key(request.scenario, False)

    with_ai_data = EMERGENCY_DATA.get(
        with_ai_key, EMERGENCY_DATA["highway_merge_with_ai"]
    )
    without_ai_data = EMERGENCY_DATA.get(
        without_ai_key, EMERGENCY_DATA["highway_merge_without_ai"]
    )

    return {
        "scenario": request.scenario,
        "comparison": {
            "with_ai": {
                "collision": with_ai_data["collision"],
                "safety_score": with_ai_data["safety_score"],
                "total_steps": with_ai_data["total_steps"],
            },
            "without_ai": {
                "collision": without_ai_data["collision"],
                "collision_step": without_ai_data.get("collision_step"),
                "safety_score": without_ai_data["safety_score"],
                "total_steps": without_ai_data["total_steps"],
            },
        },
        "emergency_fallback": True,
    }


@app.post("/api/compare")
async def compare_models():
    """Compare models using emergency fallback data"""
    return {
        "results": [
            {
                "model": "AI with Intention Sharing",
                "scenario": "highway_merge",
                "intentionSharing": True,
                "collision": False,
                "totalTime": 10000,
                "avgResponseTimeMs": 45,
                "coordinationScore": 0.95,
                "metrics": {
                    "totalDecisions": 100,
                    "avgResponseTime": 45,
                    "decisionAccuracy": 1.0,
                    "collisionRate": 0,
                },
            },
            {
                "model": "No AI (Baseline)",
                "scenario": "highway_merge",
                "intentionSharing": False,
                "collision": True,
                "collisionTime": 2500,
                "totalTime": 5000,
                "avgResponseTimeMs": 0,
                "coordinationScore": 0,
                "metrics": {
                    "totalDecisions": 0,
                    "avgResponseTime": 0,
                    "decisionAccuracy": 0,
                    "collisionRate": 1.0,
                },
            },
        ]
    }


@app.get("/api/metrics")
async def get_metrics():
    """Get emergency fallback metrics"""
    return {
        "collision_rate": 0.0,
        "avg_response_time_ms": 45.0,
        "coordination_score": 0.95,
        "intention_clarity": 0.92,
        "total_simulations": 100,
        "model_breakdown": {
            "gemini3_flash": {"collision_rate": 0.0, "avg_response_ms": 45},
            "isdt": {"collision_rate": 0.02, "avg_response_ms": 12},
            "mappo": {"collision_rate": 0.01, "avg_response_ms": 8},
            "no_ai": {"collision_rate": 0.35, "avg_response_ms": 0},
        },
    }


# --- Main Entry Point ---

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
