/**
 * Scripted Decision Service
 * 
 * Implements rule-based collision avoidance algorithms inspired by:
 * - ISDT (Intention-aware Stackelberg Decision Transformer)
 * - Q-FAIR-MIX (Fairness-aware Multi-Agent RL)
 * - MAPPO (Multi-Agent PPO)
 * 
 * This service provides deterministic, scripted decision-making
 * without requiring LLM/AI API calls.
 */

import { CarState, AIResponse, CarId, TrafficLightPhase, VehicleType, Scenario, CarAction } from "../types";
import { INTERSECTION_CENTER, BASE_SPEED, T_STEM_X, T_MAIN_Y } from "../constants";

// --- TYPE DEFINITIONS ---
type ActionType = 'accelerate' | 'brake' | 'maintain' | 'lane_left' | 'lane_right';

// --- CONSTANTS ---
const SAFE_DISTANCE = 50; // pixels
const CRITICAL_DISTANCE = 30; // pixels
const TTI_CRITICAL = 30; // frames
const TTI_SAFE = 60; // frames

// --- UTILITY FUNCTIONS ---

interface VehicleTelemetry {
  id: CarId;
  type: VehicleType;
  axis: 'Horizontal' | 'Vertical';
  distance: number;
  speed: number;
  tti: number; // Time to intersection
  position: { x: number; y: number };
  velocity: { x: number; y: number };
  intention: string;
}

const getConflictPoint = (scenario: Scenario): { x: number; y: number } => {
  if (scenario === Scenario.T_JUNCTION_MERGE) {
    return { x: T_STEM_X, y: T_MAIN_Y };
  }
  if (scenario === Scenario.AI_VS_JAYWALKER) {
    return { x: 300, y: 305 };
  }
  return INTERSECTION_CENTER;
};

const calculateDistance = (car: CarState, point: { x: number; y: number }): number => {
  return Math.sqrt(
    Math.pow(car.position.x - point.x, 2) + 
    Math.pow(car.position.y - point.y, 2)
  );
};

const calculateTelemetry = (cars: CarState[], scenario: Scenario): VehicleTelemetry[] => {
  const conflictPoint = getConflictPoint(scenario);
  
  return cars.map(car => {
    const distance = calculateDistance(car, conflictPoint);
    const speed = Math.max(Math.hypot(car.velocity.x, car.velocity.y), 0.01);
    const tti = Math.round(distance / speed);
    
    // Determine axis based on velocity or car ID
    let axis: 'Horizontal' | 'Vertical' = 'Horizontal';
    if (car.id === 'B' || car.id === 'D' || car.id === 'P1' || Math.abs(car.velocity.y) > Math.abs(car.velocity.x)) {
      axis = 'Vertical';
    }
    
    return {
      id: car.id,
      type: car.type,
      axis,
      distance: Math.round(distance),
      speed: parseFloat(speed.toFixed(2)),
      tti,
      position: { x: car.position.x, y: car.position.y },
      velocity: { x: car.velocity.x, y: car.velocity.y },
      intention: car.intention
    };
  });
};

/**
 * ISDT-inspired Priority Assignment
 * Assigns Stackelberg priority based on time-to-intersection
 * Leader acts first, followers condition on leader's action
 */
const assignStackelbergPriority = (telemetry: VehicleTelemetry[]): VehicleTelemetry[] => {
  // Sort by TTI - closest to intersection gets highest priority (leader)
  return [...telemetry].sort((a, b) => a.tti - b.tti);
};

/**
 * Q-FAIR-MIX inspired Fairness Check
 * Ensures no vehicle is unfairly delayed too long
 */
const calculateFairnessScore = (telemetry: VehicleTelemetry[]): number => {
  if (telemetry.length < 2) return 1.0;
  
  const delays = telemetry.map(t => t.tti);
  const maxDelay = Math.max(...delays);
  const minDelay = Math.min(...delays);
  const avgDelay = delays.reduce((a, b) => a + b, 0) / delays.length;
  
  // Fairness is high when delays are similar (Jain's fairness index inspired)
  const variance = delays.reduce((acc, d) => acc + Math.pow(d - avgDelay, 2), 0) / delays.length;
  const fairness = 1 / (1 + variance / 1000);
  
  return fairness;
};

/**
 * Calculate collision risk level
 */
type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

const calculateRisk = (telemetry: VehicleTelemetry[], scenario: Scenario): { level: RiskLevel; reason: string } => {
  if (telemetry.length < 2) {
    return { level: 'LOW', reason: 'Single vehicle - no conflict' };
  }
  
  // Check for pedestrian (VRU)
  const pedestrian = telemetry.find(t => t.type === VehicleType.PEDESTRIAN);
  if (pedestrian && pedestrian.distance < 150) {
    return { level: 'CRITICAL', reason: 'VRU in danger zone' };
  }
  
  // Find vehicles on conflicting paths
  const horizontal = telemetry.filter(t => t.axis === 'Horizontal');
  const vertical = telemetry.filter(t => t.axis === 'Vertical');
  
  if (horizontal.length > 0 && vertical.length > 0) {
    // Check for collision course
    const hClosest = Math.min(...horizontal.map(t => t.tti));
    const vClosest = Math.min(...vertical.map(t => t.tti));
    const timeGap = Math.abs(hClosest - vClosest);
    
    const hNearDist = Math.min(...horizontal.map(t => t.distance));
    const vNearDist = Math.min(...vertical.map(t => t.distance));
    
    if (timeGap < 10 && hNearDist < 100 && vNearDist < 100) {
      return { level: 'CRITICAL', reason: `Collision imminent (gap: ${timeGap}f)` };
    }
    
    if (timeGap < 20 && (hNearDist < 150 || vNearDist < 150)) {
      return { level: 'HIGH', reason: `High risk (gap: ${timeGap}f)` };
    }
    
    if (timeGap < TTI_SAFE) {
      return { level: 'MEDIUM', reason: `Approaching conflict (gap: ${timeGap}f)` };
    }
  }
  
  return { level: 'LOW', reason: 'No immediate conflict' };
};

// --- SCENARIO-SPECIFIC DECISION MAKERS ---

/**
 * 2-Car Intersection Decision (WITH AI coordination)
 */
const decide2CarIntersection = (
  cars: CarState[], 
  telemetry: VehicleTelemetry[],
  currentLight: TrafficLightPhase
): AIResponse => {
  const carA = telemetry.find(t => t.id === 'A');
  const carB = telemetry.find(t => t.id === 'B');
  
  if (!carA || !carB) {
    return {
      decisions: cars.map(c => ({ carId: c.id, action: 'maintain' })),
      trafficLightPhase: currentLight,
      reasoning: '⚙️ Maintaining current state'
    };
  }
  
  // Check if cars have passed the intersection
  const carAPassed = carA.position.x > INTERSECTION_CENTER.x + 100;
  const carBPassed = carB.position.y > INTERSECTION_CENTER.y + 100;
  
  if (carAPassed && carBPassed) {
    return {
      decisions: [
        { carId: 'A', action: 'maintain' },
        { carId: 'B', action: 'maintain' }
      ],
      trafficLightPhase: TrafficLightPhase.ALL_RED,
      reasoning: '✅ Both vehicles cleared intersection safely'
    };
  }
  
  if (carAPassed) {
    return {
      decisions: [
        { carId: 'A', action: 'maintain' },
        { carId: 'B', action: 'accelerate' }
      ],
      trafficLightPhase: TrafficLightPhase.VERTICAL_GREEN,
      reasoning: '✅ Car A cleared. Car B proceeding safely.'
    };
  }
  
  if (carBPassed) {
    return {
      decisions: [
        { carId: 'A', action: 'accelerate' as ActionType },
        { carId: 'B', action: 'maintain' as ActionType }
      ],
      trafficLightPhase: TrafficLightPhase.HORIZONTAL_GREEN,
      reasoning: '✅ Car B cleared. Car A proceeding safely.'
    };
  }
  
  // ISDT-style: Assign priority based on TTI
  const priority = assignStackelbergPriority([carA, carB]);
  const leader = priority[0]!;  // We know there are at least 2 elements
  const follower = priority[1]!;
  
  const leaderIsHorizontal = leader.axis === 'Horizontal';
  
  return {
    decisions: [
      { 
        carId: 'A', 
        action: (leaderIsHorizontal ? 'accelerate' : 'brake') as ActionType
      },
      { 
        carId: 'B', 
        action: (!leaderIsHorizontal ? 'accelerate' : 'brake') as ActionType
      }
    ],
    trafficLightPhase: leaderIsHorizontal 
      ? TrafficLightPhase.HORIZONTAL_GREEN 
      : TrafficLightPhase.VERTICAL_GREEN,
    reasoning: `🤖 ISDT Priority: ${leader.id} leads (TTI: ${leader.tti}f). ${follower.id} yields.`
  };
};

/**
 * 4-Car Intersection Decision (WITH AI coordination)
 */
const decide4CarIntersection = (
  cars: CarState[],
  telemetry: VehicleTelemetry[],
  currentLight: TrafficLightPhase
): AIResponse => {
  const carData = ['A', 'B', 'C', 'D'].map(id => {
    const t = telemetry.find(t => t.id === id);
    return t || null;
  }).filter((t): t is VehicleTelemetry => t !== null);
  
  // Check which cars have passed
  const passedStatus = {
    A: (carData.find(c => c.id === 'A')?.position.x ?? 0) > INTERSECTION_CENTER.x + 100,
    B: (carData.find(c => c.id === 'B')?.position.y ?? 0) > INTERSECTION_CENTER.y + 100,
    C: (carData.find(c => c.id === 'C')?.position.x ?? 1000) < INTERSECTION_CENTER.x - 100,
    D: (carData.find(c => c.id === 'D')?.position.y ?? 1000) < INTERSECTION_CENTER.y - 100,
  };
  
  const activeCars = carData.filter(c => !passedStatus[c.id as keyof typeof passedStatus]);
  
  if (activeCars.length === 0) {
    return {
      decisions: ['A', 'B', 'C', 'D'].map(id => ({ carId: id, action: 'maintain' as ActionType })),
      trafficLightPhase: TrafficLightPhase.ALL_RED,
      reasoning: '✅ All 4 vehicles cleared intersection safely'
    };
  }
  
  // ISDT-style priority assignment
  const priorityQueue = assignStackelbergPriority(activeCars);
  const leader = priorityQueue[0]!;
  const leaderIsHorizontal = leader.axis === 'Horizontal';
  
  const decisions: CarAction[] = ['A', 'B', 'C', 'D'].map(id => {
    const car = carData.find(c => c.id === id);
    if (!car || passedStatus[id as keyof typeof passedStatus]) {
      return { carId: id, action: 'maintain' as ActionType };
    }
    
    const sameDirection = car.axis === leader.axis;
    const isLeader = car.id === leader.id;
    
    if (isLeader) {
      return { carId: id, action: 'accelerate' as ActionType };
    } else if (sameDirection) {
      // Same direction but not leader - maintain safe distance
      return { carId: id, action: 'maintain' as ActionType };
    } else {
      // Different direction - yield
      return { carId: id, action: 'brake' as ActionType };
    }
  });
  
  return {
    decisions,
    trafficLightPhase: leaderIsHorizontal 
      ? TrafficLightPhase.HORIZONTAL_GREEN 
      : TrafficLightPhase.VERTICAL_GREEN,
    reasoning: `🤖 4-Car ISDT: ${leader.id} leads (${leader.axis}, TTI: ${leader.tti}f). Coordinating ${activeCars.length} vehicles.`
  };
};

/**
 * Jaywalker (VRU) Scenario Decision
 */
const decideJaywalker = (
  cars: CarState[],
  telemetry: VehicleTelemetry[],
  currentLight: TrafficLightPhase
): AIResponse => {
  const carA = telemetry.find(t => t.id === 'A' && t.type === VehicleType.CAR);
  const pedestrian = telemetry.find(t => t.type === VehicleType.PEDESTRIAN);
  
  if (!carA) {
    return {
      decisions: [{ carId: 'A', action: 'maintain' as ActionType }],
      trafficLightPhase: currentLight,
      reasoning: '⚙️ No car detected'
    };
  }
  
  if (!pedestrian) {
    return {
      decisions: [{ carId: 'A', action: 'accelerate' as ActionType }],
      trafficLightPhase: TrafficLightPhase.HORIZONTAL_GREEN,
      reasoning: '✅ Path clear - accelerating'
    };
  }
  
  // VRU Safety Logic
  const pedY = pedestrian.position.y;
  const carY = carA.position.y;
  const pedCrossed = pedY < carY - 30; // Pedestrian has crossed in front of car
  
  if (pedCrossed || pedestrian.distance > 150) {
    return {
      decisions: [
        { carId: 'A', action: 'accelerate' as ActionType },
        { carId: 'P1', action: 'maintain' as ActionType }
      ],
      trafficLightPhase: TrafficLightPhase.HORIZONTAL_GREEN,
      reasoning: '✅ VRU cleared path - safe to proceed'
    };
  }
  
  // Pedestrian in danger zone
  return {
    decisions: [
      { carId: 'A', action: 'brake' as ActionType },
      { carId: 'P1', action: 'maintain' as ActionType }
    ],
    trafficLightPhase: TrafficLightPhase.ALL_RED,
    reasoning: '⚠️ VRU PROTECTION: Emergency brake activated'
  };
};

/**
 * Highway Overtake Decision
 */
const decideHighwayOvertake = (
  cars: CarState[],
  telemetry: VehicleTelemetry[],
  currentLight: TrafficLightPhase
): AIResponse => {
  // Sort by x position (leading car first)
  const sortedByX = [...telemetry].sort((a, b) => b.position.x - a.position.x);
  
  const decisions: CarAction[] = sortedByX.map((car, index) => {
    if (index === 0) {
      // Front car maintains
      return { carId: car.id, action: 'maintain' as ActionType };
    }
    
    const frontCar = sortedByX[index - 1]!;
    const gap = Math.abs(car.position.x - frontCar.position.x);
    
    if (gap < 100) {
      // Too close - initiate overtake
      return { carId: car.id, action: 'lane_left' as ActionType };
    } else if (gap < 200) {
      // Maintain safe following
      return { carId: car.id, action: 'maintain' as ActionType };
    } else {
      // Safe to accelerate
      return { carId: car.id, action: 'accelerate' as ActionType };
    }
  });
  
  return {
    decisions,
    trafficLightPhase: TrafficLightPhase.OFF,
    reasoning: '🛣️ Highway mode: Coordinated overtaking maneuver'
  };
};

/**
 * T-Junction Merge Decision
 */
const decideTJunction = (
  cars: CarState[],
  telemetry: VehicleTelemetry[],
  currentLight: TrafficLightPhase
): AIResponse => {
  // Identify main road car and merging car
  const mainRoadCars = telemetry.filter(t => t.axis === 'Horizontal');
  const mergingCars = telemetry.filter(t => t.axis === 'Vertical');
  
  const decisions: CarAction[] = [];
  
  // Main road cars maintain or proceed
  mainRoadCars.forEach(car => {
    decisions.push({ carId: car.id, action: 'maintain' as ActionType });
  });
  
  // Merging car logic
  mergingCars.forEach(mergeCar => {
    if (mainRoadCars.length === 0) {
      // No main road traffic - safe to merge
      decisions.push({ carId: mergeCar.id, action: 'accelerate' as ActionType });
      return;
    }
    
    const closestMain = mainRoadCars.reduce((closest, car) => {
      return car.distance < closest.distance ? car : closest;
    }, mainRoadCars[0]!);
    
    if (closestMain.distance > 200) {
      // Safe gap - merge
      decisions.push({ carId: mergeCar.id, action: 'accelerate' as ActionType });
    } else if (closestMain.tti > mergeCar.tti + 20) {
      // We can make it - go
      decisions.push({ carId: mergeCar.id, action: 'accelerate' as ActionType });
    } else {
      // Yield to main road traffic
      decisions.push({ carId: mergeCar.id, action: 'brake' as ActionType });
    }
  });
  
  const anyMerging = decisions.some(d => 
    mergingCars.some(m => m.id === d.carId) && d.action === 'accelerate'
  );
  
  return {
    decisions,
    trafficLightPhase: anyMerging ? TrafficLightPhase.VERTICAL_GREEN : TrafficLightPhase.HORIZONTAL_GREEN,
    reasoning: anyMerging 
      ? '🔀 T-Junction: Gap detected - merging safely'
      : '🔀 T-Junction: Yielding to main road traffic'
  };
};

/**
 * Aggressive Human Driver Scenario
 */
const decideAIvsHuman = (
  cars: CarState[],
  telemetry: VehicleTelemetry[],
  currentLight: TrafficLightPhase
): AIResponse => {
  // AI car should always prioritize safety when facing aggressive human
  const aiCar = telemetry.find(t => t.intention.includes('AI') || t.id === 'A');
  const humanCar = telemetry.find(t => t.intention.includes('aggressive') || t.id === 'B');
  
  if (!aiCar || !humanCar) {
    return {
      decisions: cars.map(c => ({ carId: c.id, action: 'maintain' as ActionType })),
      trafficLightPhase: currentLight,
      reasoning: '⚙️ Monitoring situation'
    };
  }
  
  const risk = calculateRisk(telemetry, Scenario.AI_VS_HUMAN_DRIVER);
  
  if (risk.level === 'CRITICAL' || risk.level === 'HIGH') {
    // AI yields to prevent collision with aggressive driver
    return {
      decisions: [
        { carId: aiCar.id, action: 'brake' as ActionType },
        { carId: humanCar.id, action: 'maintain' as ActionType } // Human doesn't respond to AI
      ],
      trafficLightPhase: TrafficLightPhase.ALL_RED,
      reasoning: '🛡️ AI Safety: Yielding to unpredictable human driver'
    };
  }
  
  return {
    decisions: [
      { carId: aiCar.id, action: 'maintain' as ActionType },
      { carId: humanCar.id, action: 'maintain' as ActionType }
    ],
    trafficLightPhase: currentLight,
    reasoning: '👁️ AI Safety: Monitoring human driver behavior'
  };
};

// --- MAIN ENTRY POINT ---

/**
 * Get scripted traffic decision without LLM
 * Uses rule-based algorithms inspired by ISDT, Q-FAIR-MIX, and MAPPO
 */
export const getScriptedDecision = (
  cars: CarState[],
  currentLightPhase: TrafficLightPhase,
  scenario: Scenario
): AIResponse => {
  const telemetry = calculateTelemetry(cars, scenario);
  const risk = calculateRisk(telemetry, scenario);
  const fairness = calculateFairnessScore(telemetry);
  
  // Log telemetry for debugging
  console.log('[ScriptedDecision] Telemetry:', telemetry);
  console.log('[ScriptedDecision] Risk:', risk);
  console.log('[ScriptedDecision] Fairness:', fairness.toFixed(2));
  
  // Route to appropriate decision maker based on scenario
  switch (scenario) {
    case Scenario.WITH_AI_2_CARS:
    case Scenario.REAL_WORLD_LOCATION_AI:
      return decide2CarIntersection(cars, telemetry, currentLightPhase);
      
    case Scenario.WITH_AI_4_CARS:
      return decide4CarIntersection(cars, telemetry, currentLightPhase);
      
    case Scenario.AI_VS_JAYWALKER:
      return decideJaywalker(cars, telemetry, currentLightPhase);
      
    case Scenario.HIGHWAY_OVERTAKE:
      return decideHighwayOvertake(cars, telemetry, currentLightPhase);
      
    case Scenario.T_JUNCTION_MERGE:
      return decideTJunction(cars, telemetry, currentLightPhase);
      
    case Scenario.AI_VS_HUMAN_DRIVER:
      return decideAIvsHuman(cars, telemetry, currentLightPhase);
      
    // Non-AI scenarios - return default maintain actions
    case Scenario.NO_COMM_2_CARS:
    case Scenario.NO_COMM_4_CARS:
    case Scenario.MERGE_NO_INTENT:
    case Scenario.REAL_WORLD_LOCATION_NO_AI:
      return {
        decisions: cars.map(c => ({ carId: c.id, action: 'maintain' as ActionType })),
        trafficLightPhase: currentLightPhase,
        reasoning: '⚠️ No AI coordination - vehicles operating independently'
      };
      
    default:
      // Fallback: use basic collision avoidance
      if (risk.level === 'CRITICAL' && telemetry.length > 0) {
        const priority = assignStackelbergPriority(telemetry);
        const leader = priority[0]!;
        
        return {
          decisions: telemetry.map(t => ({
            carId: t.id,
            action: (t.id === leader.id ? 'accelerate' : 'brake') as ActionType
          })),
          trafficLightPhase: leader.axis === 'Horizontal' 
            ? TrafficLightPhase.HORIZONTAL_GREEN 
            : TrafficLightPhase.VERTICAL_GREEN,
          reasoning: `🚨 CRITICAL: Emergency coordination - ${leader.id} has priority`
        };
      }
      
      return {
        decisions: cars.map(c => ({ carId: c.id, action: 'maintain' as ActionType })),
        trafficLightPhase: currentLightPhase,
        reasoning: `⚙️ Scripted mode: ${risk.reason}`
      };
  }
};

/**
 * Check if scenario requires AI/LLM
 * Returns false for scenarios that can run with scripted decisions
 */
export const scenarioRequiresLLM = (scenario: Scenario): boolean => {
  // These scenarios can run entirely with scripted logic
  const scriptedScenarios = [
    Scenario.NO_COMM_2_CARS,
    Scenario.NO_COMM_4_CARS,
    Scenario.WITH_AI_2_CARS,
    Scenario.WITH_AI_4_CARS,
    Scenario.AI_VS_JAYWALKER,
    Scenario.AI_VS_HUMAN_DRIVER,
    Scenario.HIGHWAY_OVERTAKE,
    Scenario.MERGE_NO_INTENT,
    Scenario.MERGE_WITH_INTENT,
    Scenario.T_JUNCTION_MERGE,
    Scenario.REAL_WORLD_LOCATION_AI,
    Scenario.REAL_WORLD_LOCATION_NO_AI,
  ];
  
  return !scriptedScenarios.includes(scenario);
};
