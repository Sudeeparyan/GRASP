// Scripted scenario service for emergency demo mode
// Loads pre-computed JSON scenarios and plays them back for deterministic demo

import { CarState, CarId, VehicleType, Scenario, TrafficLightPhase } from '../types';
import { CAR_WIDTH, CAR_HEIGHT, PEDESTRIAN_SIZE } from '../constants';

// JSON scenario structure
export interface ScenarioVehicle {
  id: string;
  position: { x: number; y: number };
  velocity: { vx: number; vy: number };
  heading: number;
  intention: string | null;
  crashed: boolean;
}

export interface ScenarioPedestrian {
  id: string;
  position: { x: number; y: number };
  velocity: { vx: number; vy: number };
  intention: string;
  crashed: boolean;
}

export interface ScenarioStep {
  step: number;
  timestamp: number;
  vehicles: ScenarioVehicle[];
  pedestrians?: ScenarioPedestrian[];
  traffic_light?: string;
  log?: string;
  collision_event?: {
    vehicles_involved: string[];
    collision_point: { x: number; y: number };
    root_cause: string;
    severity: string;
  };
  near_miss_event?: {
    distance: string;
    avoided_collision: boolean;
    reason: string;
  };
  ai_decisions?: Array<{
    vehicle_id: string;
    action: string;
    confidence: number;
    reasoning: string;
  }>;
  coordination?: {
    intention_broadcast: string[];
    acknowledgments: string[];
  };
}

export interface ScenarioJSON {
  scenario: string;
  mode: 'with_ai' | 'without_ai';
  description: string;
  total_steps: number;
  outcome: {
    collision: boolean;
    collision_step?: number;
    safety_score: number;
    avg_speed: number;
    near_misses: number;
    coordination_events: number;
  };
  initial_state: {
    vehicles: Array<{
      id: string;
      type: string;
      position: { x: number; y: number };
      velocity: { vx: number; vy: number };
      heading: number;
      intention: string | null;
      color?: string;
    }>;
    pedestrians?: Array<{
      id: string;
      type: string;
      position: { x: number; y: number };
      velocity: { vx: number; vy: number };
      intention: string;
      color?: string;
    }>;
    traffic_light?: string;
  };
  steps: ScenarioStep[];
  analysis?: {
    collision_cause?: string;
    success_reason?: string;
    ai_comparison?: string;
    safety_recommendation?: string;
  };
}

// Map scenario enum to JSON file paths
const SCENARIO_JSON_MAP: Partial<Record<Scenario, { withAI?: string; withoutAI?: string }>> = {
  [Scenario.NO_COMM_2_CARS]: {
    withoutAI: '/scenarios/intersection_without_ai.json'
  },
  [Scenario.WITH_AI_2_CARS]: {
    withAI: '/scenarios/intersection_with_ai.json'
  },
  [Scenario.NO_COMM_4_CARS]: {
    withoutAI: '/scenarios/intersection_4_cars_without_ai.json'
  },
  [Scenario.WITH_AI_4_CARS]: {
    withAI: '/scenarios/intersection_4_cars_with_ai.json'
  },
  [Scenario.AI_VS_JAYWALKER]: {
    withAI: '/scenarios/jaywalker_with_ai.json',
    withoutAI: '/scenarios/jaywalker_without_ai.json'
  },
  [Scenario.AI_VS_HUMAN_DRIVER]: {
    withAI: '/scenarios/human_driver_with_ai.json',
    withoutAI: '/scenarios/human_driver_without_ai.json'
  },
  [Scenario.HIGHWAY_OVERTAKE]: {
    withAI: '/scenarios/highway_overtake_with_ai.json',
    withoutAI: '/scenarios/highway_overtake_without_ai.json'
  },
  [Scenario.MERGE_NO_INTENT]: {
    withoutAI: '/scenarios/highway_merge_without_ai.json'
  },
  [Scenario.MERGE_WITH_INTENT]: {
    withAI: '/scenarios/highway_merge_with_ai.json'
  },
  [Scenario.T_JUNCTION_MERGE]: {
    withAI: '/scenarios/t_junction_with_ai.json',
    withoutAI: '/scenarios/t_junction_without_ai.json'
  },
  [Scenario.T_JUNCTION_NO_AI]: {
    withoutAI: '/scenarios/t_junction_without_ai.json'
  },
  [Scenario.T_JUNCTION_WITH_AI]: {
    withAI: '/scenarios/t_junction_with_ai.json'
  }
};

// Get color based on scenario type
const getVehicleColor = (id: string, isAI: boolean, defaultColor?: string): string => {
  if (defaultColor) return defaultColor;
  
  // AI vehicles: green/blue shades
  // Non-AI vehicles: red/orange shades
  const aiColors: Record<string, string> = {
    'A': '#10b981', // Emerald
    'B': '#3b82f6', // Blue
    'C': '#06b6d4', // Cyan
    'D': '#8b5cf6', // Purple
    'V1': '#10b981',
    'V2': '#3b82f6',
    'V3': '#06b6d4',
    'ego_0': '#10b981',
    'cav_1': '#3b82f6',
  };
  
  const nonAIColors: Record<string, string> = {
    'A': '#ef4444', // Red
    'B': '#f97316', // Orange
    'C': '#dc2626', // Dark Red
    'D': '#ea580c', // Burnt Orange
    'V1': '#ef4444',
    'V2': '#f97316',
    'V3': '#dc2626',
    'vehicle_1': '#f97316',
    'vehicle_2': '#dc2626',
    'hdv_0': '#6b7280',
    'hdv_1': '#9ca3af',
  };
  
  return isAI ? (aiColors[id] || '#10b981') : (nonAIColors[id] || '#ef4444');
};

// Convert JSON vehicle to CarState
const convertVehicleToCar = (
  vehicle: ScenarioVehicle | ScenarioPedestrian,
  isAI: boolean,
  isPedestrian: boolean = false,
  color?: string
): CarState => {
  const isHorizontal = Math.abs(vehicle.velocity.vx) > Math.abs(vehicle.velocity.vy);
  
  return {
    id: vehicle.id as CarId,
    type: isPedestrian ? VehicleType.PEDESTRIAN : VehicleType.CAR,
    position: { x: vehicle.position.x, y: vehicle.position.y },
    velocity: { x: vehicle.velocity.vx, y: vehicle.velocity.vy },
    width: isPedestrian ? PEDESTRIAN_SIZE : (isHorizontal ? CAR_HEIGHT : CAR_WIDTH),
    height: isPedestrian ? PEDESTRIAN_SIZE : (isHorizontal ? CAR_WIDTH : CAR_HEIGHT),
    color: color || getVehicleColor(vehicle.id, isAI),
    intention: vehicle.intention || 'Unknown',
    crashed: vehicle.crashed
  };
};

// Convert traffic light string to enum
const convertTrafficLight = (light?: string): TrafficLightPhase => {
  if (!light) return TrafficLightPhase.OFF;
  
  const mapping: Record<string, TrafficLightPhase> = {
    'OFF': TrafficLightPhase.OFF,
    'FLASHING_RED': TrafficLightPhase.FLASHING_RED,
    'ALL_RED': TrafficLightPhase.ALL_RED,
    'VERTICAL_GREEN': TrafficLightPhase.VERTICAL_GREEN,
    'HORIZONTAL_GREEN': TrafficLightPhase.HORIZONTAL_GREEN
  };
  
  return mapping[light] || TrafficLightPhase.OFF;
};

// Load scenario JSON
export const loadScenarioJSON = async (scenario: Scenario): Promise<ScenarioJSON | null> => {
  const mapping = SCENARIO_JSON_MAP[scenario];
  if (!mapping) {
    console.warn(`No JSON mapping for scenario: ${scenario}`);
    return null;
  }
  
  // Determine which JSON to load based on scenario type
  // Scenarios with "NO_COMM" or "NO_INTENT" or "NO_AI" are without AI
  // Scenarios with "WITH_AI" or "WITH_INTENT" or explicit AI scenarios are with AI
  const isNoAI = scenario.includes('NO_COMM') || scenario.includes('NO_INTENT') || scenario.includes('NO_AI');
  const isAIScenario = !isNoAI && (
    scenario.includes('WITH_AI') || 
    scenario.includes('WITH_INTENT') || 
    scenario.includes('INTENT') ||
    scenario === Scenario.AI_VS_JAYWALKER ||
    scenario === Scenario.AI_VS_HUMAN_DRIVER ||
    scenario === Scenario.HIGHWAY_OVERTAKE ||
    scenario === Scenario.MERGE_WITH_INTENT ||
    scenario === Scenario.T_JUNCTION_WITH_AI
  );
  
  // For scenarios with both options, pick based on the detection
  const jsonPath = isAIScenario ? (mapping.withAI || mapping.withoutAI) : (mapping.withoutAI || mapping.withAI);
  
  if (!jsonPath) {
    console.warn(`No JSON file for scenario: ${scenario}`);
    return null;
  }
  
  console.log(`Loading scenario: ${scenario}, isAI: ${isAIScenario}, path: ${jsonPath}`);
  
  try {
    const response = await fetch(jsonPath);
    if (!response.ok) {
      throw new Error(`Failed to load ${jsonPath}: ${response.status}`);
    }
    return await response.json();
  } catch (error) {
    console.error(`Error loading scenario JSON:`, error);
    return null;
  }
};

// Get cars for a specific step
export const getCarsForStep = (
  scenarioData: ScenarioJSON,
  stepIndex: number
): { cars: CarState[]; trafficLight: TrafficLightPhase; log?: string } => {
  const isAI = scenarioData.mode === 'with_ai';
  
  // Find the closest step (steps might not be sequential)
  const step = scenarioData.steps.find(s => s.step === stepIndex) ||
               scenarioData.steps[Math.min(Math.floor(stepIndex / 5), scenarioData.steps.length - 1)];
  
  if (!step) {
    // Return initial state if no step found
    const initial = scenarioData.initial_state;
    const cars = initial.vehicles.map(v => 
      convertVehicleToCar(
        { ...v, crashed: false } as ScenarioVehicle,
        isAI,
        false,
        v.color
      )
    );
    
    if (initial.pedestrians) {
      initial.pedestrians.forEach(p => {
        cars.push(convertVehicleToCar(
          { ...p, crashed: false } as ScenarioPedestrian,
          isAI,
          true,
          p.color
        ));
      });
    }
    
    return {
      cars,
      trafficLight: convertTrafficLight(initial.traffic_light)
    };
  }
  
  // Convert step vehicles to CarState
  const cars: CarState[] = step.vehicles.map(v => {
    const initialVehicle = scenarioData.initial_state.vehicles.find(iv => iv.id === v.id);
    return convertVehicleToCar(v, isAI, false, initialVehicle?.color);
  });
  
  // Add pedestrians if present
  if (step.pedestrians) {
    step.pedestrians.forEach(p => {
      const initialPed = scenarioData.initial_state.pedestrians?.find(ip => ip.id === p.id);
      cars.push(convertVehicleToCar(p, isAI, true, initialPed?.color || '#ffffff'));
    });
  }
  
  return {
    cars,
    trafficLight: convertTrafficLight(step.traffic_light),
    log: step.log
  };
};

// Get initial state from scenario
export const getInitialStateFromJSON = (
  scenarioData: ScenarioJSON
): { cars: CarState[]; trafficLight: TrafficLightPhase } => {
  return getCarsForStep(scenarioData, 0);
};

// Check if scenario has JSON data available
export const hasScenarioJSON = (scenario: Scenario): boolean => {
  return !!SCENARIO_JSON_MAP[scenario];
};

// Get scenario outcome
export const getScenarioOutcome = (scenarioData: ScenarioJSON) => {
  return scenarioData.outcome;
};

// Get scenario analysis
export const getScenarioAnalysis = (scenarioData: ScenarioJSON) => {
  return scenarioData.analysis;
};

// Interpolate between two steps for smoother animation
export const interpolateStep = (
  scenarioData: ScenarioJSON,
  currentStep: number,
  progress: number // 0 to 1 between steps
): { cars: CarState[]; trafficLight: TrafficLightPhase; log?: string } => {
  const steps = scenarioData.steps;
  const isAI = scenarioData.mode === 'with_ai';
  
  // Ensure we have steps
  if (!steps || steps.length === 0) {
    return {
      cars: [],
      trafficLight: TrafficLightPhase.OFF,
      log: undefined
    };
  }
  
  // Find current and next step indices
  let currentStepIndex = 0;
  let nextStepIndex = 0;
  
  for (let i = 0; i < steps.length; i++) {
    const step = steps[i];
    if (step && step.step <= currentStep) {
      currentStepIndex = i;
    }
    if (step && step.step > currentStep) {
      nextStepIndex = i;
      break;
    }
    nextStepIndex = i;
  }
  
  const currentData = steps[currentStepIndex];
  const nextData = steps[nextStepIndex] || currentData;
  
  // Safety check - if no data available, return empty state
  if (!currentData || !nextData) {
    return {
      cars: [],
      trafficLight: TrafficLightPhase.OFF,
      log: undefined
    };
  }
  
  // Calculate interpolation factor
  const stepDiff = nextData.step - currentData.step;
  const t = stepDiff > 0 ? ((currentStep - currentData.step) + progress) / stepDiff : 0;
  const clampedT = Math.max(0, Math.min(1, t));
  
  // Interpolate vehicle positions
  const cars: CarState[] = currentData.vehicles.map((v) => {
    const nextV = nextData.vehicles.find(nv => nv.id === v.id) || v;
    const initialVehicle = scenarioData.initial_state.vehicles.find(iv => iv.id === v.id);
    
    // Don't interpolate crashed vehicles
    if (v.crashed || nextV.crashed) {
      return convertVehicleToCar(v.crashed ? v : nextV, isAI, false, initialVehicle?.color);
    }
    
    // Linear interpolation
    const interpolated: ScenarioVehicle = {
      id: v.id,
      position: {
        x: v.position.x + (nextV.position.x - v.position.x) * clampedT,
        y: v.position.y + (nextV.position.y - v.position.y) * clampedT
      },
      velocity: {
        vx: v.velocity.vx + (nextV.velocity.vx - v.velocity.vx) * clampedT,
        vy: v.velocity.vy + (nextV.velocity.vy - v.velocity.vy) * clampedT
      },
      heading: v.heading,
      intention: nextV.intention || v.intention,
      crashed: v.crashed || nextV.crashed
    };
    
    return convertVehicleToCar(interpolated, isAI, false, initialVehicle?.color);
  });
  
  // Handle pedestrians
  if (currentData.pedestrians) {
    currentData.pedestrians.forEach((p) => {
      const nextP = nextData.pedestrians?.find(np => np.id === p.id) || p;
      const initialPed = scenarioData.initial_state.pedestrians?.find(ip => ip.id === p.id);
      
      const interpolated: ScenarioPedestrian = {
        id: p.id,
        position: {
          x: p.position.x + (nextP.position.x - p.position.x) * clampedT,
          y: p.position.y + (nextP.position.y - p.position.y) * clampedT
        },
        velocity: p.velocity,
        intention: nextP.intention || p.intention,
        crashed: p.crashed
      };
      
      cars.push(convertVehicleToCar(interpolated, isAI, true, initialPed?.color || '#ffffff'));
    });
  }
  
  return {
    cars,
    trafficLight: convertTrafficLight(currentData.traffic_light),
    log: currentData.log
  };
};

export default {
  loadScenarioJSON,
  getCarsForStep,
  getInitialStateFromJSON,
  hasScenarioJSON,
  getScenarioOutcome,
  getScenarioAnalysis,
  interpolateStep
};
