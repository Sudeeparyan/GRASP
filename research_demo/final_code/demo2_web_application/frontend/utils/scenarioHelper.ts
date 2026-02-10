
import { CarId, CarState, Scenario, TrafficLightPhase, VehicleType, RoadLayout, MapData } from '../types';
import {
  START_A, START_B, START_C, START_D, START_P1,
  HIGHWAY_START_FAST, HIGHWAY_START_SLOW,
  T_MAIN_START, T_MERGE_START,
  BASE_SPEED, PEDESTRIAN_SPEED,
  CAR_WIDTH, CAR_HEIGHT, PEDESTRIAN_SIZE
} from '../constants';

// Traffic light configuration per scenario
export interface TrafficLightConfig {
  hasTrafficLight: boolean;
  initialPhase: TrafficLightPhase;
  cyclePhases: TrafficLightPhase[];
  cycleDuration: number; // ms per phase
  aiControlled: boolean; // If true, AI decides phase; if false, auto-cycle
}

export const getTrafficLightConfig = (scenario: Scenario): TrafficLightConfig => {
  switch (scenario) {
    case Scenario.NO_COMM_2_CARS:
    case Scenario.NO_COMM_4_CARS:
      // No comm scenarios: flashing red only (no active signal control)
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.FLASHING_RED,
        cyclePhases: [TrafficLightPhase.FLASHING_RED],
        cycleDuration: 1000,
        aiControlled: false
      };

    case Scenario.WITH_AI_2_CARS:
    case Scenario.WITH_AI_4_CARS:
      // AI-controlled intersection scenarios - 5 second cycles
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.ALL_RED,
        cyclePhases: [TrafficLightPhase.VERTICAL_GREEN, TrafficLightPhase.ALL_RED, TrafficLightPhase.HORIZONTAL_GREEN, TrafficLightPhase.ALL_RED],
        cycleDuration: 5000,
        aiControlled: true
      };

    case Scenario.AI_VS_JAYWALKER:
      // Jaywalker scenario: horizontal green initially - 5 second cycles
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.HORIZONTAL_GREEN,
        cyclePhases: [TrafficLightPhase.HORIZONTAL_GREEN, TrafficLightPhase.ALL_RED],
        cycleDuration: 5000,
        aiControlled: true
      };

    case Scenario.AI_VS_HUMAN_DRIVER:
      // Human driver scenario: vertical green (human runs red) - 5 second cycles
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.VERTICAL_GREEN,
        cyclePhases: [TrafficLightPhase.VERTICAL_GREEN, TrafficLightPhase.ALL_RED, TrafficLightPhase.HORIZONTAL_GREEN, TrafficLightPhase.ALL_RED],
        cycleDuration: 5000,
        aiControlled: true
      };

    case Scenario.HIGHWAY_OVERTAKE:
    case Scenario.MERGE_NO_INTENT:
    case Scenario.MERGE_WITH_INTENT:
      // Highway: no traffic lights
      return {
        hasTrafficLight: false,
        initialPhase: TrafficLightPhase.OFF,
        cyclePhases: [],
        cycleDuration: 0,
        aiControlled: false
      };

    case Scenario.T_JUNCTION_MERGE:
      // T-Junction: traffic light for merge control - 5 second cycles
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.HORIZONTAL_GREEN,
        cyclePhases: [TrafficLightPhase.HORIZONTAL_GREEN, TrafficLightPhase.ALL_RED, TrafficLightPhase.VERTICAL_GREEN, TrafficLightPhase.ALL_RED],
        cycleDuration: 5000,
        aiControlled: true
      };

    case Scenario.REAL_WORLD:
      // Real world: AI controlled based on detected layout - 5 second cycles
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.ALL_RED,
        cyclePhases: [TrafficLightPhase.VERTICAL_GREEN, TrafficLightPhase.ALL_RED, TrafficLightPhase.HORIZONTAL_GREEN, TrafficLightPhase.ALL_RED],
        cycleDuration: 5000,
        aiControlled: true
      };

    case Scenario.REAL_WORLD_LOCATION_AI:
      // Real World Location with AI: Full AI coordination - 5 second cycles
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.ALL_RED,
        cyclePhases: [TrafficLightPhase.VERTICAL_GREEN, TrafficLightPhase.ALL_RED, TrafficLightPhase.HORIZONTAL_GREEN, TrafficLightPhase.ALL_RED],
        cycleDuration: 5000,
        aiControlled: true
      };

    case Scenario.REAL_WORLD_LOCATION_NO_AI:
      // Real World Location without AI: Dynamic signals but humans ignore them - 5 second cycles
      return {
        hasTrafficLight: true,
        initialPhase: TrafficLightPhase.ALL_RED,
        cyclePhases: [TrafficLightPhase.VERTICAL_GREEN, TrafficLightPhase.ALL_RED, TrafficLightPhase.HORIZONTAL_GREEN, TrafficLightPhase.ALL_RED],
        cycleDuration: 5000,
        aiControlled: false
      };

    default:
      return {
        hasTrafficLight: false,
        initialPhase: TrafficLightPhase.OFF,
        cyclePhases: [],
        cycleDuration: 0,
        aiControlled: false
      };
  }
};

// Get next traffic light phase in cycle
export const getNextTrafficLightPhase = (
  currentPhase: TrafficLightPhase,
  config: TrafficLightConfig
): TrafficLightPhase => {
  if (!config.hasTrafficLight || config.cyclePhases.length === 0) {
    return TrafficLightPhase.OFF;
  }

  const currentIndex = config.cyclePhases.indexOf(currentPhase);
  if (currentIndex === -1) {
    return config.cyclePhases[0] ?? TrafficLightPhase.OFF;
  }

  return config.cyclePhases[(currentIndex + 1) % config.cyclePhases.length] ?? TrafficLightPhase.OFF;
};

export const createCar = (
  id: CarId,
  pos: { x: number, y: number },
  vel: { x: number, y: number },
  color: string,
  horizontal: boolean,
  type: VehicleType = VehicleType.CAR
): CarState => ({
  id,
  type,
  position: { ...pos },
  velocity: vel,
  width: type === VehicleType.PEDESTRIAN ? PEDESTRIAN_SIZE : (horizontal ? CAR_HEIGHT : CAR_WIDTH),
  height: type === VehicleType.PEDESTRIAN ? PEDESTRIAN_SIZE : (horizontal ? CAR_WIDTH : CAR_HEIGHT),
  color,
  intention: type === VehicleType.PEDESTRIAN ? 'Crossing' : 'Cruising',
  crashed: false,
});

export const getInitialScenarioState = (scenario: Scenario, mapData?: MapData | null): { cars: CarState[], trafficLight: TrafficLightPhase, trafficLightConfig: TrafficLightConfig } => {
  let initialCars: CarState[] = [];
  const config = getTrafficLightConfig(scenario);
  let initialLight = config.initialPhase;

  // Real World Location-Based Setup (AI and Non-AI)
  if ((scenario === Scenario.REAL_WORLD_LOCATION_AI || scenario === Scenario.REAL_WORLD_LOCATION_NO_AI) && mapData?.selectedLocation) {
    const loc = mapData.selectedLocation;
    const speed = mapData.recommendedSpeed || BASE_SPEED;
    const isAI = scenario === Scenario.REAL_WORLD_LOCATION_AI;
    const lanes = loc.lanes || 2;
    const trafficMultiplier = loc.trafficDensity === 'high' ? 1.3 : loc.trafficDensity === 'medium' ? 1.0 : 0.7;
    
    // AI vehicles are green/blue, non-AI are red/orange
    const colorA = isAI ? '#10b981' : '#ef4444';
    const colorB = isAI ? '#3b82f6' : '#f97316';
    const colorC = isAI ? '#06b6d4' : '#dc2626';
    const colorD = isAI ? '#8b5cf6' : '#ea580c';

    if (loc.streetType === 'highway') {
      // Highway scenario with multiple vehicles - centered in lanes
      const hCarA = createCar(CarId.A, { x: 50, y: 230 }, { x: speed * 1.2 * trafficMultiplier, y: 0 }, colorA, true);
      const hCarB = createCar(CarId.B, { x: 300, y: 300 }, { x: speed * 0.8, y: 0 }, colorB, true);
      const hCarC = createCar(CarId.C, { x: 150, y: 370 }, { x: speed * 1.0, y: 0 }, colorC, true);
      
      hCarA.intention = isAI ? 'AI: Highway Cruising' : 'No AI: Fast Lane';
      hCarB.intention = isAI ? 'AI: Maintaining Gap' : 'No AI: Slow Vehicle';
      hCarC.intention = isAI ? 'AI: Lane Monitoring' : 'No AI: Following';
      
      initialCars = [hCarA, hCarB, hCarC];
      initialLight = TrafficLightPhase.OFF;
      
    } else if (loc.streetType === 'merge') {
      // Merge scenario - critical for showing AI vs Non-AI difference
      // Use proper lane positions: Top lane (230), Mid lane (300), Bot lane (370)
      const mergeSpeed = speed * trafficMultiplier;
      const mergingCar = createCar(CarId.A, { x: 200, y: 230 }, { x: mergeSpeed * 0.8, y: 0 }, colorA, true);
      const mainLaneCar = createCar(CarId.B, { x: 150, y: 300 }, { x: mergeSpeed * 1.1, y: 0 }, colorB, true);
      const followingCar = createCar(CarId.C, { x: 50, y: 300 }, { x: mergeSpeed * 0.9, y: 0 }, colorC, true);
      
      if (isAI) {
        mergingCar.intention = 'AI: Broadcasting Merge Intent';
        mainLaneCar.intention = 'AI: Received Intent - Creating Gap';
        followingCar.intention = 'AI: Adjusting Speed';
      } else {
        mergingCar.intention = 'No Comm: Blind Merge Attempt';
        mainLaneCar.intention = 'No Comm: Unaware of Merge';
        followingCar.intention = 'No Comm: Maintaining Speed';
      }
      
      initialCars = [mergingCar, mainLaneCar, followingCar];
      initialLight = TrafficLightPhase.OFF;
      
    } else if (loc.streetType === 't-junction') {
      // T-Junction scenario
      const tCarA = createCar(CarId.A, T_MAIN_START, { x: speed * trafficMultiplier, y: 0 }, colorA, true);
      const tCarB = createCar(CarId.B, T_MERGE_START, { x: 0, y: speed * 0.8 }, colorB, false);
      
      tCarA.intention = isAI ? 'AI: Main Road Priority' : 'No AI: Main Road';
      tCarB.intention = isAI ? 'AI: Yield & Coordinate' : 'No AI: Attempting Merge';
      
      initialCars = [tCarA, tCarB];
      initialLight = isAI ? TrafficLightPhase.HORIZONTAL_GREEN : TrafficLightPhase.FLASHING_RED;
      
    } else if (loc.streetType === 'roundabout') {
      // Roundabout - multiple entry points
      const speedFactor = speed * trafficMultiplier * 0.7; // Slower for roundabout
      const carA = createCar(CarId.A, { x: 400, y: 150 }, { x: 0, y: speedFactor }, colorA, false);
      const carB = createCar(CarId.B, { x: 550, y: 300 }, { x: -speedFactor, y: 0 }, colorB, true);
      const carC = createCar(CarId.C, { x: 400, y: 450 }, { x: 0, y: -speedFactor }, colorC, false);
      const carD = createCar(CarId.D, { x: 250, y: 300 }, { x: speedFactor, y: 0 }, colorD, true);
      
      carA.intention = isAI ? 'AI: Roundabout Entry N' : 'No AI: Entering N';
      carB.intention = isAI ? 'AI: Yielding to Traffic' : 'No AI: Entering E';
      carC.intention = isAI ? 'AI: Coordinated Entry S' : 'No AI: Entering S';
      carD.intention = isAI ? 'AI: Safe Gap Detection' : 'No AI: Entering W';
      
      initialCars = [carA, carB, carC, carD];
      initialLight = TrafficLightPhase.OFF;
      
    } else {
      // Default: Intersection (crossroad)
      const intersectionSpeed = speed * trafficMultiplier;
      const carA = createCar(CarId.A, START_A, { x: intersectionSpeed, y: 0 }, colorA, true);
      const carB = createCar(CarId.B, START_B, { x: 0, y: intersectionSpeed }, colorB, false);
      
      carA.intention = isAI ? 'AI: Cross-traffic Aware' : 'No AI: Proceeding Blind';
      carB.intention = isAI ? 'AI: V2V Coordination' : 'No AI: No Communication';
      
      // Add more cars for high traffic density
      if (loc.trafficDensity === 'high') {
        const carC = createCar(CarId.C, START_C, { x: -intersectionSpeed, y: 0 }, colorC, true);
        const carD = createCar(CarId.D, START_D, { x: 0, y: -intersectionSpeed }, colorD, false);
        carC.intention = isAI ? 'AI: Intersection Protocol' : 'No AI: Opposing Traffic';
        carD.intention = isAI ? 'AI: Priority Negotiation' : 'No AI: Crossing';
        initialCars = [carA, carB, carC, carD];
      } else {
        initialCars = [carA, carB];
      }
      
      // Add pedestrians if the location has them
      if (mapData.hasPedestrians) {
        const p1 = createCar(CarId.P1, START_P1, { x: 0, y: -PEDESTRIAN_SPEED }, '#fff', false, VehicleType.PEDESTRIAN);
        p1.intention = 'Pedestrian Crossing';
        initialCars.push(p1);
      }
      
      initialLight = isAI ? TrafficLightPhase.ALL_RED : TrafficLightPhase.FLASHING_RED;
    }
    
    return { cars: initialCars, trafficLight: initialLight, trafficLightConfig: config };
  }

  // Real World Dynamic Setup (AI search mode)
  if (scenario === Scenario.REAL_WORLD && mapData) {
    const speed = (mapData.recommendedSpeed || BASE_SPEED) / 2; // Scale speed for canvas

    if (mapData.detectedLayout === RoadLayout.HIGHWAY) {
      const hCarA = createCar(CarId.A, HIGHWAY_START_FAST, { x: speed * 1.5, y: 0 }, '#6366f1', true);
      const hCarB = createCar(CarId.B, HIGHWAY_START_SLOW, { x: speed * 0.8, y: 0 }, '#ec4899', true);
      hCarA.intention = 'Real World Highway';
      initialCars = [hCarA, hCarB];
      initialLight = TrafficLightPhase.OFF; // No traffic lights on highway
    } else if (mapData.detectedLayout === RoadLayout.T_JUNCTION) {
      const tCarA = createCar(CarId.A, T_MAIN_START, { x: speed, y: 0 }, '#6366f1', true);
      const tCarB = createCar(CarId.B, T_MERGE_START, { x: 0, y: speed }, '#ec4899', false);
      tCarB.intention = 'Merging';
      initialCars = [tCarA, tCarB];
      initialLight = TrafficLightPhase.HORIZONTAL_GREEN; // Main road has priority
    } else {
      // Default Crossroad
      const carA = createCar(CarId.A, START_A, { x: speed, y: 0 }, '#6366f1', true);
      const carB = createCar(CarId.B, START_B, { x: 0, y: speed }, '#ec4899', false);
      initialCars = [carA, carB];
      if (mapData.hasPedestrians) {
        const p1 = createCar(CarId.P1, START_P1, { x: 0, y: -PEDESTRIAN_SPEED }, '#fff', false, VehicleType.PEDESTRIAN);
        initialCars.push(p1);
      }
      initialLight = TrafficLightPhase.ALL_RED;
    }
    return { cars: initialCars, trafficLight: initialLight, trafficLightConfig: config };
  }

  // Predefined Scenarios - Different configs for AI vs Non-AI
  // Speed factor: Non-AI scenarios use faster speeds to ensure collision
  const isAIScenario = scenario.includes('AI') && !scenario.includes('NO_COMM');
  const speedFactor = isAIScenario ? 1.0 : 1.3; // Non-AI moves faster → harder to avoid
  
  // Colors: AI = Green/Blue (safe), Non-AI = Red/Orange (danger)
  const colorA = isAIScenario ? '#10b981' : '#ef4444'; // Green vs Red
  const colorB = isAIScenario ? '#3b82f6' : '#f97316'; // Blue vs Orange
  const colorC = isAIScenario ? '#06b6d4' : '#dc2626'; // Cyan vs Dark Red
  const colorD = isAIScenario ? '#8b5cf6' : '#ea580c'; // Purple vs Burnt Orange
  
  const carA = createCar(CarId.A, START_A, { x: BASE_SPEED * speedFactor, y: 0 }, colorA, true);
  const carB = createCar(CarId.B, START_B, { x: 0, y: BASE_SPEED * speedFactor }, colorB, false);
  const carC = createCar(CarId.C, START_C, { x: -BASE_SPEED * speedFactor, y: 0 }, colorC, true);
  const carD = createCar(CarId.D, START_D, { x: 0, y: -BASE_SPEED * speedFactor }, colorD, false);

  switch (scenario) {
    case Scenario.NO_COMM_2_CARS:
      // NO INTENTION SHARING: Both cars blind to each other → COLLISION
      carA.intention = '⚠️ NO COMM: Blind to cross traffic';
      carB.intention = '⚠️ NO COMM: No awareness of Car A';
      initialCars = [carA, carB];
      break;
    case Scenario.WITH_AI_2_CARS:
      // WITH INTENTION SHARING: AI coordinates → AVOIDANCE
      carA.intention = '✅ AI: Broadcasting position & intent';
      carB.intention = '✅ AI: Received A\'s intent → Yielding';
      initialCars = [carA, carB];
      break;
    case Scenario.NO_COMM_4_CARS:
      // 4-WAY NO COMM: All blind → HIGH COLLISION RISK
      carA.intention = '⚠️ NO COMM: Proceeding blind';
      carB.intention = '⚠️ NO COMM: No coordination';
      carC.intention = '⚠️ NO COMM: Cannot see others';
      carD.intention = '⚠️ NO COMM: Collision imminent';
      initialCars = [carA, carB, carC, carD];
      break;
    case Scenario.WITH_AI_4_CARS:
      // 4-WAY AI: Full coordination → SAFE PASSAGE
      carA.intention = '✅ AI: Priority 1 - Proceeding';
      carB.intention = '✅ AI: Priority 2 - Waiting for A';
      carC.intention = '✅ AI: Priority 3 - Queued';
      carD.intention = '✅ AI: Priority 4 - Safe distance';
      initialCars = [carA, carB, carC, carD];
      break;
    case Scenario.AI_VS_JAYWALKER:
      const p1 = createCar(CarId.P1, START_P1, { x: 0, y: -PEDESTRIAN_SPEED }, '#fff', false, VehicleType.PEDESTRIAN);
      initialCars = [carA, p1];
      initialLight = TrafficLightPhase.HORIZONTAL_GREEN;
      break;
    case Scenario.AI_VS_HUMAN_DRIVER:
      // AI car (green) follows traffic rules strictly - starts from north going south (vertical)
      // Human driver (rose/red) may run red lights - starts from west going east (horizontal)
      const carB_AI = createCar(CarId.B, START_B, { x: 0, y: BASE_SPEED }, '#10b981', false);
      carB_AI.intention = 'AI: Following Rules';
      const carA_Human = createCar(CarId.A, START_A, { x: BASE_SPEED * 1.5, y: 0 }, '#f43f5e', true);
      carA_Human.intention = 'HUMAN: Reckless Driver';
      initialCars = [carB_AI, carA_Human];
      // Start with VERTICAL_GREEN - AI has green, Human has RED
      // Human may run the red light causing potential collision
      // AI should detect and avoid
      initialLight = TrafficLightPhase.VERTICAL_GREEN;
      break;
    case Scenario.HIGHWAY_OVERTAKE:
      const hCarA = createCar(CarId.A, HIGHWAY_START_FAST, { x: BASE_SPEED * 1.5, y: 0 }, '#ef4444', true);
      const hCarB = createCar(CarId.B, HIGHWAY_START_SLOW, { x: BASE_SPEED * 0.8, y: 0 }, '#3b82f6', true);
      hCarA.intention = 'EMERGENCY MODE';
      hCarB.intention = 'Cruising';
      initialCars = [hCarA, hCarB];
      break;
    case Scenario.MERGE_NO_INTENT:
      // === KEY DEMO SCENARIO: NO INTENTION SHARING ===
      // Merging car in top lane (230), must merge to middle lane (300)
      // Proactive car is in middle lane - NO COMMUNICATION
      // Result: COLLISION due to late reaction (no warning)
      const blindMerging = createCar(CarId.A, { x: 290, y: 230 }, { x: BASE_SPEED * 0.8, y: 0 }, '#f59e0b', true);
      const blindProactive = createCar(CarId.B, { x: 250, y: 300 }, { x: BASE_SPEED * 0.7, y: 0 }, '#ef4444', true);
      blindMerging.intention = '⚠️ OBSTACLE! Must Merge (NO BROADCAST)';
      blindProactive.intention = '⚠️ UNAWARE: No warning received!';
      initialCars = [blindMerging, blindProactive];
      break;
    case Scenario.MERGE_WITH_INTENT:
      // === KEY DEMO SCENARIO: WITH INTENTION SHARING ===
      // Merging car in top lane (230) broadcasts intent BEFORE merging to middle (300)
      // Proactive car receives intent → speeds up to create gap
      // Result: SAFE MERGE through coordination
      const smartMerging = createCar(CarId.A, { x: 290, y: 230 }, { x: BASE_SPEED * 0.6, y: 0 }, '#10b981', true);
      const smartProactive = createCar(CarId.B, { x: 250, y: 300 }, { x: BASE_SPEED * 0.6, y: 0 }, '#3b82f6', true);
      smartMerging.intention = '✅ BROADCASTING: Need to merge right!';
      smartProactive.intention = '✅ INTENT RECEIVED: Accelerating to clear path!';
      initialCars = [smartMerging, smartProactive];
      break;
    case Scenario.T_JUNCTION_MERGE:
      const tCarA = createCar(CarId.A, T_MAIN_START, { x: BASE_SPEED, y: 0 }, '#6366f1', true);
      const tCarB = createCar(CarId.B, T_MERGE_START, { x: 0, y: BASE_SPEED }, '#ec4899', false);
      tCarB.intention = 'Merging';
      initialCars = [tCarA, tCarB];
      initialLight = TrafficLightPhase.HORIZONTAL_GREEN; // Main road priority
      break;
  }

  // Traffic light initial phase is now handled by config
  // Only override if not already set by specific scenario
  if (initialLight === TrafficLightPhase.OFF) {
    initialLight = config.initialPhase;
  }

  return { cars: initialCars, trafficLight: initialLight, trafficLightConfig: config };
};
