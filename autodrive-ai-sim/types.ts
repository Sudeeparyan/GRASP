
export interface Vector2 {
  x: number;
  y: number;
}

export enum CarId {
  A = 'A',
  B = 'B',
  C = 'C',
  D = 'D',
  P1 = 'P1', // Pedestrian
}

export enum VehicleType {
  CAR = 'CAR',
  PEDESTRIAN = 'PEDESTRIAN'
}

export enum RoadLayout {
  CROSSROAD = 'CROSSROAD',
  HIGHWAY = 'HIGHWAY',
  T_JUNCTION = 'T_JUNCTION'
}

export enum Scenario {
  // ============ INTERSECTION SCENARIOS ============
  // WITHOUT Intention Sharing: Vehicles don't communicate → COLLISION
  NO_COMM_2_CARS = 'NO_COMM_2_CARS',
  // WITH Intention Sharing: AI vehicles coordinate → AVOIDANCE
  WITH_AI_2_CARS = 'WITH_AI_2_CARS',
  // WITHOUT Intention Sharing: 4-way blind intersection → COLLISION
  NO_COMM_4_CARS = 'NO_COMM_4_CARS',
  // WITH Intention Sharing: 4-way AI coordination → AVOIDANCE
  WITH_AI_4_CARS = 'WITH_AI_4_CARS',
  
  // ============ EDGE CASE SCENARIOS ============
  // AI detects and avoids VRU (Vulnerable Road User)
  AI_VS_JAYWALKER = 'AI_VS_JAYWALKER',
  // AI vs aggressive human driver (demonstrates AI safety)
  AI_VS_HUMAN_DRIVER = 'AI_VS_HUMAN_DRIVER',

  // ============ HIGHWAY/MERGE SCENARIOS ============
  // Highway overtake with AI coordination
  HIGHWAY_OVERTAKE = 'HIGHWAY_OVERTAKE',
  // MERGE WITHOUT Intent: No communication → COLLISION (key demo scenario)
  MERGE_NO_INTENT = 'MERGE_NO_INTENT',
  // MERGE WITH Intent: Broadcast intention → SAFE MERGE (key demo scenario)
  MERGE_WITH_INTENT = 'MERGE_WITH_INTENT',

  // ============ T-JUNCTION ============
  T_JUNCTION_MERGE = 'T_JUNCTION_MERGE',

  // ============ REAL WORLD SIMULATION ============
  REAL_WORLD = 'REAL_WORLD',
  // Location-based WITH AI coordination → AVOIDANCE
  REAL_WORLD_LOCATION_AI = 'REAL_WORLD_LOCATION_AI',
  // Location-based WITHOUT AI → COLLISION
  REAL_WORLD_LOCATION_NO_AI = 'REAL_WORLD_LOCATION_NO_AI'
}

export enum TrafficLightPhase {
  OFF = 'OFF',
  FLASHING_RED = 'FLASHING_RED',
  ALL_RED = 'ALL_RED',
  VERTICAL_GREEN = 'VERTICAL_GREEN',
  HORIZONTAL_GREEN = 'HORIZONTAL_GREEN',
}

export interface MapData {
  locationName: string;
  description: string;
  detectedLayout: RoadLayout;
  recommendedSpeed: number;
  hasPedestrians: boolean;
  googleMapUri?: string;
  // Extended location data
  selectedLocation?: {
    country: string;
    city: string;
    area: string;
    street: string;
    streetType: string;
    lanes: number;
    trafficDensity: string;
    specialFeatures: string[];
    coordinates: { lat: number; lng: number };
    drivingSide: 'left' | 'right';
  };
}

export interface CarState {
  id: CarId;
  type: VehicleType;
  position: Vector2;
  velocity: Vector2; // Pixels per frame
  width: number;
  height: number;
  color: string;
  intention: string;
  crashed: boolean;
  lastAIUpdate?: number;
  targetLaneY?: number; // For lane changing smooth animation
}

export interface SimulationLog {
  timestamp: string;
  message: string;
  source: 'SYSTEM' | 'AI' | string;
}

export interface CarAction {
  carId: string;
  action: 'accelerate' | 'brake' | 'maintain' | 'lane_left' | 'lane_right';
}

export interface AIResponse {
  decisions: CarAction[];
  trafficLightPhase: TrafficLightPhase;
  reasoning: string;
}

export interface ViewOptions {
  showSensors: boolean;
  showVectors: boolean;
  showSafetyRadius: boolean;
}

// Kinematic bicycle model state for merge simulation
export interface KinematicVehicleState {
  x: number;      // Position x (m)
  y: number;      // Position y (m)
  psi: number;    // Heading angle (rad)
  v: number;      // Speed (m/s)
}

export interface MergeSimulationStep {
  t: number;
  leader: KinematicVehicleState;
  follower: KinematicVehicleState;
  distance: number;
  ttc: number;
  collision: boolean;
}

export interface MergeSimulationResult {
  scenario: 'no_intent' | 'intent';
  collision_flag: boolean;
  time_of_collision: number | null;
  min_distance: number;
  min_ttc: number;
  trajectory: MergeSimulationStep[];
}
