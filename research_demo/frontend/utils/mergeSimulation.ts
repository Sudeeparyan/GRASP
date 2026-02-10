/**
 * INTENTION-BASED Merge Simulation
 * 
 * KEY CONCEPT: Demonstrating the value of INTENTION SHARING in autonomous driving
 * 
 * SCENARIO:
 * - Merging car (top lane) sees OBSTACLE ahead → must merge down
 * - Proactive car (bottom lane) is alongside
 * 
 * WITHOUT INTENTION SHARING (no_intent):
 * - Merging car starts merging WITHOUT broadcasting
 * - Proactive car has NO WARNING → reacts too late
 * - Result: COLLISION (demonstrates the problem)
 * 
 * WITH INTENTION SHARING (intent):
 * - Merging car BROADCASTS "I need to merge" BEFORE acting
 * - Proactive car RECEIVES intent → accelerates to create gap
 * - Result: SAFE MERGE (demonstrates the solution)
 */

// ============== SIMPLE TYPES ==============
export interface VehicleState {
  x: number;      // X position (meters)
  y: number;      // Y position (meters) - positive = top lane
  psi: number;    // Heading angle (rad)
  v: number;      // Speed (m/s)
}

export interface VehicleControl {
  steer: number;
  accel: number;
}

export interface SimulationStep {
  t: number;
  leader: VehicleState;
  follower: VehicleState;
  leader_control: VehicleControl;
  follower_control: VehicleControl;
  distance: number;
  ttc: number;
  collision: boolean;
}

export interface SimulationResult {
  scenario: 'no_intent' | 'intent';
  collision_flag: boolean;
  time_of_collision: number | null;
  min_distance: number;
  min_ttc: number;
  trajectory: SimulationStep[];
}

// ============== SIMULATION CONFIG ==============
export const SIM_CONFIG = {
  dt: 0.05,             // Time step (seconds)
  sim_duration: 4.0,    // Total simulation time (seconds)
  collision_threshold: 2.0, // Collision distance threshold (meters)
  T_INTENT_BROADCAST: 0.3,  // Time when intent is BROADCAST (early warning)
  T_MERGE_START: 0.8,       // Time when physical merge begins
};

// Lane positions (Y coordinate in meters)
export const LANE_LEFT_Y = 1.75;   // Top lane (merging car starts here)
export const LANE_RIGHT_Y = -1.75; // Bottom lane (proactive car)

// ============== CORE SIMULATION ==============
export function simulateMergeScenario(scenario: 'no_intent' | 'intent'): SimulationResult {
  const { dt, sim_duration, collision_threshold } = SIM_CONFIG;
  const steps = Math.floor(sim_duration / dt);
  
  // Initial positions - BOTH cars start at similar X positions (side by side)
  // This creates a critical situation where coordination is essential
  // Merging car: top lane, will merge down due to obstacle ahead
  // Proactive car: bottom lane, moving alongside merging car
  let leader: VehicleState = { x: 20, y: LANE_LEFT_Y, psi: 0, v: 15 };   // Merging car (top)
  let follower: VehicleState = { x: 18, y: LANE_RIGHT_Y, psi: 0, v: 15 }; // Proactive car (bottom)
  
  const trajectory: SimulationStep[] = [];
  let collision_flag = false;
  let time_of_collision: number | null = null;
  let min_distance = Infinity;
  let min_ttc = Infinity;
  
  // Key timing constants (in seconds)
  const INTENT_BROADCAST = 0.3;  // When merging car broadcasts intent (WITH INTENT only)
  const MERGE_START = 0.8;       // When physical merge begins
  const MERGE_END = 2.0;         // When merge completes
  
  for (let i = 0; i <= steps; i++) {
    const t = i * dt;
    
    // ========== MERGING CAR BEHAVIOR (always the same) ==========
    let leader_steer = 0;
    let leader_accel = 0;
    
    if (t < MERGE_START) {
      // Cruising in top lane, sees obstacle ahead
      leader_accel = 0;
      leader.y = LANE_LEFT_Y; // Stay in top lane
    } else if (t < MERGE_END) {
      // MERGING DOWN - linear interpolation from top to bottom lane
      const merge_progress = (t - MERGE_START) / (MERGE_END - MERGE_START);
      leader.y = LANE_LEFT_Y + (LANE_RIGHT_Y - LANE_LEFT_Y) * merge_progress;
      leader_accel = -1; // Slow down while merging
    } else {
      // Merged, stay in bottom lane
      leader.y = LANE_RIGHT_Y;
      leader_accel = 0.5;
    }
    
    // ========== PROACTIVE CAR BEHAVIOR (THE KEY DIFFERENCE) ==========
    // This is where INTENTION SHARING makes the difference!
    let follower_accel = 0;
    let follower_steer = 0;
    
    if (scenario === 'intent') {
      // ============================================================
      // WITH INTENTION SHARING: 
      // - Merging car broadcasts "I need to merge" at t=0.3 (BEFORE merge)
      // - Proactive car receives this intent and PROACTIVELY accelerates
      // - This creates a gap for safe merging
      // ============================================================
      if (t >= INTENT_BROADCAST) {
        // Got the broadcast message at t=0.3 (before merge at t=0.8)
        // Proactive car accelerates EARLY to create space
        follower_accel = 4.5; // Strong acceleration to get ahead
      } else {
        follower_accel = 0; // Normal cruising before intent received
      }
    } else {
      // ============================================================
      // WITHOUT INTENTION SHARING:
      // - Merging car starts merging WITHOUT any broadcast
      // - Proactive car only reacts when it SEES the car entering its lane
      // - This is TOO LATE to avoid collision
      // ============================================================
      if (t >= MERGE_START + 0.4) {
        // Finally notices the car entering lane - EMERGENCY BRAKE!
        // But it's too late - cars are too close
        follower_accel = -8.0; // Maximum emergency braking
      } else {
        // Completely unaware, continuing at cruise speed
        follower_accel = 0.3; // Slightly accelerating (normal driving)
      }
    }
    
    // Update velocities
    leader.v = Math.max(5, Math.min(25, leader.v + leader_accel * dt));
    follower.v = Math.max(0, Math.min(30, follower.v + follower_accel * dt));
    
    // Update positions
    leader.x += leader.v * dt;
    follower.x += follower.v * dt;
    follower.y = LANE_RIGHT_Y; // Proactive car stays in its lane
    
    // Calculate distance
    const dx = leader.x - follower.x;
    const dy = leader.y - follower.y;
    const distance = Math.sqrt(dx * dx + dy * dy);
    
    // Calculate TTC
    const closing_speed = follower.v - leader.v;
    const ttc = closing_speed > 0 ? distance / closing_speed : Infinity;
    
    // Check collision
    const collision = distance < collision_threshold;
    
    if (distance < min_distance) min_distance = distance;
    if (ttc < min_ttc && ttc > 0) min_ttc = ttc;
    
    if (collision && !collision_flag) {
      collision_flag = true;
      time_of_collision = t;
    }
    
    trajectory.push({
      t,
      leader: { ...leader },
      follower: { ...follower },
      leader_control: { steer: leader_steer, accel: leader_accel },
      follower_control: { steer: follower_steer, accel: follower_accel },
      distance,
      ttc,
      collision,
    });
    
    // Stop updating if collision occurred
    if (collision_flag) break;
  }
  
  return {
    scenario,
    collision_flag,
    time_of_collision,
    min_distance,
    min_ttc,
    trajectory,
  };
}

// ============== HELPERS ==============
export function computeDistance(s1: VehicleState, s2: VehicleState): number {
  return Math.sqrt((s1.x - s2.x) ** 2 + (s1.y - s2.y) ** 2);
}

export function toCanvasCoords(state: VehicleState, canvasWidth: number, canvasHeight: number): { x: number; y: number; rotation: number } {
  const scale = 10;
  const offsetX = canvasWidth / 4;
  
  // Map simulation Y coordinates to highway lane centers
  // LANE_LEFT_Y (1.75) -> HIGHWAY_Y_TOP (230) - top lane
  // LANE_RIGHT_Y (-1.75) -> HIGHWAY_Y_MID (300) - middle lane (where proactive car is)
  // Using linear mapping: y_canvas = 265 - state.y * 20
  // When state.y = 1.75 -> 265 - 35 = 230 (top lane)
  // When state.y = -1.75 -> 265 + 35 = 300 (middle lane)
  const offsetY = 265;
  const yScale = 20;
  
  return {
    x: offsetX + state.x * scale,
    y: offsetY - state.y * yScale,
    rotation: -state.psi,
  };
}

export function runBothScenarios(): { no_intent: SimulationResult; intent: SimulationResult } {
  return {
    no_intent: simulateMergeScenario('no_intent'),
    intent: simulateMergeScenario('intent'),
  };
}
