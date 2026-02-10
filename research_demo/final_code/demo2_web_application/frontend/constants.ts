
export const CANVAS_WIDTH = 800;
export const CANVAS_HEIGHT = 600;

export const CAR_WIDTH = 40;
export const CAR_HEIGHT = 60;

export const PEDESTRIAN_SIZE = 15;

// --- INTERSECTION LAYOUT ---
export const INTERSECTION_CENTER = { x: 400, y: 300 };
export const INTERSECTION_RADIUS = 180; 

// Start positions (Crossroad)
export const START_A = { x: 90, y: 305 }; // Eastbound (Right Lane)
export const START_B = { x: 355, y: -10 }; // Southbound (Right Lane)
export const START_C = { x: 710, y: 255 }; // Westbound (Right Lane)
export const START_D = { x: 405, y: 610 }; // Northbound (Right Lane)
export const START_P1 = { x: 300, y: 360 }; // Jaywalker

// --- HIGHWAY LAYOUT ---
// 3 Lanes Horizontal. Road spans Y = 195 to 405 (210px total)
export const HIGHWAY_LANE_HEIGHT = 70;
export const HIGHWAY_LANE_COUNT = 3;

// Lane Centers (cars should be centered in these Y positions)
export const HIGHWAY_Y_TOP = 230; // Lane 1 (top lane)
export const HIGHWAY_Y_MID = 300; // Lane 2 (middle lane)
export const HIGHWAY_Y_BOT = 370; // Lane 3 (bottom lane)

// Start Positions (Highway) - cars centered in lane
// Car A (Fast) starts behind in Mid Lane
export const HIGHWAY_START_FAST = { x: 50, y: HIGHWAY_Y_MID }; 
// Car B (Slow) starts ahead in Mid Lane
export const HIGHWAY_START_SLOW = { x: 400, y: HIGHWAY_Y_MID };

// --- T-JUNCTION LAYOUT ---
// Main Road (Horizontal) at Bottom (Y=450). Stem (Vertical) at X=400.
export const T_MAIN_Y = 450;
export const T_STEM_X = 400;

export const T_MAIN_START = { x: 50, y: T_MAIN_Y - (CAR_WIDTH/2) + 20 }; // Eastbound on Main
export const T_MERGE_START = { x: T_STEM_X - (CAR_WIDTH/2) - 20, y: 50 }; // Southbound on Stem

export const BASE_SPEED = 4; 
export const MAX_SPEED = 8;
export const PEDESTRIAN_SPEED = 0.8;
export const FPS = 60;

// --- AI TIMING ---
export const AI_INTERVAL_HIGHWAY = 500; // ms - faster for highway scenarios
export const AI_INTERVAL_INTERSECTION = 1000; // ms - faster for intersections
export const AI_CACHE_TTL = 3000; // ms - cache time-to-live

// --- COLLISION & PHYSICS ---
export const VELOCITY_THRESHOLD = 0.1; // Minimum velocity to consider moving
export const BRAKE_MULTIPLIER = 0.1; // Velocity multiplier when braking
export const ACCELERATE_MULTIPLIER = 1.5; // Velocity multiplier when accelerating
export const LANE_CHANGE_SPEED = 2; // Pixels per frame for lane changes
export const LANE_CHANGE_SNAP_THRESHOLD = 2; // Distance to snap to target lane

// --- SENSOR & DETECTION ---
export const SENSOR_MAX_RANGE = 300; // Maximum sensor detection range
export const SENSOR_DANGER_RANGE = 100; // Range considered dangerous
export const SAFETY_RADIUS = 60; // Safety radius around vehicles
export const BOUNDS_BUFFER = 200; // Buffer for out-of-bounds detection

// --- RISK CALCULATION ---
export const RISK_PROXIMITY_THRESHOLD = 400; // Distance for proximity risk
export const RISK_TTI_THRESHOLD = 200; // Time-to-intersection threshold
export const RISK_TIME_GAP_CRITICAL = 30; // Critical time gap in frames
export const HIGHWAY_REAR_END_THRESHOLD = 200; // Distance for rear-end risk

// --- VISUAL EFFECTS ---
export const EXPLOSION_DURATION = 2000; // ms
export const AI_PULSE_DURATION = 1000; // ms
export const SCREEN_SHAKE_INTENSITY = 8; // pixels
export const TURN_SIGNAL_INTERVAL = 300; // ms
export const SIREN_INTERVAL = 100; // ms

// --- CANVAS RESPONSIVE ---
export const MIN_CANVAS_WIDTH = 400;
export const MIN_CANVAS_HEIGHT = 300;
export const CANVAS_ASPECT_RATIO = CANVAS_WIDTH / CANVAS_HEIGHT;
