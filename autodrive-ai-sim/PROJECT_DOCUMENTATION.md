# AutoDrive AI Sim - Complete Project Documentation

> **A comprehensive technical documentation for AI code assistants to understand the project structure, logic, and implementation details.**

---

## 📋 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Technology Stack](#2-technology-stack)
3. [Project Architecture](#3-project-architecture)
4. [File Structure & Descriptions](#4-file-structure--descriptions)
5. [Core Types & Data Models](#5-core-types--data-models)
6. [Simulation Logic](#6-simulation-logic)
7. [Physics Engine](#7-physics-engine)
8. [AI Integration](#8-ai-integration)
9. [Component Details](#9-component-details)
10. [Custom Hooks](#10-custom-hooks)
11. [Services](#11-services)
12. [Utility Functions](#12-utility-functions)
13. [Constants & Configuration](#13-constants--configuration)
14. [Data Flow](#14-data-flow)
15. [Scenarios Explained](#15-scenarios-explained)
16. [Testing](#16-testing)

---

## 1. Project Overview

**AutoDrive AI Sim** is a high-fidelity autonomous driving simulator that demonstrates:

- **Intention Sharing**: Vehicles communicate their intentions to avoid collisions
- **Collision Avoidance**: Multi-agent AI coordination for traffic management
- **Real-world Integration**: Google Maps grounding for location-based scenarios

### Key Features

| Feature | Description |
|---------|-------------|
| Multi-Agent AI | Infrastructure Agent + Vehicle Agents coordinate decisions |
| Real-time Physics | 60 FPS physics loop with AABB collision detection |
| Intention Sharing | Vehicles share intentions for cooperative driving |
| Real World Grounding | Google Maps integration for location-based scenarios |
| Visual Debug Layers | LIDAR sensors, velocity vectors, safety radius |
| AI Chatbot | Context-aware assistant understanding simulation state |
| Safety Reports | AI-generated analysis using Thinking Mode |
| In-Memory Caching | Instant responses for recurring traffic states |

---

## 2. Technology Stack

| Layer | Technology | Version |
|-------|------------|---------|
| **Frontend** | React | 19.2.0 |
| **Language** | TypeScript | 5.8.2 |
| **Build Tool** | Vite | 6.2.0 |
| **Styling** | Tailwind CSS | CDN |
| **Rendering** | HTML5 Canvas API | - |
| **Icons** | Lucide React | 0.555.0 |
| **AI SDK** | @google/genai | 1.30.0 |
| **Testing** | Vitest | 2.1.0 |

### AI Models Used

| Model | Purpose | Use Case |
|-------|---------|----------|
| **Gemini 2.5 Flash-Lite** | High-speed inference | Real-time traffic decisions |
| **Gemini 2.5 Flash** | Tool usage | Google Maps grounding |
| **Gemini 3.0 Pro** | Complex reasoning | Safety reports & chatbot |

---

## 3. Project Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      useSimulation Hook                          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │ React State  │◄──►│ Physics Loop │◄──►│ Gemini Service   │   │
│  │ (cars, logs) │    │ (60 FPS)     │    │ (AI Gateway)     │   │
│  └──────────────┘    └──────────────┘    └──────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
         │                    │                      │
         ▼                    ▼                      ▼
   SimulationCanvas      physics.ts           geminiService.ts
   (Renderer)           vehicleBehavior.ts
```

### Component Hierarchy

```
App.tsx
├── SimulationCanvas.tsx    (Canvas rendering)
├── ControlPanel.tsx        (User controls)
├── ChatWidget.tsx          (AI assistant)
└── LoadingStates.tsx       (Error/Loading UI)
```

### State Management Pattern

The application uses React's `useReducer` for complex state management in `useSimulation.ts`:

```
State → Reducer → Actions → Side Effects (AI, Physics)
```

---

## 4. File Structure & Descriptions

### Root Configuration Files

| File | Purpose |
|------|---------|
| `package.json` | Project dependencies, scripts (`dev`, `build`, `test`) |
| `tsconfig.json` | TypeScript configuration |
| `vite.config.ts` | Vite bundler configuration |
| `vitest.config.ts` | Test runner configuration |
| `index.html` | HTML entry point |
| `metadata.json` | Project metadata |

### Source Files

| File | Purpose |
|------|---------|
| `index.tsx` | React application entry point, mounts `<App />` |
| `App.tsx` | Root component, orchestrates all UI components |
| `types.ts` | TypeScript interfaces and enums |
| `constants.ts` | Global configuration constants |

### `/components/` Directory

| File | Purpose |
|------|---------|
| `SimulationCanvas.tsx` | **947 lines** - Canvas rendering engine, draws roads, cars, traffic lights, sensors |
| `ControlPanel.tsx` | **494 lines** - Scenario selection, view options, speed control, action buttons |
| `ChatWidget.tsx` | **200 lines** - AI chatbot overlay with conversation history |
| `LoadingStates.tsx` | **111 lines** - Error banners, loading overlays, skeleton states |
| `Tooltip.tsx` | **154 lines** - Reusable tooltip with keyboard shortcut display |

### `/hooks/` Directory

| File | Purpose |
|------|---------|
| `useSimulation.ts` | **615 lines** - Main simulation state machine, game loop, AI orchestration |
| `useKeyboardShortcuts.ts` | **108 lines** - Keyboard event handling (Space, R, 1-4, D, V, S) |
| `useResponsiveCanvas.ts` | **65 lines** - Responsive canvas sizing with ResizeObserver |
| `useMergeSimulation.ts` | Merge scenario specific logic |

### `/services/` Directory

| File | Purpose |
|------|---------|
| `geminiService.ts` | **454 lines** - AI integration: traffic decisions, map fetch, safety analysis, chat |
| `aiRequestQueue.ts` | **173 lines** - Request queue with retry logic and deduplication |

### `/utils/` Directory

| File | Purpose |
|------|---------|
| `physics.ts` | **180 lines** - Collision detection (AABB), distance calculations, TTC |
| `vehicleBehavior.ts` | **175 lines** - Vehicle action application, lane changes, emergency braking |
| `scenarioHelper.ts` | **260 lines** - Scenario initialization, traffic light configuration |
| `mergeSimulation.ts` | **200 lines** - Kinematic bicycle model for merge scenarios |

### `/__tests__/` Directory

| File | Purpose |
|------|---------|
| `physics.test.ts` | **241 lines** - Unit tests for collision detection, physics updates |

---

## 5. Core Types & Data Models

### Location: `types.ts`

#### Enums

```typescript
// Vehicle identifiers
enum CarId { A, B, C, D, P1 }  // P1 = Pedestrian

// Vehicle types
enum VehicleType { CAR, PEDESTRIAN }

// Road layouts
enum RoadLayout { CROSSROAD, HIGHWAY, T_JUNCTION }

// Traffic light phases
enum TrafficLightPhase { OFF, FLASHING_RED, ALL_RED, VERTICAL_GREEN, HORIZONTAL_GREEN }

// Available scenarios
enum Scenario {
  // Intersection scenarios
  NO_COMM_2_CARS, WITH_AI_2_CARS, NO_COMM_4_CARS, WITH_AI_4_CARS,
  AI_VS_JAYWALKER, AI_VS_HUMAN_DRIVER,
  
  // Highway scenarios
  HIGHWAY_OVERTAKE, MERGE_NO_INTENT, MERGE_WITH_INTENT,
  
  // T-Junction & Real World
  T_JUNCTION_MERGE, REAL_WORLD
}
```

#### Core Interfaces

```typescript
// 2D Vector
interface Vector2 { x: number; y: number; }

// Vehicle state
interface CarState {
  id: CarId;
  type: VehicleType;
  position: Vector2;
  velocity: Vector2;           // Pixels per frame
  width: number;
  height: number;
  color: string;
  intention: string;           // Current action/status
  crashed: boolean;
  lastAIUpdate?: number;
  targetLaneY?: number;        // For lane change animation
}

// AI decision response
interface AIResponse {
  decisions: CarAction[];
  trafficLightPhase: TrafficLightPhase;
  reasoning: string;
}

// Individual car action
interface CarAction {
  carId: string;
  action: 'accelerate' | 'brake' | 'maintain' | 'lane_left' | 'lane_right';
}

// View options for debug layers
interface ViewOptions {
  showSensors: boolean;
  showVectors: boolean;
  showSafetyRadius: boolean;
}

// Map data from Google Maps
interface MapData {
  locationName: string;
  description: string;
  detectedLayout: RoadLayout;
  recommendedSpeed: number;
  hasPedestrians: boolean;
  googleMapUri?: string;
}
```

---

## 6. Simulation Logic

### Location: `hooks/useSimulation.ts`

### State Structure

```typescript
interface SimulationState {
  cars: CarState[];
  scenario: Scenario;
  mapData: MapData | null;
  trafficLightConfig: TrafficLightConfig | null;
  isRunning: boolean;
  isProcessingAI: boolean;
  trafficLight: TrafficLightPhase;
  speed: number;                    // 1x, 2x, 5x, 10x
  logs: SimulationLog[];
  report: string | null;
  isAnalyzing: boolean;
  viewOptions: ViewOptions;
  selectedCarId: CarId | null;
  error: string | null;
  isLoading: boolean;
  mergeResult: MergeResult | null;  // For merge scenarios
  mergeStep: number;
}
```

### Game Loop Logic

The main game loop (`loop()` function) runs at 60 FPS using `requestAnimationFrame`:

```
1. CHECK IF MERGE SCENARIO
   ├── YES → Run kinematic simulation, animate trajectory
   └── NO → Continue standard loop

2. STANDARD LOOP
   ├── Update car positions (physics)
   ├── Check collisions (AABB)
   │   └── If collision → Stop simulation, mark crashed
   ├── Check out-of-bounds
   │   └── If all cars left → "Scenario Completed"
   ├── Cycle traffic lights (if not AI controlled)
   └── Check AI interval
       └── If time elapsed → Call performAICheck()
```

### AI Check Logic

```
performAICheck()
├── Set isProcessingAI = true
├── Add log "Reading Sensors..."
├── Call getTrafficDecision() with:
│   ├── Current cars state
│   ├── Current traffic light
│   └── Current scenario
├── Receive AIResponse
├── Apply traffic light change
├── Apply vehicle actions via applyAgentBehavior()
├── Set isProcessingAI = false
└── Resume game loop
```

### Reducer Actions

| Action Type | Purpose |
|-------------|---------|
| `SET_CARS` | Update vehicle states |
| `SET_SCENARIO` | Change active scenario |
| `SET_RUNNING` | Start/stop simulation |
| `SET_PROCESSING_AI` | AI processing flag |
| `SET_TRAFFIC_LIGHT` | Update traffic signal |
| `ADD_LOG` | Append to event log |
| `RESET_SCENARIO` | Full scenario reset |
| `MARK_COLLISION` | Mark cars as crashed |
| `SET_MERGE_RESULT` | Store merge simulation result |

---

## 7. Physics Engine

### Location: `utils/physics.ts`

### Collision Detection (AABB Algorithm)

```typescript
// Axis-Aligned Bounding Box collision
function checkCollision(car1: CarState, car2: CarState): boolean {
  const left1 = car1.position.x - car1.width / 2;
  const right1 = car1.position.x + car1.width / 2;
  const top1 = car1.position.y - car1.height / 2;
  const bottom1 = car1.position.y + car1.height / 2;
  
  // Same for car2...
  
  // No overlap = no collision
  return !(left1 > right2 || right1 < left2 || top1 > bottom2 || bottom1 < top2);
}
```

### Physics Update Logic

```typescript
function updateCarPhysics(car: CarState, action: string): CarState {
  // 1. Skip crashed cars
  if (car.crashed) return { ...car, velocity: { x: 0, y: 0 } };
  
  // 2. Calculate current speed magnitude
  const currentSpeed = Math.hypot(car.velocity.x, car.velocity.y);
  
  // 3. Apply action
  switch (action) {
    case 'accelerate':
      newSpeed = Math.min(currentSpeed * ACCELERATE_MULTIPLIER, MAX_SPEED);
      break;
    case 'brake':
      newSpeed = currentSpeed * BRAKE_MULTIPLIER;
      break;
    case 'maintain':
      // Keep current velocity
      break;
  }
  
  // 4. Update position
  position.x += velocity.x;
  position.y += velocity.y;
  
  return updatedCar;
}
```

### Distance Calculations

```typescript
// Euclidean distance
function getDistance(car1, car2): number {
  const dx = car1.position.x - car2.position.x;
  const dy = car1.position.y - car2.position.y;
  return Math.sqrt(dx * dx + dy * dy);
}

// Time to Collision
function calculateTTC(car1, car2): number {
  const relativeSpeed = Math.hypot(
    car1.velocity.x - car2.velocity.x,
    car1.velocity.y - car2.velocity.y
  );
  if (relativeSpeed < VELOCITY_THRESHOLD) return Infinity;
  return getDistance(car1, car2) / relativeSpeed;
}
```

---

## 8. AI Integration

### Location: `services/geminiService.ts`

### Traffic Decision System

#### Input Processing

```typescript
// Telemetry generation for each vehicle
const telemetry: VehicleTelemetry[] = cars.map(c => ({
  id: c.id,
  type: c.type,
  axis: 'Horizontal' | 'Vertical',    // Direction of travel
  laneId: 0-3,                         // Highway lane (if applicable)
  distance: Math.round(dist),          // Distance to conflict point
  speed: Math.hypot(c.velocity.x, c.velocity.y),
  tti: distance / speed,               // Time to intersection
  intention: c.intention,
  x: c.position.x,
  y: c.position.y
}));
```

#### Risk Assessment Algorithm

```typescript
function calculateCollisionRisk(telemetry, scenario): string {
  // 1. VRU (Pedestrian) Check → CRITICAL_VRU_PRESENCE
  // 2. Highway Rear-End Check → CRITICAL_REAR_END
  // 3. Intersection Time Gap Analysis → CRITICAL_COLLISION_COURSE
  // 4. Default → LOW/MEDIUM
}
```

#### AI Prompt Structure

```
SYSTEM INSTRUCTION:
├── EMERGENCY YIELD protocol
├── VRU PROTECTION protocol
├── HIGHWAY OVERTAKE protocol
├── T-JUNCTION MERGE protocol
├── PROACTIVE MERGE AVOIDANCE protocol
└── INTERSECTION COLLISION AVOIDANCE protocol

USER PROMPT:
├── SCENARIO: {scenario}
├── TRAFFIC LIGHT: {currentLightPhase}
├── RISK: {globalRisk}
└── TELEMETRY: {JSON telemetry data}
```

#### Response Schema

```typescript
interface AIResponse {
  decisions: Array<{
    carId: string;
    action: 'accelerate' | 'brake' | 'maintain' | 'lane_left' | 'lane_right';
  }>;
  trafficLightPhase: TrafficLightPhase;
  reasoning: string;
}
```

### Caching System

```typescript
// Cache key generation
const cacheKey = `${scenario}|${currentLightPhase}|${globalRisk}|${telemetryHash}`;

// telemetryHash = vehicles sorted by id:intention:tti_bucket
// Example: "A:Cruising:50|B:Merging:30"
```

### Fallback Heuristic

When AI is unavailable (quota exceeded), the system uses rule-based decisions:

```typescript
function getHeuristicDecision(cars, lightPhase, risk, scenario): AIResponse {
  // 1. If CRITICAL risk → ALL_RED + BRAKE all
  // 2. Prioritize direction with closest vehicles
  // 3. Signal compliance logic
}
```

### Map Integration

```typescript
async function fetchRealWorldContext(location: string): Promise<MapData> {
  // Uses Gemini with googleMaps tool
  // Returns: layoutType, speed, pedestrians, description
}
```

### Safety Analysis

```typescript
async function analyzeSimulationLogs(logs, scenario): Promise<string> {
  // Uses Gemini 3.0 Pro with Thinking Mode
  // Analyzes: Protocol adherence, Critical incidents, Efficiency
  // Returns: Markdown safety report
}
```

### Chat Integration

```typescript
async function getChatResponse(message, history, context): Promise<string> {
  // Context includes: scenario, cars, trafficLight, logs
  // Uses Gemini 3.0 Pro with Thinking Mode
}
```

---

## 9. Component Details

### SimulationCanvas.tsx (947 lines)

**Purpose**: Renders the entire simulation visually on HTML5 Canvas.

#### Rendering Layers (in order)

1. **Background**: Dark grid pattern (`#0f172a`)
2. **Road Layout**: Based on `RoadLayout` enum
   - CROSSROAD: Perpendicular roads with stop lines
   - HIGHWAY: 3 lanes with dashed dividers
   - T_JUNCTION: Horizontal main + vertical stem
3. **Obstacles**: Red barriers for merge scenarios
4. **Sensors**: LIDAR detection lines between vehicles
5. **Vehicles**: Car bodies with:
   - Wheels
   - Body with gradient
   - Windows
   - Turn signals (blinking)
   - Siren lights (emergency vehicles)
   - Headlights
   - Brake lights
6. **Labels**: Intention bubbles above cars
7. **Traffic Lights**: Positioned at intersections
8. **Explosions**: Particle effects on collision

#### Visual Effects

```typescript
// Screen shake on collision
if (activeExplosions.length > 0) {
  ctx.translate(
    (Math.random() - 0.5) * 8,  // Shake intensity
    (Math.random() - 0.5) * 8
  );
}

// Turn signal blink (300ms interval)
const turnSignalBlink = Math.floor(now / 300) % 2 === 0;

// Siren phase toggle (100ms)
const sirenPhase = Math.floor(now / 100) % 2;
```

### ControlPanel.tsx (494 lines)

**Purpose**: User interface for controlling the simulation.

#### Sections

1. **Mode Tabs**: Standard / Real World toggle
2. **Scenario Selector**: Dropdown with optgroups
3. **Location Input**: For Real World mode
4. **Debug Layers**: LIDAR, Vectors, Safety toggles
5. **Speed Control**: 1x, 2x, 5x, 10x buttons
6. **Action Buttons**: Start, Reset, Analyze
7. **Event Log**: Scrollable log area
8. **Safety Report Modal**: Overlay when report available

### ChatWidget.tsx (200 lines)

**Purpose**: Floating AI assistant chatbot.

#### States

- Closed: Floating button (bottom-right)
- Minimized: Header bar only
- Open: Full chat interface

#### Features

- Message history with roles (user/model)
- Loading indicator (bouncing dots)
- Context-aware responses using simulation state

---

## 10. Custom Hooks

### useSimulation.ts

**Returns**:

```typescript
{
  // State
  cars, scenario, mapData, isRunning, isProcessingAI,
  trafficLight, logs, speed, viewOptions, selectedCarId,
  report, isAnalyzing, error, isLoading, hasApiKey,
  
  // Actions
  setScenario, setSpeed, setViewOptions, setSelectedCarId,
  handleLocationSearch, handleStart, handleReset, handleAnalyze, clearReport
}
```

### useKeyboardShortcuts.ts

**Shortcuts**:

| Key | Action |
|-----|--------|
| Space | Start/Stop simulation |
| R | Reset simulation |
| 1 | Speed 1x |
| 2 | Speed 2x |
| 3 | Speed 5x |
| 4 | Speed 10x |
| D | Toggle LIDAR sensors |
| V | Toggle velocity vectors |
| S | Toggle safety radius |

### useResponsiveCanvas.ts

**Returns**: `{ width, height, scale }` based on container size.

**Logic**:
1. Observe container resize with `ResizeObserver`
2. Maintain aspect ratio (800:600)
3. Apply minimum constraints (400x300)
4. Calculate scale factor for coordinate mapping

---

## 11. Services

### geminiService.ts

**Exported Functions**:

| Function | AI Model | Purpose |
|----------|----------|---------|
| `getTrafficDecision()` | Flash-Lite | Real-time traffic decisions |
| `fetchRealWorldContext()` | Flash | Google Maps integration |
| `analyzeSimulationLogs()` | Pro | Safety report generation |
| `getChatResponse()` | Pro | Chat assistant |

### aiRequestQueue.ts

**Purpose**: Queue management with retry logic.

**Features**:
- Request deduplication by key
- Exponential backoff (1s → 2s → 4s → max 10s)
- Jitter to prevent thundering herd
- Max 3 retries per request

---

## 12. Utility Functions

### scenarioHelper.ts

#### `getTrafficLightConfig(scenario)`

Returns configuration object:

```typescript
{
  hasTrafficLight: boolean,
  initialPhase: TrafficLightPhase,
  cyclePhases: TrafficLightPhase[],
  cycleDuration: number,      // ms
  aiControlled: boolean
}
```

#### `getInitialScenarioState(scenario, mapData)`

Returns initial state for scenario:

```typescript
{
  cars: CarState[],
  trafficLight: TrafficLightPhase,
  trafficLightConfig: TrafficLightConfig
}
```

### vehicleBehavior.ts

#### `applyAgentBehavior(car, action)`

Applies AI decision to vehicle:
- Accelerate: Increase speed (capped at MAX_SPEED)
- Brake: Reduce speed by BRAKE_MULTIPLIER
- Lane changes: Set `targetLaneY` and animate

#### `getCurrentLane(y)` / `getLaneY(index)`

Highway lane utilities (0=top, 1=mid, 2=bottom)

### mergeSimulation.ts

#### Kinematic Vehicle Model

```typescript
interface VehicleState {
  x: number;      // Position (meters)
  y: number;      // Lane position (meters)
  psi: number;    // Heading angle (radians)
  v: number;      // Speed (m/s)
}
```

#### `simulateMergeScenario(type: 'no_intent' | 'intent')`

Pre-computes entire merge trajectory:
- **No Intent**: Collision occurs (follower brakes too late)
- **With Intent**: Safe passage (follower accelerates early)

Returns trajectory steps with collision detection.

---

## 13. Constants & Configuration

### Location: `constants.ts`

#### Canvas Dimensions

```typescript
CANVAS_WIDTH = 800
CANVAS_HEIGHT = 600
CAR_WIDTH = 40
CAR_HEIGHT = 60
PEDESTRIAN_SIZE = 15
```

#### Road Positions

```typescript
// Intersection
INTERSECTION_CENTER = { x: 400, y: 300 }
INTERSECTION_RADIUS = 180

// Highway Lanes (Y positions)
HIGHWAY_Y_TOP = 230
HIGHWAY_Y_MID = 300
HIGHWAY_Y_BOT = 370
HIGHWAY_LANE_HEIGHT = 70

// T-Junction
T_MAIN_Y = 450
T_STEM_X = 400
```

#### Speed Constants

```typescript
BASE_SPEED = 3          // Default velocity
MAX_SPEED = 6           // Maximum velocity
PEDESTRIAN_SPEED = 0.5  // Slow pedestrian movement
FPS = 60                // Frames per second
```

#### AI Timing

```typescript
AI_INTERVAL_HIGHWAY = 800      // ms between AI calls (highway)
AI_INTERVAL_INTERSECTION = 2000 // ms between AI calls (intersection)
AI_CACHE_TTL = 5000            // Cache time-to-live
```

#### Physics Parameters

```typescript
VELOCITY_THRESHOLD = 0.1       // Minimum velocity to consider moving
BRAKE_MULTIPLIER = 0.1         // Speed reduction on brake
ACCELERATE_MULTIPLIER = 1.5    // Speed increase on accelerate
LANE_CHANGE_SPEED = 2          // Pixels per frame for lane changes
```

#### Risk Thresholds

```typescript
RISK_PROXIMITY_THRESHOLD = 400 // Distance for proximity risk
RISK_TTI_THRESHOLD = 200       // Time-to-intersection threshold
RISK_TIME_GAP_CRITICAL = 30    // Critical time gap in frames
HIGHWAY_REAR_END_THRESHOLD = 200
```

---

## 14. Data Flow

### Complete Request Flow

```
User Action (e.g., Start Button)
    │
    ▼
App.tsx (calls handleStart from useSimulation)
    │
    ▼
useSimulation.ts
├── dispatch({ type: 'SET_RUNNING', payload: true })
├── Initialize refs
└── Start loop()
    │
    ▼
loop() [requestAnimationFrame]
├── Update physics (physics.ts)
├── Check collisions
├── Check bounds
│
├── [If AI interval elapsed]
│   └── performAICheck()
│       ├── Generate telemetry
│       ├── Call geminiService.getTrafficDecision()
│       │   ├── Check cache
│       │   ├── Calculate risk
│       │   ├── Send to Gemini AI
│       │   └── Return AIResponse
│       ├── Apply traffic light
│       ├── Apply vehicle actions (vehicleBehavior.ts)
│       └── Resume loop
│
└── dispatch({ type: 'SET_CARS', payload: updatedCars })
    │
    ▼
React Re-render
    │
    ▼
SimulationCanvas receives new cars prop
    │
    ▼
Canvas draws new frame
```

### AI Decision Flow

```
Current State
    │
    ├── Cars positions/velocities
    ├── Traffic light phase
    └── Scenario type
    │
    ▼
Telemetry Generation
    │
    ├── Calculate distances to conflict point
    ├── Calculate Time-To-Intersection (TTI)
    └── Determine axis (horizontal/vertical)
    │
    ▼
Risk Assessment
    │
    ├── VRU presence check
    ├── Rear-end collision check
    └── Intersection conflict analysis
    │
    ▼
Cache Check (telemetryHash)
    │
    ├── [Cache Hit] → Return cached response
    └── [Cache Miss] → Continue
    │
    ▼
Gemini API Call
    │
    ├── System instruction (protocols)
    └── User prompt (state + telemetry)
    │
    ▼
Parse Response
    │
    ├── decisions[]
    ├── trafficLightPhase
    └── reasoning
    │
    ▼
Cache Storage
    │
    ▼
Apply to Simulation
```

---

## 15. Scenarios Explained

### Intersection Scenarios

| Scenario | Cars | AI | Description |
|----------|------|-----|-------------|
| `NO_COMM_2_CARS` | A (East), B (South) | ❌ | No AI, cars collide |
| `WITH_AI_2_CARS` | A (East), B (South) | ✅ | AI coordinates passage |
| `NO_COMM_4_CARS` | A, B, C, D (4-way) | ❌ | 4-car collision risk |
| `WITH_AI_4_CARS` | A, B, C, D (4-way) | ✅ | AI manages 4-way traffic |

### Edge Case Scenarios

| Scenario | Description |
|----------|-------------|
| `AI_VS_JAYWALKER` | Car A + Pedestrian P1 crossing unexpectedly |
| `AI_VS_HUMAN_DRIVER` | AI Car B vs aggressive human Car A running red light |

### Highway Scenarios

| Scenario | Description |
|----------|-------------|
| `HIGHWAY_OVERTAKE` | Emergency vehicle A overtakes slow car B |
| `MERGE_NO_INTENT` | Merging car doesn't broadcast → Collision |
| `MERGE_WITH_INTENT` | Merging car broadcasts intent → Safe passage |

### Other Scenarios

| Scenario | Description |
|----------|-------------|
| `T_JUNCTION_MERGE` | Car merging from stem onto main road |
| `REAL_WORLD` | Dynamic setup based on Google Maps location |

### Merge Scenario Details

**Initial Setup**:
- Merging car (top lane): sees obstacle ahead, must merge down
- Proactive car (bottom lane): alongside merging car

**No Intent Behavior**:
```
t=0.0-0.8:  Merging car cruises, proactive unaware
t=0.8:      Merging car starts lane change
t=1.3:      Proactive car finally sees danger, brakes
t=1.5-2.0:  COLLISION (too late to avoid)
```

**With Intent Behavior**:
```
t=0.0-0.3:  Merging car detects obstacle, prepares
t=0.3:      Intent broadcast: "Need to Merge"
t=0.3+:     Proactive car receives, accelerates to pass
t=0.8-2.0:  Merging car changes lane
t=2.0+:     Both cars safe in separate positions
```

---

## 16. Testing

### Location: `__tests__/physics.test.ts`

### Test Coverage

#### Collision Detection Tests

```typescript
describe('checkCollision', () => {
  it('detects collision between overlapping cars')
  it('no collision between non-overlapping cars')
  it('detects collision when cars touch edges')
  it('no collision when adjacent but not touching')
  it('handles vertical adjacency')
})

describe('checkAllCollisions', () => {
  it('returns empty array when no collisions')
  it('returns IDs of colliding cars')
  it('handles multiple collisions')
})
```

#### Physics Update Tests

```typescript
describe('updateCarPhysics', () => {
  it('updates position based on velocity')
  it('applies acceleration')
  it('applies braking')
  it('stops crashed cars')
})
```

### Running Tests

```bash
# Run all tests
npm test

# Run with coverage
npm run test:coverage

# Run once (CI mode)
npm run test:run
```

---

## Appendix: Quick Reference

### Key File Locations

| Need | File |
|------|------|
| Change canvas rendering | `components/SimulationCanvas.tsx` |
| Modify AI behavior | `services/geminiService.ts` |
| Add new scenario | `utils/scenarioHelper.ts` + `types.ts` |
| Change physics | `utils/physics.ts` |
| Adjust constants | `constants.ts` |
| Add keyboard shortcut | `hooks/useKeyboardShortcuts.ts` |

### Common Modifications

**Add a new scenario**:
1. Add enum value in `types.ts` → `Scenario`
2. Add case in `scenarioHelper.ts` → `getTrafficLightConfig()` and `getInitialScenarioState()`
3. Add option in `ControlPanel.tsx` dropdown

**Change AI behavior**:
1. Modify system instruction in `geminiService.ts` → `getTrafficDecision()`
2. Add new protocol in the prompt

**Add debug visualization**:
1. Add option to `ViewOptions` in `types.ts`
2. Add toggle button in `ControlPanel.tsx`
3. Add rendering logic in `SimulationCanvas.tsx`

---

*This documentation was generated to help AI assistants understand the AutoDrive AI Sim codebase. For questions or clarifications, refer to the source files directly.*
