# AutoDrive AI Sim

> A high-fidelity autonomous driving simulator demonstrating **Intention Sharing** and **Collision Avoidance** using Google's Gemini AI models.

[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-6-646CFF?logo=vite)](https://vitejs.dev/)
[![Gemini](https://img.shields.io/badge/Gemini-AI-4285F4?logo=google)](https://ai.google.dev/)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Technology Stack](#-technology-stack)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Scenarios](#-scenarios)
- [AI Integration](#-ai-integration)
- [Key Workflows](#-key-workflows)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [How to Extend](#-how-to-extend)
- [API Reference](#-api-reference)

---

## 🎯 Overview

**AutoDrive AI Sim** is an interactive web application that acts as a "Digital Twin" playground where users can test how AI agents handle:

- 🚗 Intersection management
- 🛣️ Highway overtaking
- 🚶 Jaywalker avoidance (VRU Protection)
- 😤 Aggressive human drivers

The application features a custom 2D physics engine, a multi-agent AI decision system, and real-world map integration via Google Maps.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Multi-Agent AI** | Infrastructure Agent + Vehicle Agents coordinate decisions |
| **Real-time Physics** | 60 FPS physics loop with AABB collision detection |
| **Intention Sharing** | Vehicles share intentions for cooperative driving |
| **Real World Grounding** | Google Maps integration for location-based scenarios |
| **Visual Debug Layers** | LIDAR sensors, velocity vectors, safety radius |
| **AI Chatbot** | Context-aware assistant that understands simulation state |
| **Safety Reports** | AI-generated analysis using Thinking Mode |
| **In-Memory Caching** | Instant responses for recurring traffic states |

---

## 🛠 Technology Stack

| Layer | Technology |
|-------|------------|
| **Frontend** | React 19, TypeScript |
| **Build Tool** | Vite 6 |
| **Styling** | Tailwind CSS (CDN) |
| **Rendering** | HTML5 Canvas API |
| **Icons** | Lucide React |
| **AI Models** | Google Gemini (see below) |

### AI Models Used

| Model | Purpose | Use Case |
|-------|---------|----------|
| **Gemini 2.5 Flash-Lite** | High-speed inference | Real-time traffic decisions |
| **Gemini 2.5 Flash** | Tool usage | Google Maps grounding |
| **Gemini 3.0 Pro** | Complex reasoning | Safety reports & chatbot |

---

## 🏗 Architecture

The application follows a **Loop-Based Game Architecture** integrated with React state management.

### High-Level Data Flow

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

### Loop Execution Flow

1. **Initialization**: `useSimulation` hook sets up scenario (Cars, Roads, Traffic Lights)
2. **Physics Loop (60 FPS)**: `requestAnimationFrame` triggers `updateCarPhysics`
3. **AI Perception Cycle (0.5Hz - 2Hz)**:
   - Takes simulation snapshot (Telemetry)
   - Calculates local Risk Assessment (Time-To-Intersection, collision probability)
   - Sends data to Gemini 2.5 Flash-Lite
4. **Decision Making**: Gemini returns JSON commands (`Car A: brake`, `Light: VERTICAL_GREEN`)
5. **Action Application**: `vehicleBehavior` smooths commands into physics forces
6. **Rendering**: `SimulationCanvas` draws state to HTML5 Canvas

---

## 📁 Project Structure

```
autodrive-ai-sim/
├── index.html              # Entry point with Tailwind CDN
├── index.tsx               # React DOM mount
├── App.tsx                 # Layout shell
├── types.ts                # TypeScript interfaces
├── constants.ts            # Configuration & coordinates
├── vite.config.ts          # Vite bundler config
├── metadata.json           # App metadata
├── .env.local              # API keys (gitignored)
│
├── components/
│   ├── SimulationCanvas.tsx   # Canvas renderer (roads, cars, effects)
│   ├── ControlPanel.tsx       # Dashboard & controls
│   └── ChatWidget.tsx         # AI assistant chat
│
├── hooks/
│   └── useSimulation.ts       # Central state management & game loop
│
├── services/
│   └── geminiService.ts       # AI Gateway (all Gemini API calls)
│
└── utils/
    ├── physics.ts             # Physics engine & collision detection
    ├── scenarioHelper.ts      # Scenario initialization factory
    └── vehicleBehavior.ts     # AI command to physics translator
```

### File Responsibilities

#### Core Files

| File | Role |
|------|------|
| `types.ts` | TypeScript contracts: `CarState`, `Scenario`, `AIResponse`, `TrafficLightPhase`, `ViewOptions` |
| `constants.ts` | Canvas dimensions (800x600), spawn positions, lane coordinates, physics constants |

#### State Management

| File | Role |
|------|------|
| `hooks/useSimulation.ts` | **Central Brain** - React state, game loop, AI timing, collision integration |

**Key States Managed:**
- `cars` - Array of all vehicle states
- `scenario` - Current scenario enum
- `isRunning` / `isProcessingAI` - Status flags
- `trafficLight` - Current traffic light phase
- `logs` - System event logs
- `report` - Safety analysis report

#### Logic & Utilities

| File | Role |
|------|------|
| `utils/physics.ts` | `updateCarPhysics()`, `checkAllCollisions()` (AABB), `getDistance()` |
| `utils/scenarioHelper.ts` | `getInitialScenarioState()` - Creates initial positions per scenario |
| `utils/vehicleBehavior.ts` | `applyAgentBehavior()` - Translates AI commands to physics changes |

#### AI Integration

| File | Role |
|------|------|
| `services/geminiService.ts` | AI Gateway with 4 core functions (see AI Integration section) |

#### UI Components

| File | Role |
|------|------|
| `SimulationCanvas.tsx` | Canvas rendering: roads, cars, lights, explosions, HUD |
| `ControlPanel.tsx` | Scenario selector, speed control, debug toggles, logs terminal |
| `ChatWidget.tsx` | Floating chat with simulation context injection |

---

## 🎮 Scenarios

| Scenario | Layout | Description |
|----------|--------|-------------|
| `NO_COMM_2_CARS` | Crossroad | 2 cars, no AI, flashing red light |
| `WITH_AI_2_CARS` | Crossroad | 2 cars with AI coordination |
| `NO_COMM_4_CARS` | Crossroad | 4-way blind intersection |
| `WITH_AI_4_CARS` | Crossroad | 4-way AI managed intersection |
| `AI_VS_JAYWALKER` | Crossroad | VRU (Vulnerable Road User) protection |
| `AI_VS_HUMAN_DRIVER` | Crossroad | AI vs reckless human driver |
| `HIGHWAY_OVERTAKE` | Highway | Emergency vehicle overtake (3 lanes) |
| `T_JUNCTION_MERGE` | T-Junction | Merge from stem road |
| `REAL_WORLD` | Dynamic | Google Maps grounded scenario |

### Road Layouts

- **CROSSROAD**: 4-way intersection with traffic lights
- **HIGHWAY**: 3-lane horizontal road
- **T_JUNCTION**: Main road with perpendicular stem

---

## 🤖 AI Integration

### Gemini Service Functions

```typescript
// 1. Real-time Traffic Decisions (Gemini 2.5 Flash-Lite)
getTrafficDecision(cars, currentLightPhase, scenario): Promise<AIResponse>

// 2. Real World Map Grounding (Gemini 2.5 Flash + Google Maps)
fetchRealWorldContext(locationQuery): Promise<MapData>

// 3. Safety Report Generation (Gemini 3.0 Pro + Thinking Mode)
analyzeSimulationLogs(logs, scenario): Promise<string>

// 4. Context-Aware Chatbot (Gemini 3.0 Pro + Thinking Mode)
getChatResponse(userMessage, history, context): Promise<string>
```

### AI Protocols (System Instructions)

| Priority | Protocol | Description |
|----------|----------|-------------|
| 0 | **VRU Protection** | Immediate brake for pedestrians |
| 1 | **Emergency Yield** | Front cars must yield for emergency vehicles |
| 2 | **Highway Overtake** | Lane change for rear-end risk |
| 3 | **T-Junction Merge** | Yield to main road traffic |
| 4 | **Intersection Avoidance** | Force signal changes when risk is critical |

### Caching System

- **In-memory `Map`** for AI decisions
- **Cache Key**: `scenario|lightPhase|risk|telemetryHash`
- **Result**: Instant 0ms response for recurring states

---

## 🔄 Key Workflows

### I. AI Decision Loop (Intention Sharing)

```
1. Telemetry Collection
   └─► Map CarState (x, y, velocity) → VehicleTelemetry (TTI, Lane, Axis)

2. Risk Calculation
   └─► Heuristic: LOW | MEDIUM | CRITICAL_COLLISION_COURSE | CRITICAL_VRU_PRESENCE

3. Prompt Construction
   └─► Traffic Light + Risk + Telemetry + System Instructions

4. Inference
   ├─► Cache Hit? → Return cached decision (0ms)
   └─► Cache Miss? → Call Gemini 2.5 Flash-Lite

5. Execution
   └─► Apply decisions[] and trafficLightPhase
```

### II. Real World Map Grounding

```
1. User Input: "Paris Arc de Triomphe"
2. Gemini + googleMaps tool → Query Google Maps
3. Analyze road type/density
4. Return JSON: { layout: "CROSSROAD", speed: 4, hasPedestrians: true }
5. scenarioHelper dynamically spawns matching scenario
```

### III. Highway Overtake Logic

```
1. Detection: AI detects CRITICAL_REAR_END risk
2. Protocol: Highway Overtake System Instruction activates
3. Command: AI issues `lane_left` to rear car
4. Physics: Linear interpolation of Y position over frames
5. Visual: Car sprite rotates slightly to simulate steering
```

---

## 🚀 Getting Started

### Prerequisites

- Node.js 18+
- npm or yarn
- Google Gemini API Key

### Installation

```bash
# Clone the repository
git clone https://github.com/Sudeeparyan/ICARE.git

# Navigate to project
cd Implementation/autodrive-ai-sim

# Install dependencies
npm install

# Create environment file
echo "GEMINI_API_KEY=your_api_key_here" > .env.local

# Start development server
npm run dev
```

### Available Scripts

```bash
npm run dev      # Start dev server on port 3000
npm run build    # Build for production
npm run preview  # Preview production build
```

---

## ⚙️ Configuration

### Environment Variables

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Google Gemini API key |

### Canvas Constants (`constants.ts`)

```typescript
CANVAS_WIDTH = 800
CANVAS_HEIGHT = 600
CAR_WIDTH = 40
CAR_HEIGHT = 60
BASE_SPEED = 3
MAX_SPEED = 6
FPS = 60
```

### AI Timing (`useSimulation.ts`)

```typescript
// Highway/T-Junction: 800ms interval
// Intersection: 2000ms interval
const interval = scenario.includes('HIGHWAY') ? 800 : 2000;
```

---

## 🔧 How to Extend

### Add a New Scenario

1. **Add enum** to `types.ts`:
   ```typescript
   export enum Scenario {
     // ... existing
     MY_NEW_SCENARIO = 'MY_NEW_SCENARIO',
   }
   ```

2. **Define positions** in `constants.ts`:
   ```typescript
   export const MY_SCENARIO_START_A = { x: 100, y: 300 };
   ```

3. **Add initialization** in `utils/scenarioHelper.ts`:
   ```typescript
   case Scenario.MY_NEW_SCENARIO:
     initialCars = [createCar(CarId.A, MY_SCENARIO_START_A, ...)];
     break;
   ```

4. **Add AI protocol** in `services/geminiService.ts` system instructions.

### Add a New Vehicle Type

1. **Add enum** to `types.ts`:
   ```typescript
   export enum VehicleType {
     CAR = 'CAR',
     PEDESTRIAN = 'PEDESTRIAN',
     MOTORCYCLE = 'MOTORCYCLE', // New
   }
   ```

2. **Update rendering** in `SimulationCanvas.tsx`

3. **Update physics** in `utils/scenarioHelper.ts`

---

## 📚 API Reference

### CarState Interface

```typescript
interface CarState {
  id: CarId;
  type: VehicleType;
  position: Vector2;
  velocity: Vector2;
  width: number;
  height: number;
  color: string;
  intention: string;
  crashed: boolean;
  lastAIUpdate?: number;
  targetLaneY?: number;
}
```

### AIResponse Interface

```typescript
interface AIResponse {
  decisions: CarAction[];
  trafficLightPhase: TrafficLightPhase;
  reasoning: string;
}

interface CarAction {
  carId: string;
  action: 'accelerate' | 'brake' | 'maintain' | 'lane_left' | 'lane_right';
}
```

### TrafficLightPhase Enum

```typescript
enum TrafficLightPhase {
  OFF = 'OFF',
  FLASHING_RED = 'FLASHING_RED',
  ALL_RED = 'ALL_RED',
  VERTICAL_GREEN = 'VERTICAL_GREEN',
  HORIZONTAL_GREEN = 'HORIZONTAL_GREEN',
}
```

---

## 🎨 Visual Features

- **Car Rendering**: Wheels, windows, headlight beams, brake lights, turn signals, emergency sirens
- **Explosion Animation**: Particle fire + smoke with screen shake
- **Debug Layers**: LIDAR sensors, velocity vectors, safety radius
- **Traffic Light**: 4-directional with volumetric light cones
- **HUD**: Click-to-inspect vehicle details

---

## 📄 License

This project is part of the ICARE research initiative.

---

**Author**: AutoDrive AI Team  
**Powered by**: Google Gemini API
