# Demo 2: Web Application - Visual AI Collision Avoidance

## Overview
This demo provides a **visual web interface** to see AI collision avoidance in action.
It uses pre-computed JSON scenarios for deterministic, repeatable demonstrations.

### Features:
- 🎮 Interactive simulation controls (Start/Stop/Reset)
- 📊 Real-time vehicle position visualization
- 🚦 Traffic light simulation
- 📝 Event logging with AI reasoning
- 🎯 Collision detection with visual feedback

## Quick Start

### Step 1: Start Frontend
```bash
cd frontend
npm install
npm run dev
```

### Step 2: Open Browser
Navigate to: **http://localhost:5173**

## Available Scenarios

Select from the dropdown in the UI:

| Scenario | Type | Expected Outcome |
|----------|------|------------------|
| WITH_AI_2_CARS | Intersection with AI | ✅ No Collision |
| NO_COMM_2_CARS | Intersection without AI | ❌ Collision |
| MERGE_WITH_INTENT | Highway merge with AI | ✅ No Collision |
| MERGE_NO_INTENT | Highway merge without AI | ❌ Collision |
| AI_VS_JAYWALKER | Pedestrian with AI | ✅ No Collision |
| T_JUNCTION_WITH_AI | T-junction with AI | ✅ No Collision |
| T_JUNCTION_NO_AI | T-junction without AI | ❌ Collision |

## File Structure
```
demo2_web_application/
├── frontend/                 # React TypeScript application
│   ├── App.tsx              # Main app (with AI API)
│   ├── EmergencyApp.tsx     # Emergency mode (scripted JSON)
│   ├── index.tsx            # Entry point
│   ├── components/          # UI components
│   │   ├── SimulationCanvas.tsx
│   │   ├── ControlPanel.tsx
│   │   └── ...
│   ├── hooks/               # React hooks
│   │   ├── useScriptedSimulation.ts
│   │   └── ...
│   ├── services/            # Services
│   │   └── scriptedScenarioService.ts
│   └── public/scenarios/    # Pre-computed JSON scenarios
├── backend/                  # Optional backend (not required for demo)
└── README.md
```

## How It Works

1. **User selects scenario** from dropdown
2. **JSON file is loaded** from `public/scenarios/`
3. **Animation plays** showing vehicle movements
4. **Outcome displayed**: 
   - ✅ SAFE (green) - AI prevented collision
   - 💥 COLLISION (red) - No AI, collision occurred

## Demo Flow

### For WITH AI scenarios:
1. Vehicles approach intersection/merge point
2. AI detects potential collision
3. Lower-priority vehicle yields/brakes
4. Both vehicles pass safely
5. Display: "✅ SAFE - No collision!"

### For WITHOUT AI scenarios:
1. Vehicles approach intersection/merge point
2. No communication or coordination
3. Vehicles collide at conflict point
4. Display: "💥 COLLISION at step X"

## Keyboard Shortcuts
- `Space` - Start/Stop simulation
- `R` - Reset simulation
- `S` - Toggle sensor view
- `V` - Toggle velocity vectors

## Requirements
- Node.js 18+
- npm or yarn
