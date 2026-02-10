# AI Collision Avoidance - Research Demo

## Research Paper
**"Leveraging Large Language Models for Intention-Aware Collision Avoidance in Autonomous Vehicles: A Comparative Framework"**

## Overview
This repository contains two demonstration implementations showing how **AI-powered intention sharing** can prevent vehicle collisions.

---

## 📁 Folder Structure

```
final_code/
├── demo1_highway_simulation/     # Python simulation demo
│   ├── main.py                   # Core simulation engine
│   ├── run_demo.py              # Interactive demo menu
│   ├── replay_scenario.py       # Scenario replay utility
│   ├── start_demo.bat           # Windows launcher
│   ├── scenarios/               # Pre-computed JSON results
│   └── README.md
│
├── demo2_web_application/        # Web visualization demo
│   ├── frontend/                # React TypeScript app
│   ├── backend/                 # Optional backend
│   ├── start_demo.bat           # Windows launcher
│   └── README.md
│
└── README.md                     # This file
```

---

## 🚗 Demo 1: Highway Simulation (Python)

**Purpose:** Demonstrates the core AI collision avoidance algorithm with detailed metrics.

### Quick Start
```bash
cd demo1_highway_simulation
python run_demo.py
```

Or double-click: `demo1_highway_simulation/start_demo.bat`

### What It Shows
- **WITH AI**: Vehicles share intentions via V2V → No collision
- **WITHOUT AI**: Distracted driver simulation → Collision occurs

### Output
- Console comparison of AI vs No-AI results
- JSON files with complete trajectory data
- Safety scores and collision detection

---

## 🌐 Demo 2: Web Application (React)

**Purpose:** Visual, interactive demonstration of collision avoidance scenarios.

### Quick Start
```bash
cd demo2_web_application/frontend
npm install
npm run dev
```
Open: **http://localhost:5173**

Or double-click: `demo2_web_application/start_demo.bat`

### What It Shows
- Visual animation of vehicles
- Real-time position updates
- Clear collision vs safe outcome display
- Multiple scenario selection

---

## 🔬 Key Research Findings

| Metric | With AI | Without AI |
|--------|---------|------------|
| Collision Rate | 0% | 100% |
| Safety Score | 100% | 0% |
| Average Speed | Lower (safe) | Higher (unsafe) |

### Demonstrated Scenarios

| Scenario | Description | AI Outcome | No-AI Outcome |
|----------|-------------|------------|---------------|
| Highway Merge | Merging vehicle | ✅ Safe | ❌ Collision |
| Highway Overtake | Passing slow car | ✅ Safe | ❌ Collision |
| Intersection | 2 cars at crossroad | ✅ Safe | ❌ Collision |
| T-Junction | Merging traffic | ✅ Safe | ❌ Collision |
| Jaywalker | Pedestrian crossing | ✅ Safe | ❌ Collision |

---

## 🔧 Requirements

### Demo 1 (Python)
- Python 3.10+
- numpy
- pygame (optional)

### Demo 2 (Web)
- Node.js 18+
- npm

---

## 📊 For Presentation

### Recommended Demo Flow:

1. **Start with Demo 1** (Python) - Show the algorithm and metrics
2. **Run intersection scenario** - Clear collision vs safe comparison
3. **Switch to Demo 2** (Web) - Show visual animation
4. **Select WITH_AI scenario** - Show safe passage
5. **Select WITHOUT_AI scenario** - Show collision
6. **Explain the difference** - AI uses intention sharing

### Key Talking Points:
- "With AI, vehicles share their intentions before acting"
- "The AI predicts collision 2-3 seconds ahead"
- "Lower priority vehicle yields to higher priority"
- "Without AI, vehicles are 'distracted' - delayed reaction"
- "Result: 100% collision avoidance with AI"
