# Demo 1: Highway Simulation - AI Collision Avoidance

## Overview
This demo demonstrates **AI-powered collision avoidance** using intention sharing in highway scenarios.

### Key Research Concepts Demonstrated:
- **ISDT (Intention-Sharing & Decentralized Traffic)** - Vehicles broadcast intentions
- **Cross-traffic collision prediction** - AI detects perpendicular traffic
- **Priority-based yielding** - Lower priority vehicles yield to higher priority

## Quick Start

### Option 1: Visual Demo (Recommended for Presentation) 🎮
```bash
python visual_demo.py highway        # Highway scenario
python visual_demo.py intersection   # Intersection scenario
python visual_demo.py merge          # Merge scenario
python visual_demo.py                # Run all scenarios
```
This opens a **pygame window** showing cars moving on the highway.
- **WITH AI**: Vehicle detects obstacles and avoids collisions
- **WITHOUT AI**: Distracted driver crashes

### Option 2: Run Interactive Demo (Terminal)
```bash
python run_demo.py
```

### Option 3: Run All Scenarios (Export JSON)
```bash
python main.py --scenario all --export
```

## Demo Scenarios

| Scenario | Description | AI Result | No-AI Result |
|----------|-------------|-----------|--------------|
| **Highway Merge** | Vehicle merging onto highway | ✅ Safe | ❌ Collision |
| **Highway Overtake** | Overtaking slow vehicle | ✅ Safe | ❌ Collision |
| **Intersection** | 2 cars at crossroad | ✅ Safe | ❌ Collision |
| **T-Junction** | Merging at T-junction | ✅ Safe | ❌ Collision |
| **Jaywalker** | Pedestrian crossing road | ✅ Safe | ❌ Collision |

## File Structure
```
demo1_highway_simulation/
├── visual_demo.py       # 🎮 VISUAL DEMO (pygame window)
├── main.py              # Main simulation runner (AI vs No-AI)
├── run_demo.py          # Interactive terminal demo menu
├── replay_scenario.py   # Replay saved scenarios
├── scenarios/           # Pre-generated JSON scenario files
│   ├── intersection_with_ai.json
│   ├── intersection_without_ai.json
│   ├── highway_merge_with_ai.json
│   └── ... (more scenarios)
```

## How It Works

### With AI (Intention Sharing):
1. Vehicles detect potential collisions using trajectory prediction
2. Higher-priority vehicle proceeds, lower-priority yields
3. V2V intention broadcasting enables coordination
4. Result: **No collision**

### Without AI (Distracted Driver):
1. Vehicles don't communicate
2. Delayed reaction to dangers
3. No coordination at intersections
4. Result: **Collision occurs**

## Output
The demo generates JSON files with:
- Vehicle trajectories (position, velocity over time)
- Collision detection results
- Safety scores
- AI reasoning logs

## Requirements
- Python 3.10+
- numpy
- pygame (optional, for visualization)
