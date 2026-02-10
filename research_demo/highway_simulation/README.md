# HighwayEnv Integration with AI Intention-Sharing LLM

This module integrates your existing AI decision-making services (LLM, ISDT, MAPPO) with the HighwayEnv simulator for realistic autonomous vehicle research.

## 🎯 Main Goal: AI Avoids Accidents, Non-AI Crashes

The primary purpose of this simulation is to **demonstrate that AI-controlled vehicles can avoid accidents** while vehicles without AI assistance (rule-based) are more likely to crash.

### Key Comparison Features:
- **AI + Intention Sharing**: Best collision avoidance through intelligent decision-making and V2V communication
- **AI Only**: Good collision avoidance through intelligent fallback when LLM unavailable  
- **No AI (Rule-based)**: Simulates distracted/slow human reactions - more accidents

## 🚗 Features

- **Real Simulation**: Uses HighwayEnv's physics-based vehicle simulation
- **Intention Sharing**: LLM-based coordination between CAVs (Connected Autonomous Vehicles)
- **AI vs Non-AI Comparison**: Directly compare collision rates
- **Intelligent Fallback**: Even when LLM API fails, AI uses smart collision avoidance
- **Multiple Scenarios**: Highway, Intersection, Merge, Roundabout
- **Metrics Collection**: Safety, efficiency, and coordination metrics
- **Live Visualization**: Real-time rendering of simulation

## 📁 Structure

```
highway_simulation/
├── config/
│   └── simulation_config.py     # Simulation parameters
├── environments/
│   └── intention_sharing_env.py # Custom HighwayEnv wrapper with safety metrics
├── agents/
│   └── llm_agent.py             # LLM-based decision agent with intelligent fallback
├── utils/
│   └── metrics.py               # Performance metrics
├── run_simulation.py            # Main entry point
├── run_ai_comparison.py         # AI vs Non-AI comparison demo
├── run_ai_vs_noai.bat           # Quick start comparison
├── run_comparison.py            # Compare models
└── requirements.txt             # Dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API Keys

Create `.env` file in the `backend/` folder (if not exists):
```
GOOGLE_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_key  # optional
ANTHROPIC_API_KEY=your_key       # optional
```

### 3. Run AI vs Non-AI Comparison

```bash
# Quick comparison (recommended)
run_ai_vs_noai.bat

# Or run directly
python run_ai_comparison.py --scenario highway-merge

# Without rendering (faster)
python run_ai_comparison.py --no-render --num-runs 3
```

### 4. Run Standard Simulation

```bash
# Basic simulation with Gemini
python run_simulation.py

# Run with specific model
python run_simulation.py --model gemini-2.0-flash

# Run without AI (rule-based)
python run_simulation.py --no-ai

# Run comparison between models
python run_comparison.py

# Different scenarios
python run_simulation.py --scenario highway-merge
python run_simulation.py --scenario intersection
python run_simulation.py --scenario roundabout
```

## 🔧 Configuration

Edit `config/simulation_config.py` to customize:

- **Scenario**: highway, intersection, merge, roundabout
- **Number of vehicles**: CAVs and HDVs (Human-Driven Vehicles)
- **Intention sharing**: Enable/disable V2V communication
- **AI Control**: Enable/disable AI decision-making
- **Aggressive HDV**: Make human-driven vehicles more aggressive
- **LLM Model**: gemini, gpt-4, claude

## 📊 Scenarios

### 1. Highway Merge
- CAVs must coordinate lane changes during highway merge
- Tests intention sharing for safe merging

### 2. Intersection
- 4-way intersection with CAVs approaching
- Tests collision avoidance with intention broadcasting

### 3. Roundabout
- Multi-lane roundabout navigation
- Tests complex coordination

## 🧪 Research Metrics

The simulation tracks:
- **Safety Score**: 0-100 composite safety rating
- **Collision Count**: Number of crashes
- **Near Misses**: Close calls (TTC < 1.5s)
- **Collision Risk Events**: Dangerous situations (TTC < 2s)
- **Successful Avoidances**: Times AI prevented collision
- **Min TTC**: Minimum Time-to-Collision observed
- **Min Distance**: Closest approach to other vehicles

## 📈 Expected Results

| Mode | Collision Rate | Safety Score |
|------|---------------|--------------|
| AI + Intention | ~5-15% | 85-100 |
| AI Only | ~10-20% | 75-95 |
| No AI (Rules) | ~40-60% | 30-60 |

## 📝 Example Usage

```python
from highway_simulation import IntentionSharingSimulator

# Create simulator
sim = IntentionSharingSimulator(
    scenario="highway-merge",
    num_cavs=4,
    model="gemini-2.0-flash",
    intention_sharing=True
)

# Run episodes
results = sim.run(num_episodes=10)

# Get metrics
print(f"Collision Rate: {results['collision_rate']}")
print(f"Average Speed: {results['avg_speed']}")
```
