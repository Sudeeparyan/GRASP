# Unified Multi-Model Simulation for AI-Driven Collision Avoidance

## Overview

This simulation combines multiple research papers (ISDT, MAPPO, Q-FAIR-MIX) with LLM-based reasoning to create a robust AI system for autonomous vehicle collision avoidance through intention sharing.

## 🎯 Main Features

### 1. **Multi-Model Decision Fusion**
- **ISDT**: Sequential Stackelberg decision-making with priority ordering
- **MAPPO**: Multi-agent proximal policy optimization for cooperative behavior
- **Q-FAIR-MIX**: Fair multi-agent Q-learning with mixing network
- **LLM (Gemini)**: High-level reasoning and safety validation

### 2. **Enhanced Collision Avoidance**
- Real-time Time-to-Collision (TTC) calculation
- Multi-layer safety validation
- Emergency brake system (TTC < 1.5s)
- Defensive driving protocols
- Safety override mechanisms to prevent LLM mistakes

### 3. **V2V Intention Sharing**
- Vehicles broadcast their intended actions
- Coordination based on shared intentions
- Reduced collision risk through predictive awareness
- Real-time intention updates

### 4. **Integrated Environment**
- HighwayEnv-based realistic highway simulation
- Environment embedded in main execution file
- Configurable scenarios (highway, merge, roundabout)
- Real-time visualization with pygame

## 🚀 Quick Start

### Prerequisites
```bash
pip install gymnasium highway-env numpy torch google-generativeai python-dotenv
```

### Setup API Key
1. Create `.env` file in `research_demo/backend/`:
```bash
GOOGLE_API_KEY=your_gemini_api_key_here
```

### Run Simulation
```bash
cd research_demo/highway_simulation
python run_unified_simulation.py
```

Or use the batch file:
```bash
start_unified.bat
```

## 📁 Project Structure

```
research_demo/highway_simulation/
├── run_unified_simulation.py      # Main execution file with integrated environment
├── agents/
│   ├── unified_agent.py           # Multi-model decision fusion agent
│   ├── llm_agent.py              # Enhanced LLM with collision avoidance
│   └── __init__.py
├── environments/
│   └── intention_sharing_env.py  # V2V communication environment
├── config/
│   └── simulation_config.py      # Configuration classes
├── utils/
│   └── metrics.py                # Metrics and evaluation
├── unified_outputs/               # Simulation results
└── start_unified.bat             # Quick start script
```

## 🔧 Configuration

Edit `run_unified_simulation.py` to customize:

```python
config = SimulationConfig(
    scenario=SimScenario.HIGHWAY_MERGE,  # or HIGHWAY, ROUNDABOUT
    llm_model="gemini-2.0-flash-exp",   # LLM model
    num_cavs=4,                          # Number of AI vehicles
    max_steps=200,                       # Simulation duration
    intention_sharing=True,              # Enable V2V
    render_mode="human",                 # Show visualization
    ai_control=True,                     # AI-driven control
)
```

## 📊 How It Works

### Decision Process

1. **Perception**: Environment provides vehicle states
2. **Risk Assessment**: Calculate TTC and collision risk for all nearby vehicles
3. **Multi-Model Query**: Get decisions from all enabled models
   - ISDT: Sequential priority-based
   - MAPPO: Cooperative policy
   - Q-FAIR-MIX: Fair coordination
   - LLM: Reasoning with safety context
4. **Decision Fusion**: Combine model outputs with weighted average
5. **Safety Validation**: Apply safety rules and override if necessary
6. **Intention Broadcast**: Share decision via V2V
7. **Execution**: Apply action to vehicle

### Safety Layers

#### Layer 1: Pre-Decision Emergency Override
- TTC < 1.0s → Immediate emergency brake
- Collision risk > 90% → Maximum braking

#### Layer 2: LLM Enhanced Prompting
- Safety-first prompt structure
- TTC and risk included in context
- Clear safety rules in prompt
- Defensive action prioritization

#### Layer 3: Post-Decision Validation
- Verify safe distances
- Block unsafe lane changes
- Limit steering at high speeds
- Prevent acceleration near obstacles
- Override risky LLM decisions

## 🎮 Controls

The simulation runs autonomously. Watch for:
- **Green vehicles**: AI-controlled (CAVs)
- **Blue vehicles**: Human-driven (HDVs)
- **Red flash**: Collision detected
- **Yellow**: High collision risk

## 📈 Metrics

After simulation, you'll see:
- **Collision Rate**: Number of accidents
- **Near Misses**: High-risk situations avoided
- **Successful Avoidances**: TTC < 3s with no collision
- **Emergency Brakes**: Critical interventions
- **Average Safety Score**: Overall safety performance
- **Average TTC**: Typical time-to-collision

Results are saved to `unified_outputs/` as JSON files.

## 🔬 Research Papers Integrated

1. **ISDT** - Intention-aware Sequential Decision Transformer
   - Sequential Stackelberg coordination
   - Priority-based action ordering
   - Latent intention encoding

2. **MAPPO** - Multi-Agent Proximal Policy Optimization
   - Centralized training, decentralized execution
   - Cooperative policy learning
   - Distribution-based action mapping

3. **Q-FAIR-MIX** - Fair Multi-Agent Q-Learning
   - Fairness measurement via JS divergence
   - Stable Q-estimation
   - Hybrid state encoding with Bi-LSTM

4. **LLM (Gemini)** - Large Language Model Reasoning
   - High-level decision reasoning
   - Safety validation and verification
   - Natural language intention description

## 🛡️ Collision Avoidance Strategy

### Problem: Gemini Model Accidents
The original LLM-only approach had accidents due to:
- Insufficient safety constraints
- Delayed reaction to close vehicles
- Over-confidence in acceleration
- Poor coordination with multiple vehicles

### Solution: Multi-Model + Enhanced Safety
1. **Multi-model consensus**: Reduces single-point failures
2. **Enhanced prompting**: Clear safety rules and TTC context
3. **Safety validation**: Hard constraints on unsafe actions
4. **Emergency overrides**: Immediate brake for critical situations
5. **Intention sharing**: Predictive awareness of other vehicles
6. **Defensive defaults**: Brake when uncertain

## 🧪 Testing

Run comparison tests:
```bash
# Compare AI vs No-AI
python run_comparison.py

# Test different AI models
python run_ai_comparison.py
```

## 📝 Example Output

```
╔═══════════════════════════════════════════════════════════════╗
║    UNIFIED MULTI-MODEL SIMULATION - COLLISION AVOIDANCE      ║
╚═══════════════════════════════════════════════════════════════╝

🚀 Configuration:
   Scenario: highway-merge
   LLM Model: gemini-2.0-flash-exp
   CAVs: 4
   Intention Sharing: ON
   AI Control: ON

Step 10: Reward=2.50, Risk=0.15, TTC=4.2s, Action=MAINTAIN
Step 20: Reward=2.30, Risk=0.42, TTC=2.8s, Action=DEFENSIVE_BRAKE
Step 30: Reward=2.10, Risk=0.08, TTC=8.5s, Action=ACCELERATING

================================================================================
✅ SIMULATION COMPLETE!
================================================================================
   Average Steps: 200
   Average Reward: 450.50
   Total Collisions: 0
   Near Misses: 3
   Successful Avoidances: 5
   Emergency Brakes: 2
   Average Speed: 24.5 m/s
   Average Safety Score: 0.92/1.00
   Collision Rate: 0.00 per episode
================================================================================
🎉 PERFECT SAFETY - No collisions!
👍 5 successful collision avoidances!
```

## 🐛 Troubleshooting

### No visualization window
- Check pygame installation: `pip install pygame`
- Set `render_mode="rgb_array"` for headless mode

### API errors
- Verify GOOGLE_API_KEY in `.env`
- Check API quota and rate limits
- Ensure internet connection

### High collision rate
- Increase safety threshold in config
- Enable all models for better consensus
- Reduce `packet_loss_rate` for better communication
- Lower `max_steps` for shorter episodes

## 📄 License

Research and educational use.

## 👥 Credits

Combines research from:
- ISDT paper (Intention-aware Sequential Decision Transformer)
- MAPPO paper (Multi-Agent Proximal Policy Optimization)
- Q-FAIR-MIX paper (Fair Multi-Agent Q-Learning)
- HighwayEnv simulation environment

## 🔮 Future Improvements

- [ ] Load pre-trained ISDT/MAPPO/Q-FAIR-MIX models
- [ ] Online learning and model updates
- [ ] More complex scenarios (urban, intersections)
- [ ] Multi-vehicle coordination patterns
- [ ] Real-world vehicle dynamics
- [ ] ROS integration for real vehicle testing
