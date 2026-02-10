# System Architecture Diagram

## Unified Multi-Model Collision Avoidance System

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                            │
│                        USER STARTS SIMULATION                              │
│                    (run_unified_simulation.py)                             │
│                                                                            │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     UnifiedMultiModelSimulator                             │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Environment Creation (Integrated in Main)                           │ │
│  │  - HighwayEnv setup (highway-v0 or merge-v0)                        │ │
│  │  - Intention Sharing wrapper                                         │ │
│  │  - V2V communication setup                                           │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                   ┌─────────────┴─────────────┐
                   │    SIMULATION LOOP        │
                   │    (Each Step)            │
                   └─────────────┬─────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                        STEP 1: PERCEPTION                                  │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Extract Vehicle States from Environment                             │ │
│  │  - Ego vehicle position, velocity, heading                           │ │
│  │  - Nearby vehicles (up to 5)                                         │ │
│  │  - Shared intentions from other CAVs                                 │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                    STEP 2: RISK ASSESSMENT                                 │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Calculate Safety Metrics                                            │ │
│  │  - Distance to each nearby vehicle                                   │ │
│  │  - Relative velocity                                                 │ │
│  │  - Time-to-Collision (TTC) = distance / relative_speed              │ │
│  │  - Collision Risk = 1.0 - (distance / safe_distance)                │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │  Emergency Check        │
                    │  TTC < 1.5s?           │
                    └─────┬──────────┬────────┘
                          │ YES      │ NO
                          ▼          │
                   ┌──────────────┐  │
                   │ EMERGENCY    │  │
                   │ BRAKE        │  │
                   │ (-8.0 m/s²) │  │
                   │ OVERRIDE     │  │
                   └──────┬───────┘  │
                          │          │
                          └──────────┼────────────────┐
                                     │                │
                                     ▼                │
┌────────────────────────────────────────────────────────────────────────────┐
│                    STEP 3: MULTI-MODEL DECISIONS                           │
│  ┌────────────────────────────────────────────────────────────────┐       │
│  │           Parallel Query to All Models                         │       │
│  └────────┬────────┬────────┬────────┬────────────────────────────┘       │
│           │        │        │        │                                    │
│  ┌────────▼──┐ ┌──▼────┐ ┌─▼─────┐ ┌▼──────────┐                        │
│  │  ISDT     │ │ MAPPO │ │Q-FAIR │ │   LLM     │                        │
│  │ Sequential│ │Coopera│ │ Fair  │ │ Reasoning │                        │
│  │ Stackel-  │ │ tive  │ │Coordi │ │ + Safety  │                        │
│  │ berg      │ │ Policy│ │nation │ │ Validation│                        │
│  └────────┬──┘ └──┬────┘ └─┬─────┘ └┬──────────┘                        │
│           │        │        │        │                                    │
│  ┌────────▼────────▼────────▼────────▼──────────┐                        │
│  │    steering    accel    steering  accel       │                        │
│  │      0.0       +2.0      -0.1     -1.0        │                        │
│  │    (maintain) (speed)   (left)   (brake)      │                        │
│  └───────────────────┬──────────────────────────┘                        │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                    STEP 4: DECISION FUSION                                 │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Weighted Average Based on Situation                                 │ │
│  │                                                                       │ │
│  │  IF collision_risk > 0.5:  (HIGH RISK)                              │ │
│  │    weights = {LLM: 0.4, ISDT: 0.2, MAPPO: 0.2, QFAIRMIX: 0.2}      │ │
│  │                                                                       │ │
│  │  ELSE:  (NORMAL)                                                     │ │
│  │    weights = {LLM: 0.25, ISDT: 0.25, MAPPO: 0.25, QFAIRMIX: 0.25}  │ │
│  │                                                                       │ │
│  │  final_action = Σ(weight_i × action_i)                              │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                    STEP 5: SAFETY VALIDATION                               │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Check Safety Rules (OVERRIDE IF VIOLATED)                           │ │
│  │                                                                       │ │
│  │  Rule 1: TTC < 1.0s → Emergency Brake (-8.0)                        │ │
│  │  Rule 2: TTC < 2.0s → Hard Brake (min -6.0)                         │ │
│  │  Rule 3: Risk > 0.5 AND accel > 0 → Force Brake (-2.0)             │ │
│  │  Rule 4: Lane change → Check 20m clearance                          │ │
│  │  Rule 5: Speed > 25 m/s → Limit steering to ±0.2                    │ │
│  │  Rule 6: Vehicle ahead < 20m → Block acceleration                   │ │
│  │                                                                       │ │
│  │  IF any rule violated → OVERRIDE action                             │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                  STEP 6: INTENTION BROADCAST                               │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Create IntentionData                                                │ │
│  │  - vehicle_id                                                        │ │
│  │  - position, velocity, heading                                       │ │
│  │  - isdt_action, mappo_action, qfairmix_action, llm_action          │ │
│  │  - unified_action (final decision)                                   │ │
│  │  - collision_risk, ttc, safety_score                                │ │
│  │  - intention_text ("BRAKING", "LANE_CHANGE_LEFT", etc.)            │ │
│  │  - confidence                                                        │ │
│  │                                                                       │ │
│  │  Broadcast to other CAVs via V2V                                    │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     STEP 7: ACTION EXECUTION                               │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Apply action to environment                                         │ │
│  │  action = [steering, acceleration]                                   │ │
│  │                                                                       │ │
│  │  env.step(action)                                                    │ │
│  │    → new_observation                                                 │ │
│  │    → reward                                                          │ │
│  │    → terminated (collision or off-road)                              │ │
│  │    → truncated (time limit)                                          │ │
│  │    → info (crashed, safety metrics)                                  │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     STEP 8: METRICS & LOGGING                              │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │  Update Statistics                                                   │ │
│  │  - Collision count                                                   │ │
│  │  - Near misses (risk > 0.7, no collision)                           │ │
│  │  - Successful avoidances (TTC < 3s, no collision)                   │ │
│  │  - Emergency brakes                                                  │ │
│  │  - Average safety score                                              │ │
│  │                                                                       │ │
│  │  Log trajectory point                                                │ │
│  │  Render visualization (if enabled)                                   │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
                   ┌─────────────┴─────────────┐
                   │  Episode Complete?        │
                   │  (collision or max steps) │
                   └─────┬───────────┬─────────┘
                         │ NO        │ YES
                         │           │
                         │           ▼
                         │   ┌────────────────┐
                         │   │ Save Results   │
                         │   │ to JSON        │
                         │   │ Display Stats  │
                         │   └────────────────┘
                         │
                         └──► LOOP BACK TO STEP 1


═══════════════════════════════════════════════════════════════════════════

                        SAFETY LAYER VISUALIZATION

Layer 1: Pre-emptive     │  Layer 2: Enhanced      │  Layer 3: Post-Decision
Emergency Override       │  LLM Prompting          │  Validation
─────────────────────────┼─────────────────────────┼─────────────────────────
                         │                         │
TTC < 1.0s              │  Safety-first prompt    │  Verify safe distances
    ↓                    │  TTC in context         │      ↓
EMERGENCY_BRAKE          │  Clear safety rules     │  Block unsafe actions
                         │  Action hierarchy       │      ↓
Collision risk > 90%    │  Step-by-step process   │  Override if needed
    ↓                    │                         │
EMERGENCY_BRAKE          │                         │
                         │                         │
═══════════════════════════════════════════════════════════════════════════

                        MODEL FUSION STRATEGY

┌─────────────────────────────────────────────────────────────────┐
│                         NORMAL SITUATION                        │
│                      (collision_risk < 0.3)                     │
├─────────────────────────────────────────────────────────────────┤
│  ISDT (25%) + MAPPO (25%) + Q-FAIR-MIX (25%) + LLM (25%)       │
│  → Balanced multi-model consensus                               │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       MEDIUM RISK SITUATION                      │
│                    (0.3 < collision_risk < 0.7)                 │
├─────────────────────────────────────────────────────────────────┤
│  Favor sequential coordination (ISDT)                           │
│  → Priority-based decision making                               │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       HIGH RISK SITUATION                        │
│                      (collision_risk > 0.7)                     │
├─────────────────────────────────────────────────────────────────┤
│  LLM (40%) + ISDT (20%) + MAPPO (20%) + Q-FAIR-MIX (20%)       │
│  → Favor LLM reasoning and defensive actions                    │
│  → Most conservative action wins                                │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       CRITICAL SITUATION                         │
│                         (TTC < 1.5s)                            │
├─────────────────────────────────────────────────────────────────┤
│  EMERGENCY OVERRIDE - All models bypassed                       │
│  → Immediate maximum braking (-8.0 m/s²)                        │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
Observation (from env)
    ↓
Vehicle States Extraction
    ↓
Risk Assessment (TTC, Collision Risk)
    ↓
    ├──→ ISDT Model → action_1
    ├──→ MAPPO Model → action_2
    ├──→ Q-FAIR-MIX Model → action_3
    └──→ LLM Model (w/ safety context) → action_4
    ↓
Weighted Fusion → combined_action
    ↓
Safety Validation → validated_action
    ↓
Intention Creation → intention_data
    ↓
V2V Broadcast
    ↓
Environment Step
    ↓
Metrics Update
    ↓
Render (if enabled)
    ↓
Loop or Terminate
```

## File Organization

```
research_demo/highway_simulation/
│
├── run_unified_simulation.py  ← MAIN ENTRY POINT (environment integrated here)
│   └── UnifiedMultiModelSimulator
│       ├── _create_environment()  ← Environment creation
│       ├── run_episode()          ← Episode loop
│       └── _extract_vehicle_states()
│
├── agents/
│   ├── unified_agent.py  ← MULTI-MODEL AGENT
│   │   ├── UnifiedMultiModelAgent
│   │   │   ├── get_unified_decision()  ← Main decision method
│   │   │   ├── _gather_model_decisions()  ← Parallel model query
│   │   │   ├── _hybrid_decision()  ← Weighted fusion
│   │   │   ├── _calculate_collision_risk()  ← TTC calculation
│   │   │   └── _validate_safety()  ← Safety rules
│   │   ├── IntentionData  ← Dataclass for V2V
│   │   └── DecisionMode  ← Enum for model selection
│   │
│   └── llm_agent.py  ← ENHANCED LLM (Gemini fix)
│       └── IntentionSharingLLMAgent
│           ├── get_decision()  ← With safety context
│           ├── _build_decision_prompt()  ← Enhanced prompt
│           └── _validate_decision_safety()  ← Post-validation
│
├── environments/
│   └── intention_sharing_env.py  ← V2V wrapper
│
├── config/
│   └── simulation_config.py  ← Configuration classes
│
├── utils/
│   └── metrics.py  ← Metrics tracking
│
├── unified_outputs/  ← Results JSON files
│
├── UNIFIED_README.md  ← User documentation
├── INTEGRATION_SUMMARY.md  ← This summary
└── start_unified.bat  ← Quick start script
```
