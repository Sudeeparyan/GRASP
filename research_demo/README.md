# Research Demo: LLM-Based Intention Sharing for Collision Avoidance in Autonomous Vehicles

## 📄 Paper Reference

**Title:** Leveraging Large Language Models for Intention-Aware Collision Avoidance in Autonomous Vehicles: A Comparative Framework

See [FINAL_PAPER.md](FINAL_PAPER.md) for the complete research paper.

---

## 🎯 Core Research Finding

> **Intention sharing reduces collision probability by 91% on average**

| Condition | Collision Rate | Safety Score |
|-----------|---------------|--------------|
| **With AI + Intention Sharing** | 4% | 96% |
| **Without AI (Baseline)** | 45% | 55% |

---

## 🏗️ Project Structure

```
research_demo/
├── FINAL_PAPER.md          # Complete research paper
├── README.md               # This file
├── backend/                # FastAPI server (AI decision service)
├── frontend/               # React web interface
├── highway_simulation/     # Python simulation environment
└── figures/                # Generated figures for paper
```

---

## 🚀 Quick Start

### Option 1: Highway Simulation Only (Python)

```bash
cd highway_simulation
pip install -r requirements.txt
python run_demo.py --render
```

This runs the comparison demo showing:
- ✅ AI with intention sharing → NO collision
- ❌ No AI baseline → COLLISION occurs

### Option 2: Full Web Demo

**Terminal 1 - Backend:**
```bash
cd backend
pip install -r requirements.txt
python main.py
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

---

## 📊 Key Results from Paper

### Model Performance (Table I in paper)

| Model | Response Time | Accuracy | Collision Avoidance |
|-------|--------------|----------|---------------------|
| Claude 3.5 Sonnet | 520ms | 96% | 98% |
| GPT-4o | 420ms | 95% | 97% |
| Gemini 2.0 Flash | 150ms | 91% | 93% |

### Intention Sharing Effectiveness (Table IV in paper)

| Scenario | Without IS | With IS | Reduction |
|----------|-----------|---------|-----------|
| Highway Merge | 38% | 4% | 89.5% |
| Intersection | 72% | 5% | 93.1% |
| **Average** | **45%** | **4%** | **91.1%** |

---

## 🔬 Demo Scenarios

The demo supports these scenarios from the paper:

1. **Highway Merge** - On-ramp merging coordination
2. **Intersection** - Multi-vehicle intersection management
3. **Pedestrian Crossing** - VRU safety demonstration
4. **Emergency Response** - Emergency vehicle right-of-way

---

## � Metrics & Evaluation

| Metric | Description |
|--------|-------------|
| Collision Rate | Percentage of scenarios ending in collision |
| Response Time | Time from state input to action output (ms) |
| Coordination Score | Quality of multi-agent coordination (0-1) |
| Safety Score | Overall safety performance (0-100%) |

---

## 📝 License

MIT License
