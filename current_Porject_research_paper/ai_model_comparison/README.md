# AI Model Comparison for Autonomous Vehicle Decision-Making

## Research Paper: Intention Sharing and AI Models for Accident Avoidance

This folder contains the complete testing framework and analysis tools for comparing AI models (GPT-4, Claude, Gemini) in autonomous vehicle decision-making scenarios.

## 📁 Project Structure

```
ai_model_comparison/
├── config.py                 # Configuration and test scenarios
├── model_tester.py          # Main testing framework
├── analysis_report.py       # Statistical analysis and report generation
├── visualizations.py        # Publication-quality figure generation
├── run_comparison.py        # Main execution script
├── requirements.txt         # Python dependencies
├── .env.example            # API key template
└── README.md               # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
# Copy example env file
cp .env.example .env

# Edit .env with your API keys
```

### 3. Run Demo (No API Keys Required)

```bash
python run_comparison.py
# Choose 'demo' when prompted
```

### 4. Run Full Comparison (API Keys Required)

```bash
python run_comparison.py
# Choose 'y' when prompted
```

## 📊 Generated Outputs

### Reports
- `comparison_table.txt` - ASCII formatted comparison table
- `comparison_tables.tex` - LaTeX tables for paper
- `model_comparison.csv` - Raw data export

### Visualizations
- `figure_1_overview.png/pdf` - Overall performance comparison
- `figure_2_complexity.png/pdf` - Performance by complexity
- `figure_3_intention_sharing.png/pdf` - Intention sharing effectiveness
- `figure_4_tradeoff.png/pdf` - Speed vs accuracy analysis
- `figure_5_cost.png/pdf` - Cost-performance analysis
- `figure_6_radar.png/pdf` - Multi-dimensional comparison

## 🧪 Test Scenarios

| Scenario | Description | Complexity |
|----------|-------------|------------|
| INTERSECTION_2_CARS | Two vehicles at intersection | LOW |
| INTERSECTION_4_CARS | Four-way AI coordination | HIGH |
| HIGHWAY_MERGE | Highway merge with intent | MEDIUM |
| PEDESTRIAN_JAYWALKER | Jaywalking pedestrian | CRITICAL |
| T_JUNCTION_MERGE | T-junction merging | MEDIUM |
| AGGRESSIVE_DRIVER | Aggressive human driver | HIGH |
| MULTI_LANE_OVERTAKE | Highway overtake | HIGH |
| EMERGENCY_RESPONSE | Emergency vehicle | CRITICAL |

## 📈 Key Metrics

- **Response Time (ms)**: Time from scenario to decision
- **Decision Accuracy (%)**: Correct decisions per scenario
- **Collision Avoidance Rate (%)**: Successful collision prevention
- **Weighted Score**: Composite performance metric

## 🔬 Research Paper

See `../RESEARCH_PAPER_CONTENT.md` for the full research paper content including:
- Abstract
- Introduction & Background
- Methodology
- Results & Analysis
- Discussion & Conclusions
- References

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@article{intention_sharing_ai_2024,
  title={Intention Sharing and AI Models for Accident Avoidance in Autonomous Vehicles},
  author={Your Name},
  journal={Your Journal},
  year={2024}
}
```

## ⚠️ Important Notes

1. **API Costs**: Running full tests incurs API costs. Use demo mode for free testing.
2. **Rate Limits**: Tests include delays to respect API rate limits.
3. **Statistical Validity**: Default 30 runs per scenario for statistical significance.
4. **Model Versions**: Results may vary with model updates.

## 🤝 Contributing

Contributions welcome! Please ensure tests pass before submitting PRs.

## 📄 License

MIT License - See LICENSE file for details.
