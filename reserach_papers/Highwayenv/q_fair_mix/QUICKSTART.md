# Quick Start Guide - Q-FAIR-MIX

## Installation (5 minutes)

```bash
# 1. Navigate to project
cd research_demo/q_fair_mix

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify installation
python test_implementation.py
```

## Run Your First Training (10 minutes)

```bash
# Start training with default settings
python train.py

# Monitor progress with Tensorboard
tensorboard --logdir logs/tensorboard
```

You should see output like:
```
Creating environment...
Creating Q-FAIR-MIX agent...
Using device: cuda

Starting training for 10000 episodes...
======================================================================

Episode 100/10000
  Steps: 8547
  Epsilon: 0.9145
  Return: -2.34
  Cooperative Rate: 45.23%
  Buffer Size: 100 episodes
  Recent Loss: 0.0234
  Fairness Loss: 0.0056
```

## Quick Evaluation

```bash
# After training (or with pretrained model)
python evaluate.py --model logs/final_model.pt --episodes 10 --render
```

## Understanding the Output

### Training Metrics

- **Return**: Episode reward (higher is better)
- **Cooperative Rate**: % time vehicles cooperate (target: >80%)
- **Fairness Loss**: JS divergence (lower is better, <0.1 ideal)
- **Collision Rate**: Should decrease over training

### Key Files Generated

```
logs/
├── tensorboard/           # Training curves
├── checkpoint_*.pt        # Model checkpoints
├── final_model.pt         # Final trained model
└── training_curves.png    # Summary plots
```

## Customize Training

Edit `configs/hyperparameters.yaml`:

```yaml
training:
  max_episodes: 5000        # Reduce for quick test
  batch_size: 16            # Reduce if GPU memory limited
  epsilon_decay_steps: 25000  # Faster exploration decay
```

## Troubleshooting

### "CUDA out of memory"
```yaml
training:
  batch_size: 16  # or 8
```

### "Slow training"
- Enable GPU if available
- Reduce environment complexity:
```yaml
environment:
  vehicles_count: 30  # default is 50
```

### "cvxopt not installed"
- The system will use polynomial fallback automatically
- Or install: `conda install -c conda-forge cvxopt`

## Next Steps

1. **Monitor Training**: Open Tensorboard and watch metrics
2. **Adjust Hyperparameters**: Tune based on performance
3. **Compare Baselines**: Run VDN and QMIX variants
4. **Analyze Results**: Use evaluation script with visualizations

## Common Commands

```bash
# Training
python train.py --config configs/hyperparameters.yaml

# Evaluation
python evaluate.py --model logs/final_model.pt --episodes 100

# Rendering
python evaluate.py --model logs/final_model.pt --episodes 10 --render

# Testing
python test_implementation.py
```

## Expected Timeline

- **Test run**: 10 minutes (verify everything works)
- **Short training**: 2-3 hours (1000 episodes)
- **Full training**: 12-24 hours (10000 episodes)
- **Evaluation**: 5-10 minutes (100 episodes)

## Success Indicators

After training, you should see:
- ✅ Episode returns increasing
- ✅ Cooperative rate > 60% (ideally > 80%)
- ✅ Fairness loss decreasing (< 0.1)
- ✅ Collision rate decreasing (< 10%)
- ✅ Stable Q-values (not exploding)

Now you're ready to train Q-FAIR-MIX! 🚗🚗
