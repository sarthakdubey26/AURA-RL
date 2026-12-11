# AURA-RL

Uncertainty-Aware Reinforcement Learning for Robust Mobile Robot Navigation.

AI-assisted reproducible pilot studying discrete speed adaptation under degraded LiDAR and odometry. The research comparison uses fixed speed, threshold-based control, PPO with 15 observations, and PPO with 18 observations. Steering is shared. The pilot did not confirm the proposed PPO advantage.

## Reproduce

Python 3.10+; CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p models results
python -m unittest test_simulator -v
python run.py --steps 32768 --seeds 11 22 33 --episodes 100 --dev-episodes 24
python analyze.py
python trajectory.py
```

The local experiment package contains the six trained weights, raw episode records, figures and documentation. This GitHub publication is initially incomplete until those artifacts have been transferred. Running the reproduction commands generates them anew.

## Measured pilot

196,608 training interactions (32,768 per model); 3,200 evaluation records across four fault regimes; three training seeds per PPO variant, 100 distinct test scenarios per regime. Both PPO variants selected nominal speed during deterministic evaluation. In combined severe faults, fixed speed and PPO achieved 55% success, 30% collisions and 15% timeouts; the rule-based baseline achieved 50%, 24% and 26%, respectively.

Native PyTorch PPO and NumPy simulation were used instead of the originally proposed Gymnasium/Stable-Baselines3 setup. This is a reduced-budget pilot, not a physical robot validation or a statistically established improvement.

## Attribution

Implementation, tests and pilot analysis were generated and executed with ChatGPT assistance; independent review and verification are necessary. No claim of original unaided student work is made. Course submission must comply with course policy.

Reference: Schulman et al., Proximal Policy Optimization Algorithms (2017), https://arxiv.org/abs/1707.06347.
