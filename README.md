# AURA-RL — reproducible pilot

Uncertainty-Aware Reinforcement Learning for Robust Mobile Robot Navigation

AI-assisted pilot comparing fixed speed, rule-based control, and PPO with and without three explicit sensor-health features. Steering is shared. The hypothesis that health-aware PPO improves performance was not confirmed.

## Run locally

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

The run generates trained model weights, raw episode CSVs, training logs and figures. The complete separate experiment archive contains the original saved artifacts. The GitHub version includes the source, aggregate and per-seed results, all 96 recorded training updates and the latest paper source. The original raw episode data, saved model weights, figures and compiled paper are still in the separate submission archive; see report/README.md for transfer and compilation instructions.

## Protocol

10 m square arena; six to ten circles; 36 LiDAR rays, 3 m range, 12 minimum-range sectors; 0.2 s interval and 300-step horizon. Three speeds (0, 0.10 and 0.25 m/s). True pose and fault labels are hidden from the policy; heading is assumed exact. Speed-dependent odometry bias, missing rays, range noise and stale scans simulate degradation. The shared steering controller uses measured ranges and a validity mask.

Native PyTorch PPO replaces the proposed Gymnasium/Stable-Baselines3 implementation. Two separate 64x64 tanh networks, Adam 3e-4, gamma 0.99, GAE 0.95, clip 0.2, 2048 samples per rollout, 64-sample minibatches, four epochs. Each model used 32,768 interactions, below the proposed 300,000. Training seeds 11/22/33, development seed 6501, test seed 9901. Four rule threshold candidates selected by development mean return.

196,608 total training interactions; six trained models; 3,200 held-out evaluation records, not 3,200 independent maps. 100 matched scenarios per fault regime, reused across PPO seeds. Both PPO variants deterministically selected nominal speed throughout testing. Under severe combined faults, fixed speed and PPO achieved 55% success, 30% collisions and 15% timeouts; rule-based control achieved 50%, 24% and 26%. This is a negative pilot finding, not a demonstrated PPO improvement. No physical robot validation or significance claim.

## Files

- simulator.py: vectorized simulation and rule policy
- run.py: PPO training and evaluation
- analyze.py: metrics and figures
- trajectory.py: representative paired replay
- test_simulator.py: unit tests
- results/summary.csv and config.json: measured pilot and protocol

## Attribution

ChatGPT generated the initial implementation, tests, analysis scripts and documentation and executed the pilot. Independent student review and verification are necessary. Course submission must comply with applicable AI policy; no claim of unaided student authorship is made.

Reference: Schulman et al., Proximal Policy Optimization Algorithms (2017), https://arxiv.org/abs/1707.06347.
