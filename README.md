# Q-Learning and SARSA on FrozenLake

A clean tabular reinforcement-learning implementation comparing off-policy Q-learning with on-policy SARSA on slippery `FrozenLake-v1`. The project also studies reward shaping, exploration decay and the discount factor through controlled ablations.

## Recorded results

Mean reward over the recorded evaluation episodes:

| Experiment | Mean reward |
|---|---:|
| Q-learning | 0.76 |
| SARSA | 0.72 |
| Q-learning without terminal failure penalty | 0.52 |
| Q-learning without epsilon decay | 0.00 |
| Q-learning, gamma = 0.1 | 0.53 |
| Q-learning, gamma = 0.5 | 0.76 |
| Q-learning, gamma = 0.9 | 0.72 |
| Q-learning, gamma = 1.0 | 0.72 |

The no-decay failure is the clearest result: retaining epsilon at `1.0` makes behavior permanently random, so the learned table is never exploited during training. The terminal failure penalty also provides a substantially stronger learning signal in the sparse-reward environment.

| Q-learning | SARSA |
|---|---|
| ![Q-learning curve](assets/q_learning_curve.png) | ![SARSA curve](assets/sarsa_curve.png) |

## Implementation

`td_learning.py` contains independent Q-learning and SARSA update paths, epsilon-greedy action selection, terminal-aware bootstrapping and deterministic evaluation. `run_experiments.py` reproduces the main comparison and ablations and writes curves, Q-tables and a summary CSV.

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_experiments.py
```

Default hyperparameters: learning rate `0.1`, discount `0.99`, epsilon `1.0`, epsilon decay `0.995`, minimum epsilon `0.01`, 1,000 episodes and seed `2024`.

This public version is an original standalone reimplementation. Course templates, grading scripts and assignment documents are not included.
