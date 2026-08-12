from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

try:
    import gymnasium as gym
except ImportError:  # Compatibility with environments that still provide Gym.
    import gym  # type: ignore[no-redef]
import numpy as np

if not hasattr(np, "bool8"):  # Gym < 0.27 compatibility when NumPy >= 2 is installed.
    np.bool8 = np.bool_  # type: ignore[attr-defined]


Algorithm = Literal["q_learning", "sarsa"]


@dataclass
class TDConfig:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon: float = 1.0
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.01
    episodes: int = 1_000
    failure_penalty: float = -1.0
    seed: int = 2024


class TabularTDAgent:
    def __init__(
        self,
        states: int,
        actions: int,
        algorithm: Algorithm,
        config: TDConfig,
    ) -> None:
        self.q = np.zeros((states, actions), dtype=np.float64)
        self.actions = actions
        self.algorithm = algorithm
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def action(self, state: int, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.actions))
        best = np.flatnonzero(self.q[state] == self.q[state].max())
        return int(self.rng.choice(best))

    def train(self, env: gym.Env) -> tuple[np.ndarray, np.ndarray]:
        epsilon = self.config.epsilon
        rewards, cumulative_steps = [], []
        total_steps = 0

        for episode in range(self.config.episodes):
            reset_result = env.reset(seed=self.config.seed + episode)
            state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            action = self.action(state, epsilon)
            terminated = truncated = False
            episode_reward = 0.0

            while not (terminated or truncated):
                step_result = env.step(action)
                if len(step_result) == 5:
                    next_state, reward, terminated, truncated, _ = step_result
                else:
                    next_state, reward, done, _ = step_result
                    terminated, truncated = bool(done), False
                done = terminated or truncated
                episode_reward += reward
                total_steps += 1
                shaped_reward = (
                    self.config.failure_penalty if done and reward == 0 else reward
                )

                if self.algorithm == "q_learning":
                    bootstrap = 0.0 if done else self.q[next_state].max()
                    next_action = self.action(next_state, epsilon)
                else:
                    next_action = self.action(next_state, epsilon)
                    bootstrap = 0.0 if done else self.q[next_state, next_action]

                target = shaped_reward + self.config.gamma * bootstrap
                self.q[state, action] += self.config.alpha * (
                    target - self.q[state, action]
                )
                state, action = next_state, next_action

            rewards.append(episode_reward)
            cumulative_steps.append(total_steps)
            epsilon = max(epsilon * self.config.epsilon_decay, self.config.epsilon_min)

        return np.asarray(rewards), np.asarray(cumulative_steps)

    def evaluate(self, env: gym.Env, episodes: int = 100) -> float:
        rewards = []
        for episode in range(episodes):
            reset_result = env.reset(seed=self.config.seed + 100_000 + episode)
            state = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            terminated = truncated = False
            total = 0.0
            while not (terminated or truncated):
                action = int(np.argmax(self.q[state]))
                step_result = env.step(action)
                if len(step_result) == 5:
                    state, reward, terminated, truncated, _ = step_result
                else:
                    state, reward, done, _ = step_result
                    terminated, truncated = bool(done), False
                total += reward
            rewards.append(total)
        return float(np.mean(rewards))


def make_frozen_lake() -> gym.Env:
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
