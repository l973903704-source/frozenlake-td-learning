from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from td_learning import TDConfig, TabularTDAgent, make_frozen_lake


def moving_average(values: np.ndarray, window: int = 50) -> np.ndarray:
    return np.asarray(
        [values[max(0, index - window + 1) : index + 1].mean() for index in range(len(values))]
    )


def run(
    name: str,
    algorithm: str,
    config: TDConfig,
    output_dir: Path,
    evaluation_episodes: int,
) -> float:
    env = make_frozen_lake()
    agent = TabularTDAgent(
        env.observation_space.n, env.action_space.n, algorithm, config
    )
    rewards, steps = agent.train(env)
    score = agent.evaluate(env, episodes=evaluation_episodes)

    plt.plot(steps, moving_average(rewards))
    plt.xlabel("environment steps")
    plt.ylabel("mean reward over last 50 episodes")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(output_dir / f"{name}.png", dpi=180)
    plt.close()
    np.save(output_dir / f"{name}_q_table.npy", agent.q)
    env.close()
    return score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base = TDConfig(episodes=args.episodes)
    experiments = [
        ("q_learning", "q_learning", base),
        ("sarsa", "sarsa", base),
        ("q_no_failure_penalty", "q_learning", replace(base, failure_penalty=0.0)),
        ("q_no_epsilon_decay", "q_learning", replace(base, epsilon_decay=1.0)),
    ]
    experiments.extend(
        (f"q_gamma_{gamma}", "q_learning", replace(base, gamma=gamma))
        for gamma in (0.1, 0.5, 0.9, 1.0)
    )

    rows = []
    for name, algorithm, config in experiments:
        score = run(
            name,
            algorithm,
            config,
            args.output_dir,
            args.evaluation_episodes,
        )
        rows.append((name, score))
        print(f"{name}: mean evaluation reward={score:.3f}")

    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("experiment", "mean_evaluation_reward"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
