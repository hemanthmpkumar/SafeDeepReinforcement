from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
from gymnasium.wrappers import FlattenObservation

from .environment import VoltVAREnvironment


def train_a2c(timesteps: int, learning_rate: float, unique: bool,
              output: Path, seed: int = 42):
    try:
        from stable_baselines3 import A2C
    except ImportError as exc:
        raise RuntimeError("Install training dependencies: pip install -e '.[dev]'") from exc

    env = VoltVAREnvironment(unique_curves=unique, seed=seed)
    model = A2C(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        gamma=0.95,
        policy_kwargs={"net_arch": dict(pi=[64, 32], vf=[64, 32])},
        seed=seed,
        verbose=1,
    )
    model.learn(total_timesteps=timesteps)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    return output


def evaluate_model(model_path: Path, episodes: int = 10, seed: int = 42):
    from stable_baselines3 import A2C
    env = VoltVAREnvironment(seed=seed)
    model = A2C.load(model_path, env=env)
    returns = []
    compliant = []
    voltages = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
            compliant.append(info["compliant"])
            voltages.extend([info["mean_voltage"]])
        returns.append(total)
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "compliance_rate": float(np.mean(compliant)),
        "mean_voltage": float(np.mean(voltages)),
    }
