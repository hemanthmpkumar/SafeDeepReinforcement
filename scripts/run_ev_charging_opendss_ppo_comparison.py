from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import A2C, PPO

from run_ev_charging_opendss_ablations import (
    ABLATIONS,
    ROOT,
    evaluate_model,
    train_model,
    write_rows,
)
from safe_grid_rl.ev_charging_opendss import OpenDSSChargingEnvironment


TRAINING_SEEDS = (42, 43, 44, 45, 46)
SCENARIO_SEEDS = tuple(range(2000, 2050))
TIMESTEPS = 51_840


def validate_checkpoint(model: A2C | PPO, seed: int, algorithm: str) -> None:
    if (
        model.num_timesteps != TIMESTEPS
        or model.seed != seed
        or model.observation_space.shape != (88,)
        or model.action_space.shape != (20,)
        or model.gamma != 0.95
        or model.n_steps != 24
    ):
        raise ValueError(f"{algorithm} checkpoint for seed {seed} does not match the comparison design")
    if algorithm == "PPO" and (
        not isinstance(model, PPO)
        or model.n_epochs != 4
        or model.batch_size != 24
        or model.gae_lambda != 0.95
        or model.learning_rate != 0.0003
    ):
        raise ValueError(f"PPO checkpoint for seed {seed} has incompatible hyperparameters")
    if algorithm == "A2C" and (
        not isinstance(model, A2C)
        or model.learning_rate != 0.001
        or model.gae_lambda != 1.0
    ):
        raise ValueError(f"A2C checkpoint for seed {seed} has incompatible hyperparameters")


def train_ppo(seed: int, timesteps: int, output: Path) -> PPO:
    env = OpenDSSChargingEnvironment(
        ev_count=10, seed=seed, pv_nameplate_kw=20.4, arrival_pattern="evening_cluster"
    )
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=0.0003,
        n_steps=24,
        batch_size=24,
        n_epochs=4,
        gamma=0.95,
        gae_lambda=0.95,
        clip_range=0.2,
        policy_kwargs={"net_arch": {"pi": [64, 32], "vf": [64, 32]}, "activation_fn": torch.nn.ReLU},
        seed=seed,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=timesteps, progress_bar=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    env.close()
    return model


def main() -> None:
    torch.set_num_threads(1)
    output = ROOT / "artifacts" / "ev_charging" / "opendss_ppo_comparison"
    original = ROOT / "artifacts" / "ev_charging" / "opendss_ablations" / "models" / "baseline"
    baseline = ABLATIONS[0]
    rows = []
    model_hashes = {}
    for seed in TRAINING_SEEDS:
        if seed in (42, 43, 44):
            path = original / f"seed_{seed}.zip"
            a2c = A2C.load(path, device="cpu")
        else:
            path = output / "models" / "baseline" / f"seed_{seed}.zip"
            if path.exists():
                a2c = A2C.load(path, device="cpu")
            else:
                print(f"Training A2C seed {seed}", flush=True)
                a2c, _ = train_model(baseline, seed, output, ev_count=10, pv_nameplate_kw=20.4)
        validate_checkpoint(a2c, seed, "A2C")
        model_hashes[f"A2C/{seed}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        for pattern in ("evening_cluster", "uniform"):
            for scenario in SCENARIO_SEEDS:
                row = evaluate_model(
                    a2c, baseline, seed, scenario, ev_count=10,
                    pv_nameplate_kw=20.4, arrival_pattern=pattern,
                )
                row["algorithm"] = "A2C"
                row["arrival_pattern"] = pattern
                rows.append(row)
        del a2c

        path = output / "models" / "ppo" / f"seed_{seed}.zip"
        if path.exists():
            ppo = PPO.load(path, device="cpu")
        else:
            print(f"Training PPO seed {seed}", flush=True)
            ppo = train_ppo(seed, TIMESTEPS, path)
        validate_checkpoint(ppo, seed, "PPO")
        model_hashes[f"PPO/{seed}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        for pattern in ("evening_cluster", "uniform"):
            for scenario in SCENARIO_SEEDS:
                row = evaluate_model(
                    ppo, baseline, seed, scenario, ev_count=10,
                    pv_nameplate_kw=20.4, arrival_pattern=pattern,
                )
                row["algorithm"] = "PPO"
                row["arrival_pattern"] = pattern
                rows.append(row)
        del ppo

    lookup = {
        (row["algorithm"], row["training_seed"], row["scenario_seed"], row["arrival_pattern"]): row
        for row in rows
    }
    seed_rows = []
    for pattern in ("evening_cluster", "uniform"):
        for seed in TRAINING_SEEDS:
            a2c = np.array([
                lookup[("A2C", seed, scenario, pattern)]["mean_charging_satisfaction"]
                for scenario in SCENARIO_SEEDS
            ])
            ppo = np.array([
                lookup[("PPO", seed, scenario, pattern)]["mean_charging_satisfaction"]
                for scenario in SCENARIO_SEEDS
            ])
            seed_rows.append({
                "arrival_pattern": pattern,
                "training_seed": seed,
                "scenario_count": len(SCENARIO_SEEDS),
                "a2c_mean_satisfaction": float(np.mean(a2c)),
                "ppo_mean_satisfaction": float(np.mean(ppo)),
                "ppo_minus_a2c": float(np.mean(ppo - a2c)),
            })

    write_rows(output / "episode_metrics.csv", rows)
    write_rows(output / "seed_summary.csv", seed_rows)
    metadata = {
        "training_seeds": list(TRAINING_SEEDS),
        "scenario_seeds": list(SCENARIO_SEEDS),
        "training_timesteps_per_model": TIMESTEPS,
        "environment": "Identical delayed-reward, filtered OpenDSS environment with synthetic sessions",
        "training_arrival_pattern": "evening_cluster",
        "evaluation_arrival_patterns": ["evening_cluster", "uniform"],
        "ppo": {
            "learning_rate": 0.0003, "n_steps": 24, "batch_size": 24, "n_epochs": 4,
            "gamma": 0.95, "gae_lambda": 0.95, "clip_range": 0.2,
            "network_widths": [64, 32], "activation": "ReLU",
        },
        "a2c": "Baseline configuration in opendss_ablations/run_metadata.json",
        "evaluation": "Deterministic, paired scenario seeds; matched training seed labels do not imply paired optimization randomness.",
        "software": {
            "python": platform.python_version(),
            "stable_baselines3": version("stable-baselines3"),
            "torch": version("torch"),
            "opendssdirect.py": version("opendssdirect.py"),
        },
        "checkpoint_sha256": model_hashes,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"A2C/PPO comparison written to {output}")


if __name__ == "__main__":
    main()
