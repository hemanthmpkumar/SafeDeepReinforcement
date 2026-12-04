from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from safe_grid_rl.ev_charging import (
    EVChargingEnvironment,
    evaluate_ev_policy,
    fair_ev_policy,
    uncontrolled_ev_policy,
)


THESIS_CONFIG = {
    "algorithm": "A2C",
    "policy": "MlpPolicy",
    "hidden_layers": [64, 32],
    "activation": "ReLU",
    "learning_rate": 0.001,
    "gamma": 0.95,
    "n_steps": 288,
    "episodes": 180,
    "total_timesteps": 51840,
    "episode_steps": 288,
    "batch_size": "not applicable to Stable-Baselines3 A2C",
    "parameter_noise": "not implemented by Stable-Baselines3 A2C",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate EV charging A2C using the dissertation's Chapter 2 configuration."
    )
    parser.add_argument("--ev-count", type=int, default=10)
    parser.add_argument("--episode-steps", type=int, default=288)
    parser.add_argument("--timesteps", type=int, default=51840)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/ev_charging/thesis_config"),
    )
    args = parser.parse_args()

    if args.timesteps < 1:
        parser.error("--timesteps must be positive")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be positive")
    if not args.baselines_only and args.episode_steps != THESIS_CONFIG["episode_steps"]:
        parser.error("Thesis-matched run requires --episode-steps 288")

    env = EVChargingEnvironment(
        ev_count=args.ev_count,
        episode_steps=args.episode_steps,
        seed=args.seed,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    evaluation_seed = args.seed + 1000

    results = {
        "uncontrolled": evaluate_ev_policy(
            env, uncontrolled_ev_policy, episodes=args.eval_episodes, seed=evaluation_seed
        ),
        "fair_urgency": evaluate_ev_policy(
            env, fair_ev_policy, episodes=args.eval_episodes, seed=evaluation_seed
        ),
    }

    if args.baselines_only:
        csv_path = args.output / "baseline_metrics.csv"
        fieldnames = ["policy", *next(iter(results.values())).keys()]
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for name, metrics in results.items():
                writer.writerow({"policy": name, **metrics})
        print(f"EV charging baseline metrics written to {csv_path}")
        for name, metrics in results.items():
            print(name, metrics)
        return

    try:
        import torch
        from stable_baselines3 import A2C
    except ImportError as exc:
        raise RuntimeError(
            "Install the project training dependencies before running A2C."
        ) from exc

    model_path = args.output / "ev_charging_a2c"
    model = A2C(
        "MlpPolicy",
        EVChargingEnvironment(
            ev_count=args.ev_count,
            episode_steps=args.episode_steps,
            seed=args.seed,
        ),
        learning_rate=float(THESIS_CONFIG["learning_rate"]),
        n_steps=int(THESIS_CONFIG["n_steps"]),
        gamma=float(THESIS_CONFIG["gamma"]),
        policy_kwargs={
            "net_arch": {
                "pi": THESIS_CONFIG["hidden_layers"],
                "vf": THESIS_CONFIG["hidden_layers"],
            },
            "activation_fn": torch.nn.ReLU,
        },
        seed=args.seed,
        verbose=1,
        device="cpu",
    )
    train_started = perf_counter()
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    training_seconds = perf_counter() - train_started
    model.save(model_path)
    saved_model = model_path.with_suffix(".zip")

    def trained_policy(
        observation: np.ndarray,
        _env: EVChargingEnvironment,
    ) -> np.ndarray:
        del _env
        action, _ = model.predict(observation, deterministic=True)
        return action

    results["a2c_thesis_config"] = evaluate_ev_policy(
        env,
        trained_policy,
        episodes=args.eval_episodes,
        seed=evaluation_seed,
    )

    csv_path = args.output / "evaluation_metrics.csv"
    fieldnames = ["policy", *next(iter(results.values())).keys()]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for name, metrics in results.items():
            writer.writerow({"policy": name, **metrics})

    run_metadata = {
        "configuration": {
            **THESIS_CONFIG,
            "ev_count": args.ev_count,
            "seed": args.seed,
            "requested_timesteps": args.timesteps,
            "evaluation_episodes": args.eval_episodes,
            "evaluation_seed": evaluation_seed,
            "training_device": "cpu",
        },
        "training_seconds": training_seconds,
        "saved_model": str(saved_model),
        "evaluation_csv": str(csv_path),
        "power_system_model": (
            "EV charging uses an analytical voltage/transformer proxy driven by local "
            "IEEE 123-bus hourly load/PV profiles; it is not an OpenDSS EV co-simulation."
        ),
    }
    metadata_path = args.output / "run_metadata.json"
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    print(f"EV charging evaluation metrics written to {csv_path}")
    print(f"A2C model saved to {saved_model}")
    print(f"Run metadata written to {metadata_path}")
    for name, metrics in results.items():
        print(name, metrics)


if __name__ == "__main__":
    main()
