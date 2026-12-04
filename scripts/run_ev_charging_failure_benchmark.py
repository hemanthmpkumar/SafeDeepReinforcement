from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from safe_grid_rl.ev_charging_failure import EVChargingFailureEnvironment, FailureRegime, REGIMES


ROOT = Path(__file__).resolve().parents[1]
TRAIN_REGIMES = tuple(regime for regime in REGIMES if regime != "arrival_shift")
ALGORITHMS = ("a2c", "ppo", "sac")


class TrainingHistory(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, int | float]] = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self.rows.append({
                    "episode": len(self.rows) + 1,
                    "timesteps": int(self.num_timesteps),
                    "training_return": float(info["episode"]["r"]),
                })
        return True


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No records to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def input_hashes() -> dict[str, str]:
    files = [
        Path(__file__),
        ROOT / "safe_grid_rl/ev_charging.py",
        ROOT / "safe_grid_rl/ev_charging_failure.py",
        *[
            ROOT / "feeder/123Bus" / name
            for name in ("LoadShape1.CSV", "LoadShape2.CSV", "LoadShape3.CSV", "pv_profile_60min.csv")
        ],
    ]
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "gymnasium", "torch", "stable-baselines3")},
    }


def evaluate_episode(
    regime: FailureRegime,
    scenario_seed: int,
    algorithm: str,
    training_seed: int | None,
    model: A2C | PPO | SAC | None,
) -> dict[str, object]:
    env = EVChargingFailureEnvironment(regime=regime, seed=scenario_seed)
    observation, _ = env.reset(seed=scenario_seed)
    total_return = total_shaped_return = 0.0
    requested_sum = requested_near_zero = requested_count = 0
    filter_steps = post_unsafe = baseline_unsafe = 0
    for _ in range(env.episode_steps):
        if model is None:
            action = env.connected.astype(np.float32).copy()
        else:
            action, _ = model.predict(observation, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
        connected_actions = action[env.connected > 0.5]
        requested_sum += float(np.sum(connected_actions))
        requested_near_zero += int(np.count_nonzero(connected_actions <= 0.01))
        requested_count += len(connected_actions)
        index = env.step_index
        no_ev_loading = max(0.0, float(env._profile_load[index]) - 0.35 * float(env._profile_pv[index]))
        baseline_unsafe += int(
            no_ev_loading > env.filter.transformer_limit_pu + env.transformer_violation_tolerance_pu
        )
        observation, reward, terminated, truncated, info = env.step(action)
        total_return += float(info["original_reward"])
        total_shaped_return += float(reward)
        filter_steps += int(info["barrier_activation"])
        post_unsafe += int(
            bool(info["transformer_violation"])
            or bool(info["voltage_violation"])
        )
        if terminated or truncated:
            break
    satisfaction = [
        float(np.clip((env.soc_kwh[i] - scenario.initial_soc_kwh) / scenario.demand_kwh, 0, 1))
        for i, scenario in enumerate(env.scenarios)
    ]
    result = {
        "regime": regime,
        "algorithm": algorithm,
        "training_seed": training_seed,
        "scenario_seed": scenario_seed,
        "satisfaction": float(np.mean(satisfaction)),
        "original_return": total_return,
        "training_objective_return": total_shaped_return,
        "mean_requested_action": requested_sum / requested_count,
        "fraction_near_zero_action": requested_near_zero / requested_count,
        "filter_steps": filter_steps,
        "baseline_transformer_unsafe_steps": baseline_unsafe,
        "post_unsafe_steps": post_unsafe,
        "mean_connection_steps": float(np.mean([
            scenario.departure_step - scenario.arrival_step for scenario in env.scenarios
        ])),
    }
    env.close()
    return result


def train_and_evaluate(job: tuple[FailureRegime, str, int, int, tuple[int, ...], str, dict[str, str], dict[str, str]]) -> str:
    regime, algorithm, seed, timesteps, scenarios, output_name, hashes, software = job
    torch.set_num_threads(1)
    output = Path(output_name)
    directory = output / "runs" / regime / algorithm
    checkpoint = directory / f"seed_{seed}.zip"
    record_path = directory / f"seed_{seed}.json"
    evaluation_path = directory / f"seed_{seed}_evaluation.csv"
    history_path = directory / f"seed_{seed}_training.csv"
    configuration = {
        "regime": regime, "algorithm": algorithm, "training_seed": seed,
        "timesteps": timesteps, "scenario_seeds": list(scenarios),
        "input_sha256": hashes, "software": software,
    }
    files = (checkpoint, record_path, evaluation_path, history_path)
    if any(path.exists() for path in files):
        if not all(path.is_file() for path in files):
            raise RuntimeError(f"Incomplete cached run: {regime}/{algorithm}/{seed}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["configuration"] != configuration:
            raise ValueError(f"Cached run configuration mismatch: {record_path}")
        for path in (checkpoint, evaluation_path, history_path):
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"][path.name]:
                raise ValueError(f"Cached run hash mismatch: {path}")
        return f"Reused {regime}/{algorithm}/{seed}"

    directory.mkdir(parents=True, exist_ok=True)
    env = Monitor(EVChargingFailureEnvironment(regime=regime, seed=seed))
    policy_kwargs = {"net_arch": [64, 32], "activation_fn": torch.nn.ReLU}
    common = dict(
        policy="MlpPolicy", env=env, gamma=0.95, policy_kwargs=policy_kwargs,
        seed=seed, device="cpu", verbose=0,
    )
    if algorithm == "a2c":
        model = A2C(**common, learning_rate=0.001, n_steps=288)
    elif algorithm == "ppo":
        model = PPO(**common, learning_rate=0.0003, n_steps=288, batch_size=72, n_epochs=4, gae_lambda=0.95)
    elif algorithm == "sac":
        model = SAC(
            **common, learning_rate=0.0003, buffer_size=100_000, learning_starts=288,
            batch_size=128, train_freq=8, gradient_steps=1,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    history = TrainingHistory()
    model.learn(total_timesteps=timesteps, callback=history)
    if model.num_timesteps != timesteps or len(history.rows) != timesteps // 288:
        raise RuntimeError(f"Incomplete training: {regime}/{algorithm}/{seed}")
    model.save(checkpoint)
    write_rows(history_path, history.rows)
    evaluation_regimes = (regime, "arrival_shift") if regime == "baseline" else (regime,)
    rows = [
        evaluate_episode(test_regime, scenario, algorithm, seed, model)
        for test_regime in evaluation_regimes for scenario in scenarios
    ]
    write_rows(evaluation_path, rows)
    record_path.write_text(json.dumps({
        "configuration": configuration,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (checkpoint, evaluation_path, history_path)
        },
    }, indent=2) + "\n", encoding="utf-8")
    env.close()
    return f"Completed {regime}/{algorithm}/{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled analytical EV failure benchmark.")
    parser.add_argument("--regimes", nargs="+", choices=TRAIN_REGIMES, default=list(TRAIN_REGIMES))
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--training-seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(1042, 1072)))
    parser.add_argument("--timesteps", type=int, default=51_840)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ev_charging/failure_benchmark")
    args = parser.parse_args()
    if args.timesteps < 288 or args.timesteps % 288:
        parser.error("--timesteps must be a positive multiple of 288")
    if args.workers < 1:
        parser.error("--workers must be positive")
    for values in (args.regimes, args.algorithms, args.training_seeds, args.scenario_seeds):
        if not values or len(set(values)) != len(values):
            parser.error("All selected regimes, algorithms, and seed lists must be nonempty and unique")
    output = args.output.resolve()
    hashes = input_hashes()
    software = software_versions()
    jobs = [
        (regime, algorithm, seed, args.timesteps, tuple(args.scenario_seeds), str(output), hashes, software)
        for regime in args.regimes for algorithm in args.algorithms for seed in args.training_seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(train_and_evaluate, jobs):
            print(result, flush=True)
    eval_regimes = [*args.regimes]
    if "baseline" in args.regimes:
        eval_regimes.append("arrival_shift")
    references = [
        evaluate_episode(regime, scenario, "max_rate", None, None)
        for regime in eval_regimes for scenario in args.scenario_seeds
    ]
    write_rows(output / "max_rate_episodes.csv", references)
    (output / "run_metadata.json").write_text(json.dumps({
        "training_regimes": args.regimes, "evaluation_regimes": eval_regimes,
        "algorithms": args.algorithms, "training_seeds": args.training_seeds,
        "scenario_seeds": args.scenario_seeds, "timesteps": args.timesteps,
        "input_sha256": hashes, "software": software,
        "evaluation": "Deterministic actions; original delayed-reward return is reported for all regimes.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark outputs written to {output}", flush=True)


if __name__ == "__main__":
    main()
