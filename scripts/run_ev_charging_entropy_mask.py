from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from run_ev_charging_failure_benchmark import (
    ROOT,
    TrainingHistory,
    evaluate_episode,
    input_hashes,
    software_versions,
    write_rows,
)
from safe_grid_rl.ev_charging_failure import EVChargingFailureEnvironment, FailureRegime
from safe_grid_rl.ev_sac_entropy import ConnectedEntropySACPolicy


ALPHA = 0.145


def experiment_hashes() -> dict[str, str]:
    files = (Path(__file__), ROOT / "safe_grid_rl/ev_sac_entropy.py")
    return {
        **input_hashes(),
        **{
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
    }


def train_job(job: tuple[FailureRegime, str, int, int, tuple[int, ...], str, dict[str, str], dict[str, str]]) -> str:
    regime, entropy_scope, seed, timesteps, scenarios, output_name, hashes, software = job
    torch.set_num_threads(1)
    directory = Path(output_name) / regime / entropy_scope
    checkpoint = directory / f"seed_{seed}.zip"
    history = directory / f"seed_{seed}_training.csv"
    evaluation = directory / f"seed_{seed}_evaluation.csv"
    record_path = directory / f"seed_{seed}.json"
    config = {
        "regime": regime, "entropy_scope": entropy_scope, "seed": seed, "timesteps": timesteps,
        "scenario_seeds": list(scenarios), "entropy_coefficient": ALPHA,
        "input_sha256": hashes, "software": software,
    }
    files = (checkpoint, history, evaluation, record_path)
    if any(path.exists() for path in files):
        if not all(path.is_file() for path in files):
            raise RuntimeError(f"Incomplete entropy-mask run: {directory}/{seed}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["configuration"] != config:
            raise ValueError(f"Entropy-mask configuration mismatch: {record_path}")
        for path in (checkpoint, history, evaluation):
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"][path.name]:
                raise ValueError(f"Entropy-mask output hash mismatch: {path}")
        return f"Reused {regime}/{entropy_scope}/{seed}"

    directory.mkdir(parents=True, exist_ok=True)
    env = Monitor(EVChargingFailureEnvironment(regime=regime, seed=seed))
    policy = "MlpPolicy" if entropy_scope == "full" else ConnectedEntropySACPolicy
    model = SAC(
        policy, env, learning_rate=0.0003, gamma=0.95, buffer_size=100_000,
        learning_starts=288, batch_size=128, train_freq=8, gradient_steps=1,
        policy_kwargs={"net_arch": [64, 32], "activation_fn": torch.nn.ReLU},
        ent_coef=ALPHA, seed=seed, device="cpu", verbose=0,
    )
    callback = TrainingHistory()
    model.learn(total_timesteps=timesteps, callback=callback)
    if model.num_timesteps != timesteps or len(callback.rows) != timesteps // 288:
        raise RuntimeError(f"Incomplete entropy-mask training: {directory}/{seed}")
    model.save(checkpoint)
    write_rows(history, callback.rows)
    write_rows(evaluation, [
        evaluate_episode(regime, scenario, f"sac_{entropy_scope}", seed, model)
        for scenario in scenarios
    ])
    record_path.write_text(json.dumps({
        "configuration": config,
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (checkpoint, history, evaluation)},
    }, indent=2) + "\n", encoding="utf-8")
    env.close()
    return f"Completed {regime}/{entropy_scope}/{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched SAC full- versus connected-action entropy experiment.")
    parser.add_argument("--training-seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(1042, 1072)))
    parser.add_argument("--timesteps", type=int, default=51_840)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ev_charging/entropy_mask")
    args = parser.parse_args()
    if args.timesteps < 288 or args.timesteps % 288 or args.workers < 1:
        parser.error("Timesteps must be a positive multiple of 288; workers must be positive.")
    for values in (args.training_seeds, args.scenario_seeds):
        if not values or len(set(values)) != len(values):
            parser.error("Seed lists must be nonempty and unique.")
    hashes = experiment_hashes()
    software = software_versions()
    jobs = [
        (regime, scope, seed, args.timesteps, tuple(args.scenario_seeds), str(args.output.resolve()), hashes, software)
        for regime in ("baseline", "dense_reward")
        for scope in ("full", "connected")
        for seed in args.training_seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(train_job, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    main()
