from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import A2C, PPO, SAC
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


ORIGINAL = ROOT / "artifacts/ev_charging/failure_benchmark"
FIXED_ALPHA = 0.01


def diagnostic_hashes() -> dict[str, str]:
    return {
        **input_hashes(),
        str(Path(__file__).relative_to(ROOT)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    result = np.empty(len(rewards), dtype=float)
    remaining = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        remaining = rewards[index] + gamma * remaining
        result[index] = remaining
    return result


def train_fixed_sac(job: tuple[FailureRegime, int, int, tuple[int, ...], str, dict[str, str], dict[str, str]]) -> str:
    regime, seed, timesteps, scenarios, output_name, hashes, software = job
    torch.set_num_threads(1)
    directory = Path(output_name) / "fixed_sac" / regime
    model_path = directory / f"seed_{seed}.zip"
    history_path = directory / f"seed_{seed}_training.csv"
    evaluation_path = directory / f"seed_{seed}_evaluation.csv"
    metadata_path = directory / f"seed_{seed}.json"
    config = {
        "regime": regime, "seed": seed, "timesteps": timesteps, "scenarios": list(scenarios),
        "entropy_coefficient": FIXED_ALPHA, "input_sha256": hashes, "software": software,
    }
    files = (model_path, history_path, evaluation_path, metadata_path)
    if any(path.exists() for path in files):
        if not all(path.is_file() for path in files):
            raise RuntimeError(f"Incomplete fixed-SAC run: {directory}/{seed}")
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        if record["configuration"] != config:
            raise ValueError(f"Fixed-SAC provenance mismatch: {metadata_path}")
        for path in (model_path, history_path, evaluation_path):
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"][path.name]:
                raise ValueError(f"Fixed-SAC output hash mismatch: {path}")
        return f"Reused fixed SAC {regime}/{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    env = Monitor(EVChargingFailureEnvironment(regime=regime, seed=seed))
    model = SAC(
        "MlpPolicy", env, learning_rate=0.0003, gamma=0.95, buffer_size=100_000,
        learning_starts=288, batch_size=128, train_freq=8, gradient_steps=1,
        policy_kwargs={"net_arch": [64, 32], "activation_fn": torch.nn.ReLU},
        ent_coef=FIXED_ALPHA, seed=seed, device="cpu", verbose=0,
    )
    history = TrainingHistory()
    model.learn(total_timesteps=timesteps, callback=history)
    if model.num_timesteps != timesteps or len(history.rows) != timesteps // 288:
        raise RuntimeError(f"Incomplete fixed-SAC training: {regime}/{seed}")
    model.save(model_path)
    write_rows(history_path, history.rows)
    rows = [evaluate_episode(regime, scenario, "sac_fixed", seed, model) for scenario in scenarios]
    write_rows(evaluation_path, rows)
    metadata_path.write_text(json.dumps({
        "configuration": config,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (model_path, history_path, evaluation_path)
        },
    }, indent=2) + "\n", encoding="utf-8")
    env.close()
    return f"Completed fixed SAC {regime}/{seed}"


def collect_episode(
    regime: FailureRegime,
    scenario_seed: int,
    algorithm: str,
    seed: int | None,
    model: A2C | PPO | SAC | None,
    *,
    severe_headroom: bool = False,
) -> dict[str, object]:
    env = EVChargingFailureEnvironment(regime=regime, seed=scenario_seed)
    if severe_headroom:
        env.filter.transformer_limit_pu = 0.7
    observation, _ = env.reset(seed=scenario_seed)
    observations: list[np.ndarray] = []
    sample_steps: list[int] = []
    rewards: list[float] = []
    histogram = np.zeros(20, dtype=int)
    connected_count = 0
    baseline_unsafe = post_unsafe = filter_steps = 0
    for step in range(env.episode_steps):
        if step % 12 == 0:
            observations.append(observation.copy())
            sample_steps.append(step)
            connected_count += int(np.count_nonzero(env.connected))
        if algorithm == "half_rate":
            action = np.full(env.ev_count, 0.5, dtype=np.float32)
        elif algorithm == "max_rate":
            action = env.connected.astype(np.float32).copy()
        elif model is not None:
            action, _ = model.predict(observation, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
        else:
            raise ValueError(f"Model required for {algorithm}")
        histogram += np.histogram(action[env.connected > 0.5], bins=np.linspace(0, 1, 21))[0]
        base = max(0.0, float(env._profile_load[step]) - 0.35 * float(env._profile_pv[step]))
        baseline_unsafe += int(base > env.filter.transformer_limit_pu + env.transformer_violation_tolerance_pu)
        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        post_unsafe += int(info["transformer_violation"])
        filter_steps += int(info["barrier_activation"])
        if terminated or truncated:
            break
    if len(rewards) != env.episode_steps or histogram.sum() == 0:
        raise RuntimeError(f"Incomplete or empty diagnostic episode: {regime}/{algorithm}/{scenario_seed}")

    sample_tensor = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device="cpu")
    gap = abs_gap = entropy = alpha = None
    with torch.no_grad():
        if isinstance(model, (A2C, PPO)):
            predicted = model.policy.predict_values(sample_tensor).cpu().numpy().reshape(-1)
            observed = discounted_returns(rewards, model.gamma)[sample_steps]
            gap = float(np.mean(predicted - observed))
            abs_gap = float(np.mean(np.abs(predicted - observed)))
        elif isinstance(model, SAC):
            torch.manual_seed(1_000_000 + int(seed) * 10_000 + scenario_seed)
            _, log_probability = model.actor.action_log_prob(sample_tensor)
            entropy = float(-log_probability.mean().item())
            alpha = (
                float(model.log_ent_coef.exp().item())
                if model.log_ent_coef is not None else float(model.ent_coef_tensor.item())
            )
    satisfaction = [
        float(np.clip((env.soc_kwh[i] - scenario.initial_soc_kwh) / scenario.demand_kwh, 0, 1))
        for i, scenario in enumerate(env.scenarios)
    ]
    row: dict[str, object] = {
        "regime": "severe_headroom" if severe_headroom else regime,
        "algorithm": algorithm, "training_seed": seed, "scenario_seed": scenario_seed,
        "satisfaction": float(np.mean(satisfaction)),
        "episode_return": float(np.sum(rewards)),
        "connected_action_count": int(histogram.sum()),
        "mean_connected_evs": connected_count / len(sample_steps),
        "value_minus_deterministic_return": gap,
        "absolute_value_return_gap": abs_gap,
        "sac_joint_entropy_sample": entropy,
        "sac_entropy_coefficient": alpha,
        "baseline_transformer_unsafe_steps": baseline_unsafe,
        "post_transformer_unsafe_steps": post_unsafe,
        "transformer_penalty": -10.0 * post_unsafe,
        "filter_steps": filter_steps,
    }
    row.update({f"action_bin_{index:02}": int(value) for index, value in enumerate(histogram)})
    env.close()
    return row


def probe_job(job: tuple[str, str, int | None, tuple[int, ...], str, dict[str, str]]) -> str:
    regime, algorithm, seed, scenarios, output_name, hashes = job
    torch.set_num_threads(1)
    output = Path(output_name) / "probes" / regime / algorithm
    label = "reference" if seed is None else f"seed_{seed}"
    result_path = output / f"{label}.csv"
    metadata_path = output / f"{label}.json"
    source_regime = "tight_headroom" if regime == "severe_headroom" else regime
    if algorithm == "sac_fixed":
        model_path = Path(output_name) / "fixed_sac" / source_regime / f"seed_{seed}.zip"
        model = SAC.load(model_path, device="cpu")
    elif algorithm in ("a2c", "ppo", "sac"):
        model_path = ORIGINAL / "runs" / source_regime / algorithm / f"seed_{seed}.zip"
        model = {"a2c": A2C, "ppo": PPO, "sac": SAC}[algorithm].load(model_path, device="cpu")
    else:
        model_path = None
        model = None
    config = {
        "regime": regime, "algorithm": algorithm, "seed": seed, "scenarios": list(scenarios),
        "input_sha256": hashes, "software": software_versions(),
        "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path else None,
    }
    if result_path.exists() or metadata_path.exists():
        if not result_path.is_file() or not metadata_path.is_file():
            raise RuntimeError(f"Incomplete diagnostic output: {result_path}")
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        if record["configuration"] != config or hashlib.sha256(result_path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Diagnostic provenance mismatch: {result_path}")
        return f"Reused probe {regime}/{algorithm}/{seed}"
    rows = [
        collect_episode(
            source_regime, scenario, algorithm, seed, model, severe_headroom=regime == "severe_headroom",
        )
        for scenario in scenarios
    ]
    write_rows(result_path, rows)
    metadata_path.write_text(json.dumps({
        "configuration": config, "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")
    return f"Completed probe {regime}/{algorithm}/{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose reward timing, SAC entropy, and constraint penalties.")
    parser.add_argument("--stage", choices=("train", "probe"), required=True)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(1042, 1072)))
    parser.add_argument("--timesteps", type=int, default=51_840)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ev_charging/reward_diagnostics")
    args = parser.parse_args()
    if args.timesteps < 288 or args.timesteps % 288 or args.workers < 1:
        parser.error("Timesteps must be a positive multiple of 288; workers must be positive.")
    for values in (args.training_seeds, args.scenario_seeds):
        if not values or len(set(values)) != len(values):
            parser.error("Seed lists must be nonempty and unique.")
    hashes = diagnostic_hashes()
    output = str(args.output.resolve())
    scenarios = tuple(args.scenario_seeds)
    if args.stage == "train":
        software = software_versions()
        jobs = [
            (regime, seed, args.timesteps, scenarios, output, hashes, software)
            for regime in ("baseline", "dense_reward") for seed in args.training_seeds
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for result in executor.map(train_fixed_sac, jobs):
                print(result, flush=True)
    else:
        jobs = [
            (regime, algorithm, seed, scenarios, output, hashes)
            for regime in ("baseline", "dense_reward")
            for algorithm in ("a2c", "ppo", "sac", "sac_fixed")
            for seed in args.training_seeds
        ]
        jobs.extend(
            ("severe_headroom", algorithm, seed, scenarios, output, hashes)
            for algorithm in ("a2c", "ppo", "sac") for seed in args.training_seeds
        )
        jobs.extend([
            ("baseline", "half_rate", None, scenarios, output, hashes),
            ("severe_headroom", "max_rate", None, scenarios, output, hashes),
        ])
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for result in executor.map(probe_job, jobs):
                print(result, flush=True)


if __name__ == "__main__":
    main()
