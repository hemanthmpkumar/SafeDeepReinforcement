from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution

from run_ev_charging_entropy_mask import experiment_hashes
from run_ev_charging_failure_benchmark import ROOT, software_versions, write_rows
from run_ev_charging_reward_diagnostics import diagnostic_hashes
from safe_grid_rl.ev_charging_failure import EVChargingFailureEnvironment, FailureRegime


NOISE_REPLICATES = (0, 1)


def audit_hashes() -> dict[str, str]:
    return {
        **diagnostic_hashes(),
        **experiment_hashes(),
        str(Path(__file__).relative_to(ROOT)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def checkpoint_path(regime: str, method: str, seed: int) -> Path:
    artifacts = ROOT / "artifacts/ev_charging"
    if method == "auto":
        return artifacts / "failure_benchmark/runs" / regime / "sac" / f"seed_{seed}.zip"
    if method == "low":
        return artifacts / "reward_diagnostics/fixed_sac" / regime / f"seed_{seed}.zip"
    if method in ("full", "connected"):
        return artifacts / "entropy_mask" / regime / method / f"seed_{seed}.zip"
    raise ValueError(f"Unknown SAC method: {method}")


def soft_returns(rewards: np.ndarray, log_probs: np.ndarray, gamma: float, alpha: float, tail: float) -> np.ndarray:
    if rewards.shape != log_probs.shape or rewards.ndim != 1:
        raise ValueError("Rewards and log probabilities must be one-dimensional and equally sized.")
    returns = np.empty_like(rewards, dtype=float)
    remaining = tail
    for i in range(len(rewards) - 1, -1, -1):
        returns[i] = rewards[i] + gamma * remaining
        remaining = returns[i] - alpha * log_probs[i]
    return returns


def audit_episode(model: SAC, regime: FailureRegime, seed: int, scenario: int, replicate: int) -> dict[str, object]:
    env = EVChargingFailureEnvironment(regime=regime, seed=scenario)
    observation, _ = env.reset(seed=scenario)
    torch.manual_seed(3_000_000 + seed * 100_000 + scenario * 10 + replicate)
    alpha = float(model.log_ent_coef.exp().item()) if model.log_ent_coef is not None else float(model.ent_coef_tensor.item())
    observations: list[np.ndarray] = []
    normalized_actions: list[np.ndarray] = []
    rewards: list[float] = []
    log_probs: list[float] = []
    connected_entropy: list[float] = []
    inactive_entropy: list[float] = []
    sample_steps = list(range(0, env.episode_steps, 12))
    for step in range(env.episode_steps):
        obs_tensor = torch.as_tensor(observation[None, :], dtype=torch.float32)
        with torch.no_grad():
            action_tensor, log_prob = model.actor.action_log_prob(obs_tensor)
            if step in sample_steps:
                distribution = model.actor.action_dist
                if (
                    not isinstance(distribution, SquashedDiagGaussianDistribution)
                    or distribution.distribution is None
                    or distribution.gaussian_actions is None
                ):
                    raise TypeError("Audit requires a squashed diagonal Gaussian actor.")
                per_action = distribution.distribution.log_prob(distribution.gaussian_actions) - torch.log(
                    1 - action_tensor.square() + distribution.epsilon
                )
                mask = torch.as_tensor(env.connected > 0.5)
                connected_entropy.append(float(-per_action[0, mask].sum().item()))
                inactive_entropy.append(float(-per_action[0, ~mask].sum().item()))
                observations.append(observation.copy())
                normalized_actions.append(action_tensor[0].cpu().numpy().copy())
        action = model.policy.unscale_action(action_tensor.cpu().numpy())[0]
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        log_probs.append(float(log_prob.item()))
        if terminated or truncated:
            break
    if len(rewards) != env.episode_steps or len(observations) != len(sample_steps):
        raise RuntimeError(f"Incomplete SAC audit episode: {regime}/{seed}/{scenario}/{replicate}")

    with torch.no_grad():
        obs_tensor = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
        action_tensor = torch.as_tensor(np.asarray(normalized_actions), dtype=torch.float32)
        q1, q2 = model.critic(obs_tensor, action_tensor)
        q1_values, q2_values = q1.cpu().numpy().reshape(-1), q2.cpu().numpy().reshape(-1)
        terminal_obs = torch.as_tensor(observation[None, :], dtype=torch.float32)
        terminal_action, terminal_log_prob = model.actor.action_log_prob(terminal_obs)
        target_q = torch.cat(model.critic_target(terminal_obs, terminal_action), dim=1).min(dim=1).values
        terminal_value = float((target_q - alpha * terminal_log_prob).item())
    rewards_array, logs_array = np.asarray(rewards), np.asarray(log_probs)
    finite = soft_returns(rewards_array, logs_array, model.gamma, alpha, 0.0)[sample_steps]
    bootstrapped = soft_returns(rewards_array, logs_array, model.gamma, alpha, terminal_value)[sample_steps]
    q_min = np.minimum(q1_values, q2_values)
    satisfaction = [
        float(np.clip((env.soc_kwh[i] - session.initial_soc_kwh) / session.demand_kwh, 0, 1))
        for i, session in enumerate(env.scenarios)
    ]
    row: dict[str, object] = {
        "regime": regime, "training_seed": seed, "scenario_seed": scenario, "noise_replicate": replicate,
        "satisfaction": float(np.mean(satisfaction)), "training_reward_return": float(np.sum(rewards)),
        "entropy_coefficient": alpha, "connected_entropy": float(np.mean(connected_entropy)),
        "inactive_entropy": float(np.mean(inactive_entropy)),
        "q_minus_finite_soft_return": float(np.mean(q_min - finite)),
        "absolute_q_finite_gap": float(np.mean(np.abs(q_min - finite))),
        "q_minus_bootstrapped_soft_return": float(np.mean(q_min - bootstrapped)),
        "absolute_q_bootstrapped_gap": float(np.mean(np.abs(q_min - bootstrapped))),
        "absolute_twin_q_gap": float(np.mean(np.abs(q1_values - q2_values))),
    }
    env.close()
    return row


def audit_job(job: tuple[FailureRegime, str, int, tuple[int, ...], str, dict[str, str], dict[str, str]]) -> str:
    regime, method, seed, scenarios, output_name, hashes, software = job
    torch.set_num_threads(1)
    checkpoint = checkpoint_path(regime, method, seed)
    directory = Path(output_name) / regime / method
    result_path = directory / f"seed_{seed}.csv"
    record_path = directory / f"seed_{seed}.json"
    config = {
        "regime": regime, "method": method, "seed": seed, "scenarios": list(scenarios),
        "noise_replicates": list(NOISE_REPLICATES), "input_sha256": hashes, "software": software,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    if result_path.exists() or record_path.exists():
        if not result_path.is_file() or not record_path.is_file():
            raise RuntimeError(f"Incomplete SAC audit output: {result_path}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["configuration"] != config or record["sha256"] != hashlib.sha256(result_path.read_bytes()).hexdigest():
            raise ValueError(f"SAC audit provenance mismatch: {result_path}")
        return f"Reused {regime}/{method}/{seed}"
    model = SAC.load(checkpoint, device="cpu")
    rows = []
    for scenario in scenarios:
        for replicate in NOISE_REPLICATES:
            row = audit_episode(model, regime, seed, scenario, replicate)
            rows.append({"method": method, **row})
    write_rows(result_path, rows)
    record_path.write_text(json.dumps({
        "configuration": config, "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")
    return f"Completed {regime}/{method}/{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stochastic-execution and soft-critic audit of SAC checkpoints.")
    parser.add_argument("--methods", nargs="+", choices=("auto", "low", "full", "connected"), default=("auto", "low", "full", "connected"))
    parser.add_argument("--training-seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(1042, 1072)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ev_charging/sac_audit")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be positive.")
    for values in (args.methods, args.training_seeds, args.scenario_seeds):
        if not values or len(set(values)) != len(values):
            parser.error("Methods and seed lists must be nonempty and unique.")
    hashes, software = audit_hashes(), software_versions()
    jobs = [
        (regime, method, seed, tuple(args.scenario_seeds), str(args.output.resolve()), hashes, software)
        for regime in ("baseline", "dense_reward") for method in args.methods for seed in args.training_seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(audit_job, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    main()
