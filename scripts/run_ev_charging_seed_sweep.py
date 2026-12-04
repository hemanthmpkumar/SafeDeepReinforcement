from __future__ import annotations

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback

from safe_grid_rl.ev_charging import EVChargingEnvironment, fair_ev_policy


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("zero_action", "random_action", "max_rate", "urgency_rule", "a2c")


class EpisodeReturnCallback(BaseCallback):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self.seed = seed
        self.rows: list[dict[str, int | float]] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is not None:
                self.rows.append(
                    {
                        "training_seed": self.seed,
                        "episode": len(self.rows) + 1,
                        "timesteps": int(self.num_timesteps),
                        "episode_return": float(episode["r"]),
                    }
                )
        return True


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_model(seed: int, output: Path, timesteps: int) -> tuple[A2C, list[dict[str, int | float]]]:
    (output / "models").mkdir(parents=True, exist_ok=True)
    env = EVChargingEnvironment(ev_count=10, episode_steps=288, seed=seed)
    model = A2C(
        "MlpPolicy",
        env,
        learning_rate=0.001,
        n_steps=288,
        gamma=0.95,
        policy_kwargs={
            "net_arch": {"pi": [64, 32], "vf": [64, 32]},
            "activation_fn": torch.nn.ReLU,
        },
        seed=seed,
        verbose=0,
        device="cpu",
    )
    callback = EpisodeReturnCallback(seed)
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
    model.save(output / "models" / f"a2c_seed_{seed}")
    env.close()
    return model, callback.rows


def evaluate_episode(
    policy: str,
    scenario_seed: int,
    training_seed: int | None,
    model: A2C | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    env = EVChargingEnvironment(ev_count=10, episode_steps=288, seed=scenario_seed)
    observation, _ = env.reset(seed=scenario_seed)
    scenario_rng = np.random.default_rng(scenario_seed + 50_000)
    episode_return = 0.0
    peak_dispatch_kw = 0.0
    voltage_violations = 0
    transformer_violations = 0
    filter_activations = 0
    action_rows: list[dict[str, Any]] = []

    for step in range(env.episode_steps):
        if policy == "zero_action":
            action = np.zeros(env.ev_count, dtype=np.float32)
        elif policy == "random_action":
            action = scenario_rng.uniform(0.0, 1.0, size=env.ev_count).astype(np.float32)
        elif policy == "max_rate":
            action = env.connected.copy().astype(np.float32)
        elif policy == "urgency_rule":
            action = fair_ev_policy(observation, env)
        elif policy == "a2c" and model is not None:
            action, _ = model.predict(observation, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            for ev_index in np.flatnonzero(env.connected > 0.5):
                action_rows.append(
                    {
                        "training_seed": training_seed,
                        "scenario_seed": scenario_seed,
                        "step": step,
                        "ev_index": int(ev_index),
                        "normalized_requested_action": float(action[ev_index]),
                    }
                )
        else:
            raise ValueError(f"Unsupported policy/model combination: {policy}")

        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        peak_dispatch_kw = max(peak_dispatch_kw, float(info["dispatched_kw"]))
        voltage_violations += int(info["voltage_violation"])
        transformer_violations += int(info["transformer_violation"])
        filter_activations += int(info["barrier_activation"])
        if terminated or truncated:
            break

    session_rows: list[dict[str, Any]] = []
    session_satisfaction: list[float] = []
    for ev_index, scenario in enumerate(env.scenarios):
        satisfaction = float(
            np.clip(
                (env.soc_kwh[ev_index] - scenario.initial_soc_kwh)
                / max(scenario.demand_kwh, 1e-6),
                0.0,
                1.0,
            )
        )
        session_satisfaction.append(satisfaction)
        session_rows.append(
            {
                "policy": policy,
                "training_seed": training_seed,
                "scenario_seed": scenario_seed,
                "ev_index": ev_index,
                "arrival_step": scenario.arrival_step,
                "departure_step": scenario.departure_step,
                "requested_energy_kwh": scenario.demand_kwh,
                "initial_soc_fraction": scenario.initial_soc_kwh / scenario.capacity_kwh,
                "max_charger_power_kw": scenario.max_power_kw,
                "delivered_satisfaction": satisfaction,
            }
        )

    values = np.asarray(session_satisfaction, dtype=float)
    squared_sum = float(np.sum(values**2))
    episode_row = {
        "policy": policy,
        "training_seed": training_seed,
        "scenario_seed": scenario_seed,
        "mean_charging_satisfaction": float(np.mean(values)),
        "episode_return": float(episode_return),
        "peak_dispatch_kw": float(peak_dispatch_kw),
        "q10_session_satisfaction": float(np.quantile(values, 0.10)),
        "min_session_satisfaction": float(np.min(values)),
        "evs_below_80": int(np.count_nonzero(values < 0.8)),
        "jain_fairness_index": float(np.sum(values) ** 2 / (len(values) * squared_sum))
        if squared_sum > 0
        else float("nan"),
        "voltage_violation_steps": voltage_violations,
        "transformer_violation_steps": transformer_violations,
        "filter_activation_steps": filter_activations,
    }
    env.close()
    return episode_row, session_rows, action_rows


def bootstrap_interval(
    rows: list[dict[str, Any]],
    metric: str,
    rng: np.random.Generator,
    resamples: int,
) -> tuple[float, float]:
    if all(np.isnan(float(row[metric])) for row in rows):
        return float("nan"), float("nan")

    is_a2c = rows[0]["policy"] == "a2c"
    bootstrap_means = np.empty(resamples, dtype=float)
    if is_a2c:
        groups = {
            seed: [row for row in rows if row["training_seed"] == seed]
            for seed in sorted({int(row["training_seed"]) for row in rows})
        }
        seeds = np.asarray(list(groups), dtype=int)
        for replicate in range(resamples):
            sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
            sample = []
            for seed in sampled_seeds:
                group = groups[int(seed)]
                sample_indices = rng.integers(0, len(group), size=len(group))
                sample.extend(float(group[index][metric]) for index in sample_indices)
            bootstrap_means[replicate] = float(np.nanmean(sample))
    else:
        for replicate in range(resamples):
            indices = rng.integers(0, len(rows), size=len(rows))
            bootstrap_means[replicate] = float(
                np.nanmean([float(rows[index][metric]) for index in indices])
            )
    return tuple(np.quantile(bootstrap_means, [0.025, 0.975]).tolist())


def summarize(
    episode_rows: list[dict[str, Any]],
    training_seeds: list[int],
    resamples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    summaries = []
    rng = np.random.default_rng(bootstrap_seed)
    for policy in POLICIES:
        rows = [row for row in episode_rows if row["policy"] == policy]
        row: dict[str, Any] = {
            "policy": policy,
            "mean_return": float(np.mean([item["episode_return"] for item in rows])),
            "std_return": float(np.std([item["episode_return"] for item in rows])),
            "mean_voltage_violations": float(np.mean([item["voltage_violation_steps"] for item in rows])),
            "mean_transformer_violations": float(np.mean([item["transformer_violation_steps"] for item in rows])),
            "mean_filter_activation_steps": float(np.mean([item["filter_activation_steps"] for item in rows])),
            "training_seed_count": len(training_seeds) if policy == "a2c" else 0,
            "scenario_count": len({item["scenario_seed"] for item in rows}),
        }
        for metric, suffix in (
            ("mean_charging_satisfaction", "satisfaction"),
            ("episode_return", "return"),
            ("peak_dispatch_kw", "peak"),
            ("q10_session_satisfaction", "q10_session"),
            ("evs_below_80", "ev_below_80"),
            ("jain_fairness_index", "jain"),
        ):
            values = np.asarray([float(item[metric]) for item in rows], dtype=float)
            finite_values = values[~np.isnan(values)]
            row[f"mean_{suffix}"] = (
                float(np.mean(finite_values)) if finite_values.size else float("nan")
            )
            low, high = bootstrap_interval(rows, metric, rng, resamples)
            row[f"interval_low_{suffix}"] = low
            row[f"interval_high_{suffix}"] = high
        summaries.append(row)
    return summaries


def paired_comparisons(
    episode_rows: list[dict[str, Any]],
    training_seeds: list[int],
    resamples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    rows_by_policy = {
        policy: [row for row in episode_rows if row["policy"] == policy]
        for policy in POLICIES
    }
    baseline_by_policy = {
        policy: {int(row["scenario_seed"]): row for row in rows_by_policy[policy]}
        for policy in POLICIES
        if policy != "a2c"
    }
    a2c_by_seed_scenario = {
        (int(row["training_seed"]), int(row["scenario_seed"])): row
        for row in rows_by_policy["a2c"]
    }
    scenario_seeds = np.asarray(sorted(baseline_by_policy["max_rate"]), dtype=int)
    rng = np.random.default_rng(bootstrap_seed)
    comparisons = []

    for comparison_policy in POLICIES:
        if comparison_policy == "max_rate":
            continue
        for metric in ("mean_charging_satisfaction", "episode_return"):
            bootstrap_values = np.empty(resamples, dtype=float)
            for replicate in range(resamples):
                sampled_scenarios = rng.choice(
                    scenario_seeds, size=len(scenario_seeds), replace=True
                )
                if comparison_policy == "a2c":
                    sampled_training = rng.choice(
                        training_seeds, size=len(training_seeds), replace=True
                    )
                    differences = [
                        float(baseline_by_policy["max_rate"][int(scenario)][metric])
                        - float(a2c_by_seed_scenario[(int(seed), int(scenario))][metric])
                        for seed in sampled_training
                        for scenario in sampled_scenarios
                    ]
                else:
                    differences = [
                        float(baseline_by_policy["max_rate"][int(scenario)][metric])
                        - float(baseline_by_policy[comparison_policy][int(scenario)][metric])
                        for scenario in sampled_scenarios
                    ]
                bootstrap_values[replicate] = float(np.mean(differences))
            point_difference = float(
                np.mean(
                    [
                        float(row[metric])
                        for row in baseline_by_policy["max_rate"].values()
                    ]
                )
                - np.mean([float(row[metric]) for row in rows_by_policy[comparison_policy]])
            )
            low, high = np.quantile(bootstrap_values, [0.025, 0.975])
            comparisons.append(
                {
                    "reference_policy": "max_rate",
                    "comparison_policy": comparison_policy,
                    "metric": metric,
                    "mean_paired_difference": point_difference,
                    "interval_low": float(low),
                    "interval_high": float(high),
                    "interval_method": (
                        "nested training-seed and paired scenario bootstrap"
                        if comparison_policy == "a2c"
                        else "paired scenario bootstrap"
                    ),
                }
            )
    return comparisons


def summarize_training_curve(
    curve_rows: list[dict[str, int | float]],
    resamples: int,
    bootstrap_seed: int,
) -> list[dict[str, float | int]]:
    by_episode: dict[int, dict[int, float]] = {}
    for row in curve_rows:
        episode = int(row["episode"])
        seed = int(row["training_seed"])
        by_episode.setdefault(episode, {})[seed] = float(row["episode_return"])

    rng = np.random.default_rng(bootstrap_seed)
    result = []
    for episode, seed_returns in sorted(by_episode.items()):
        seeds = np.asarray(sorted(seed_returns), dtype=int)
        values = np.asarray([seed_returns[int(seed)] for seed in seeds], dtype=float)
        bootstrap_means = np.empty(resamples, dtype=float)
        for replicate in range(resamples):
            sampled = rng.choice(values, size=len(values), replace=True)
            bootstrap_means[replicate] = float(np.mean(sampled))
        low, high = np.quantile(bootstrap_means, [0.025, 0.975])
        result.append(
            {
                "episode": episode,
                "mean_episode_return": float(np.mean(values)),
                "interval_low_training_seed": float(low),
                "interval_high_training_seed": float(high),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train independent thesis-configured A2C seeds and evaluate shared EV scenarios."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(1042, 1072)))
    parser.add_argument("--timesteps", type=int, default=51_840)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_624)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/ev_charging/multiseed_diagnostic",
    )
    parser.add_argument(
        "--paper-data",
        type=Path,
        default=ROOT / "tex/ev_charging_control/data",
    )
    args = parser.parse_args()
    if len(args.seeds) < 2:
        parser.error("At least two independent training seeds are required.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be unique.")
    if not args.scenario_seeds or len(set(args.scenario_seeds)) != len(args.scenario_seeds):
        parser.error("Scenario seeds must be non-empty and unique.")
    if args.timesteps < 1 or args.bootstrap_resamples < 1:
        parser.error("Timesteps and bootstrap resamples must be positive.")

    output = args.output.resolve()
    paper_data = args.paper_data.resolve()
    output.mkdir(parents=True, exist_ok=True)
    paper_data.mkdir(parents=True, exist_ok=True)

    curve_rows: list[dict[str, int | float]] = []
    models: dict[int, A2C] = {}
    for seed in args.seeds:
        model, seed_curve = train_model(seed, output, args.timesteps)
        models[seed] = model
        curve_rows.extend(seed_curve)

    episode_rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    for policy in POLICIES:
        seeds_for_policy: list[int | None] = args.seeds if policy == "a2c" else [None]
        for training_seed in seeds_for_policy:
            model = models[int(training_seed)] if training_seed is not None else None
            for scenario_seed in args.scenario_seeds:
                episode, sessions, actions = evaluate_episode(
                    policy, scenario_seed, training_seed, model
                )
                episode_rows.append(episode)
                session_rows.extend(sessions)
                action_rows.extend(actions)

    summaries = summarize(
        episode_rows, args.seeds, args.bootstrap_resamples, args.bootstrap_seed
    )
    comparisons = paired_comparisons(
        episode_rows, args.seeds, args.bootstrap_resamples, args.bootstrap_seed + 1
    )
    curve_summary = summarize_training_curve(
        curve_rows, args.bootstrap_resamples, args.bootstrap_seed + 2
    )
    datasets = {
        "training_episode_returns.csv": curve_rows,
        "training_curve_summary.csv": curve_summary,
        "policy_episode_metrics.csv": episode_rows,
        "ev_session_metrics.csv": session_rows,
        "a2c_action_samples.csv": action_rows,
        "policy_summary.csv": summaries,
        "paired_comparisons.csv": comparisons,
    }
    for filename, rows in datasets.items():
        write_rows(output / filename, rows)
        write_rows(paper_data / filename, rows)

    metadata = {
        "training_seeds": args.seeds,
        "evaluation_scenario_seeds": args.scenario_seeds,
        "timesteps_per_training_seed": args.timesteps,
        "bootstrap_resamples": args.bootstrap_resamples,
        "bootstrap_seed": args.bootstrap_seed,
        "policy": "Stable-Baselines3 A2C MlpPolicy",
        "policy_architecture": {"pi": [64, 32], "vf": [64, 32], "activation": "ReLU"},
        "hyperparameters": {
            "learning_rate": 0.001,
            "gamma": 0.95,
            "n_steps": 288,
            "gae_lambda": 1.0,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "device": "cpu",
        },
        "software": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "stable_baselines3": version("stable-baselines3"),
            "torch": version("torch"),
            "gymnasium": version("gymnasium"),
        },
        "model_checkpoints": [f"models/a2c_seed_{seed}.zip" for seed in args.seeds],
        "model_weights_in_paper_archive": False,
        "network_representation": "Scalar analytical voltage/loading proxies; no feeder power flow.",
    }
    metadata_path = output / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Seed sweep outputs and checkpoints written to {output}")
    print(f"Paper data tables written to {paper_data}")


if __name__ == "__main__":
    main()
