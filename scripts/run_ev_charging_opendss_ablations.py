from __future__ import annotations

import argparse
import csv
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import A2C
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback

from safe_grid_rl.ev_charging_opendss import OpenDSSChargingEnvironment


ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    "mean_charging_satisfaction",
    "episode_return",
    "filter_activation_steps",
    "post_filter_violation_steps",
    "import_cost_usd",
    "export_revenue_usd",
    "export_energy_kwh",
    "reactive_energy_kvarh",
)


@dataclass(frozen=True)
class Ablation:
    name: str
    gamma: float = 0.95
    reward_timing: str = "delayed"
    reward_scale: float = 1.0
    network_widths: tuple[int, ...] = (64, 32)
    training_timesteps: int = 2400


ABLATIONS = (
    Ablation("baseline", training_timesteps=51_840),
    Ablation("lower_discount", gamma=0.80, training_timesteps=51_840),
    Ablation(
        "dense_service_reward",
        reward_timing="dense",
        training_timesteps=51_840,
    ),
    Ablation(
        "reward_scale_0_1",
        reward_scale=0.1,
        training_timesteps=51_840,
    ),
    Ablation("short_training", training_timesteps=12_960),
    Ablation(
        "narrow_network",
        network_widths=(32,),
        training_timesteps=51_840,
    ),
)


class EpisodeReturnCallback(BaseCallback):
    def __init__(self, arm: str, seed: int) -> None:
        super().__init__()
        self.arm = arm
        self.seed = seed
        self.episode_return = 0.0
        self.rows: list[dict[str, int | float | str]] = []

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals["rewards"], dtype=float).reshape(-1)
        dones = np.asarray(self.locals["dones"], dtype=bool).reshape(-1)
        for reward, done in zip(rewards, dones):
            self.episode_return += float(reward)
            if done:
                self.rows.append(
                    {
                        "ablation": self.arm,
                        "training_seed": self.seed,
                        "episode": len(self.rows) + 1,
                        "timesteps": int(self.num_timesteps),
                        "episode_return": self.episode_return,
                    }
                )
                self.episode_return = 0.0
        return True


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_model(
    ablation: Ablation,
    seed: int,
    output: Path,
    *,
    ev_count: int,
    pv_nameplate_kw: float,
) -> tuple[A2C, list[dict[str, int | float | str]]]:
    env = OpenDSSChargingEnvironment(
        ev_count=ev_count,
        seed=seed,
        pv_nameplate_kw=pv_nameplate_kw,
        arrival_pattern="evening_cluster",
        reward_timing=ablation.reward_timing,
        reward_scale=ablation.reward_scale,
    )
    model = A2C(
        "MlpPolicy",
        env,
        learning_rate=0.001,
        n_steps=env.episode_steps,
        gamma=ablation.gamma,
        gae_lambda=1.0,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        rms_prop_eps=1e-5,
        use_rms_prop=True,
        normalize_advantage=False,
        policy_kwargs={
            "net_arch": {"pi": list(ablation.network_widths), "vf": list(ablation.network_widths)},
            "activation_fn": torch.nn.ReLU,
        },
        seed=seed,
        verbose=0,
        device="cpu",
    )
    callback = EpisodeReturnCallback(ablation.name, seed)
    model.learn(
        total_timesteps=ablation.training_timesteps,
        callback=callback,
        progress_bar=False,
    )
    model_path = output / "models" / ablation.name / f"seed_{seed}"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    env.close()
    return model, callback.rows


def evaluate_model(
    model: BaseAlgorithm,
    ablation: Ablation,
    training_seed: int,
    scenario_seed: int,
    *,
    ev_count: int,
    pv_nameplate_kw: float,
    arrival_pattern: str = "evening_cluster",
) -> dict[str, Any]:
    env = OpenDSSChargingEnvironment(
        ev_count=ev_count,
        seed=scenario_seed,
        pv_nameplate_kw=pv_nameplate_kw,
        arrival_pattern=arrival_pattern,
        reward_timing=ablation.reward_timing,
        reward_scale=ablation.reward_scale,
    )
    observation, _ = env.reset(seed=scenario_seed)
    episode_return = 0.0
    filter_activations = 0
    requested_unsafe_steps = 0
    post_filter_violations = 0
    import_cost = 0.0
    export_revenue = 0.0
    export_energy = 0.0
    reactive_energy = 0.0
    for _ in range(env.episode_steps):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)
        filter_activations += int(info["filter_activated"])
        requested_unsafe_steps += int(not info["requested_constraint_safe"])
        post_filter_violations += int(
            info["voltage_violation_count"] > 0 or info["transformer_violation"] > 0
        )
        import_cost += float(info["import_cost_usd"])
        export_revenue += float(info["export_revenue_usd"])
        export_energy += float(info["export_energy_kwh"])
        reactive_energy += float(info["reactive_energy_kvarh"])
        if terminated or truncated:
            break

    satisfaction = env._satisfaction()
    squared_sum = float(np.sum(satisfaction**2))
    result = {
        "ablation": ablation.name,
        "training_seed": training_seed,
        "scenario_seed": scenario_seed,
        "profile_day_index": env.profile_day_index,
        "mean_charging_satisfaction": float(np.mean(satisfaction)),
        "q10_session_satisfaction": float(np.quantile(satisfaction, 0.1)),
        "episode_return": episode_return,
        "jain_fairness_index": float(np.sum(satisfaction) ** 2 / (ev_count * squared_sum))
        if squared_sum > 0
        else float("nan"),
        "filter_activation_steps": filter_activations,
        "requested_unsafe_steps": requested_unsafe_steps,
        "post_filter_violation_steps": post_filter_violations,
        "import_cost_usd": import_cost,
        "export_revenue_usd": export_revenue,
        "export_energy_kwh": export_energy,
        "reactive_energy_kvarh": reactive_energy,
    }
    env.close()
    return result


def summarize(
    episode_rows: list[dict[str, Any]],
    seeds: list[int],
    scenario_seeds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries = []
    for ablation in ABLATIONS:
        rows = [row for row in episode_rows if row["ablation"] == ablation.name]
        summary: dict[str, Any] = {
            "ablation": ablation.name,
            "training_seed_count": len(seeds),
            "scenario_count": len(scenario_seeds),
            "training_timesteps": ablation.training_timesteps,
            "gamma": ablation.gamma,
            "reward_timing": ablation.reward_timing,
            "reward_scale": ablation.reward_scale,
            "network_widths": json.dumps(ablation.network_widths),
        }
        for metric in METRICS:
            values = np.asarray([float(row[metric]) for row in rows], dtype=float)
            summary[f"mean_{metric}"] = float(np.nanmean(values))
            summary[f"std_{metric}"] = float(np.nanstd(values, ddof=1))
        summaries.append(summary)

    grouped = {
        (str(row["ablation"]), int(row["training_seed"]), int(row["scenario_seed"])): row
        for row in episode_rows
    }
    rng = np.random.default_rng(20260624)
    paired_rows = []
    for ablation in ABLATIONS:
        if ablation.name == "baseline":
            continue
        for metric in METRICS:
            differences = np.asarray(
                [
                    [
                        float(grouped[(ablation.name, seed, scenario)][metric])
                        - float(grouped[("baseline", seed, scenario)][metric])
                        for scenario in scenario_seeds
                    ]
                    for seed in seeds
                ],
                dtype=float,
            )
            estimates = np.empty(10_000, dtype=float)
            for index in range(estimates.size):
                sampled_seeds = rng.integers(0, len(seeds), size=len(seeds))
                sampled_scenarios = rng.integers(
                    0, len(scenario_seeds), size=len(scenario_seeds)
                )
                estimates[index] = float(
                    np.mean(differences[np.ix_(sampled_seeds, sampled_scenarios)])
                )
            low, high = np.quantile(estimates, [0.025, 0.975])
            paired_rows.append(
                {
                    "ablation": ablation.name,
                    "reference": "baseline",
                    "metric": metric,
                    "mean_paired_difference": float(np.mean(differences)),
                    "interval_low_seed_scenario_bootstrap": float(low),
                    "interval_high_seed_scenario_bootstrap": float(high),
                    "training_seed_count": len(seeds),
                    "scenario_count": len(scenario_seeds),
                }
            )
    return summaries, paired_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run controlled A2C ablations on the OpenDSS IEEE 123-bus EV environment."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=[1042, 1043, 1044, 1045, 1046])
    parser.add_argument("--ev-count", type=int, default=10)
    parser.add_argument("--pv-nameplate-kw", type=float, default=20.4)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/ev_charging/opendss_ablations",
    )
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide at least two unique A2C training seeds.")
    if not args.scenario_seeds or len(set(args.scenario_seeds)) != len(args.scenario_seeds):
        parser.error("Provide non-empty, unique evaluation scenario seeds.")
    if args.ev_count < 1 or args.pv_nameplate_kw < 0:
        parser.error("EV count must be positive and PV nameplate must be non-negative.")

    output = args.output.resolve()
    (output / "models").mkdir(parents=True, exist_ok=True)
    episode_rows: list[dict[str, Any]] = []
    learning_curve_rows: list[dict[str, Any]] = []
    for ablation in ABLATIONS:
        for seed in args.seeds:
            model, curve = train_model(
                ablation,
                seed,
                output,
                ev_count=args.ev_count,
                pv_nameplate_kw=args.pv_nameplate_kw,
            )
            learning_curve_rows.extend(curve)
            for scenario_seed in args.scenario_seeds:
                episode_rows.append(
                    evaluate_model(
                        model,
                        ablation,
                        seed,
                        scenario_seed,
                        ev_count=args.ev_count,
                        pv_nameplate_kw=args.pv_nameplate_kw,
                    )
                )
            del model

    summaries, paired_rows = summarize(episode_rows, args.seeds, args.scenario_seeds)
    write_rows(output / "ablation_episode_metrics.csv", episode_rows)
    write_rows(output / "ablation_training_returns.csv", learning_curve_rows)
    write_rows(output / "ablation_summary.csv", summaries)
    write_rows(output / "ablation_paired_differences.csv", paired_rows)
    metadata = {
        "environment": "OpenDSSDirect IEEE 123-bus feeder",
        "ev_count": args.ev_count,
        "arrival_pattern": "evening_cluster",
        "pv_nameplate_kw": args.pv_nameplate_kw,
        "filter_enabled": True,
        "training_seeds": args.seeds,
        "evaluation_scenario_seeds": args.scenario_seeds,
        "evaluation_design": "Each trained model is evaluated on the same independently seeded scenarios.",
        "action_layout": "first N active-power fractions, followed by N reactive-power fractions",
        "constraints": {
            "voltage_limits_pu": [0.95, 1.05],
            "transformer_rating_kva": 5000,
            "transformer_limit_pu": 1.0,
            "filter_iterations": 14,
        },
        "tariffs": {
            "import_usd_per_kwh": [0.11] * 6 + [0.18] * 9 + [0.32] * 5 + [0.18] * 2 + [0.13] * 2,
            "export_usd_per_kwh": [0.05] * 24,
            "tariff_cost_weight": 0.25,
        },
        "paired_bootstrap": {
            "method": "two-way percentile bootstrap over training seeds and shared scenarios",
            "resamples": 10000,
            "seed": 20260624,
        },
        "a2c_common": {
            "learning_rate": 0.001,
            "n_steps": 24,
            "gae_lambda": 1.0,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "rms_prop_eps": 1e-5,
            "use_rms_prop": True,
            "normalize_advantage": False,
            "activation": "ReLU",
            "device": "cpu",
        },
        "ablations": [asdict(ablation) for ablation in ABLATIONS],
        "software": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "stable_baselines3": version("stable-baselines3"),
            "torch": version("torch"),
            "gymnasium": version("gymnasium"),
            "opendssdirect.py": version("opendssdirect.py"),
        },
        "checkpoint_glob": "models/<ablation>/seed_<training_seed>.zip",
        "limitations": [
            "Ablation outcomes are specific to this synthetic-session OpenDSS benchmark.",
            "The small seed and scenario counts support diagnostic comparisons, not broad generalization claims.",
        ],
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"OpenDSS A2C ablation outputs written to {output}")


if __name__ == "__main__":
    main()
