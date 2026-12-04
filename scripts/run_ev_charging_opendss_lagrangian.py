from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch
from stable_baselines3 import PPO

from run_ev_charging_opendss_ablations import ROOT, write_rows
from run_ev_charging_opendss_ppo_comparison import validate_checkpoint
from run_ev_charging_opendss_thermal import evaluate_episode
from safe_grid_rl.ev_charging_lagrangian import IncrementalConstraintPenalty
from safe_grid_rl.ev_charging_opendss import OpenDSSChargingEnvironment


LINE_LIMIT = 700.0
INITIAL_MULTIPLIER = 100.0
DUAL_RATE = 0.05
COST_LIMIT = 0.0
MAXIMUM_MULTIPLIER = 1000.0


def input_hashes() -> dict[str, str]:
    files = [
        Path(__file__),
        ROOT / "safe_grid_rl/ev_charging_lagrangian.py",
        ROOT / "safe_grid_rl/ev_charging_opendss.py",
        *[
            ROOT / "feeder/123Bus" / filename
            for filename in (
                "IEEE123Master.dss", "IEEELineCodes.DSS", "IEEE123Regulators.DSS",
                "IEEE123Loads.DSS", "LoadShape1.CSV", "LoadShape2.CSV",
                "LoadShape3.CSV", "pv_profile_60min.csv",
            )
        ],
    ]
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def train_model(
    seed: int,
    timesteps: int,
    adaptive: bool,
    output: Path,
    hashes: dict[str, str],
    software: dict[str, str],
) -> PPO:
    method = "lagrangian_ppo" if adaptive else "fixed_penalty_ppo"
    path = output / "models" / method / f"seed_{seed}.zip"
    record_path = output / "models" / method / f"seed_{seed}.json"
    history_path = output / "training_curves" / method / f"seed_{seed}.csv"
    configuration = {
        "method": method,
        "seed": seed,
        "timesteps": timesteps,
        "line_limit_amperes": LINE_LIMIT,
        "initial_multiplier": INITIAL_MULTIPLIER,
        "dual_rate": DUAL_RATE if adaptive else 0.0,
        "cost_limit_per_episode": COST_LIMIT,
        "maximum_multiplier": MAXIMUM_MULTIPLIER,
        "training_filter_enabled": False,
        "input_sha256": hashes,
        "software": software,
    }
    if path.exists() or record_path.exists() or history_path.exists():
        if not path.is_file() or not record_path.is_file() or not history_path.is_file():
            raise RuntimeError(f"Incomplete cached training output for {method} seed {seed}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("configuration") != configuration or record.get("checkpoint_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Cached checkpoint provenance mismatch for {method} seed {seed}")
        model = PPO.load(path, device="cpu")
        if model.seed != seed or model.num_timesteps != timesteps:
            raise ValueError(f"Cached checkpoint seed or training budget mismatch: {path}")
        return model

    env = OpenDSSChargingEnvironment(
        ev_count=10, seed=seed, pv_nameplate_kw=20.4,
        arrival_pattern="evening_cluster", filter_enabled=False,
        line_thermal_limit_amperes=LINE_LIMIT,
    )
    wrapped = IncrementalConstraintPenalty(
        env, initial_multiplier=INITIAL_MULTIPLIER,
        dual_rate=DUAL_RATE if adaptive else 0.0, cost_limit=COST_LIMIT,
        maximum_multiplier=MAXIMUM_MULTIPLIER,
    )
    model = PPO(
        "MlpPolicy", wrapped, learning_rate=0.0003, n_steps=24,
        batch_size=24, n_epochs=4, gamma=0.95, gae_lambda=0.95, clip_range=0.2,
        policy_kwargs={"net_arch": {"pi": [64, 32], "vf": [64, 32]}, "activation_fn": torch.nn.ReLU},
        seed=seed, device="cpu", verbose=0,
    )
    print(f"Training {method}, seed {seed}, {timesteps} steps", flush=True)
    model.learn(total_timesteps=timesteps, progress_bar=False)
    if model.num_timesteps != timesteps or len(wrapped.history) != timesteps // 24:
        raise RuntimeError(f"Incomplete training for {method} seed {seed}")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    write_rows(history_path, wrapped.history)
    record_path.write_text(json.dumps({
        "configuration": configuration,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")
    wrapped.close()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=51_840)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=list(range(42, 47)))
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(2000, 2050)))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ev_charging/opendss_lagrangian")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if args.timesteps < 24 or args.timesteps % 24:
        parser.error("--timesteps must be a positive multiple of 24")
    if (
        not args.training_seeds or len(set(args.training_seeds)) != len(args.training_seeds)
        or not set(args.training_seeds).issubset(set(range(42, 47)))
    ):
        parser.error("Training seeds must be unique members of 42--46 with legacy PPO checkpoints")
    if not args.scenario_seeds or len(set(args.scenario_seeds)) != len(args.scenario_seeds):
        parser.error("Provide unique scenario seeds")

    torch.set_num_threads(1)
    hashes = input_hashes()
    software = {
        "python": platform.python_version(),
        "stable_baselines3": version("stable-baselines3"),
        "torch": version("torch"),
        "opendssdirect.py": version("opendssdirect.py"),
    }
    if args.train_only:
        for seed in args.training_seeds:
            for adaptive in (False, True):
                train_model(seed, args.timesteps, adaptive, args.output, hashes, software)
        print(f"Line-aware PPO checkpoints written to {args.output}")
        return
    rows = []
    model_hashes = {}
    for seed in args.training_seeds:
        legacy_path = ROOT / "artifacts/ev_charging/opendss_ppo_comparison/models/ppo" / f"seed_{seed}.zip"
        legacy = PPO.load(legacy_path, device="cpu")
        validate_checkpoint(legacy, seed, "PPO")
        models = [("legacy_ppo", legacy)]
        for adaptive in (False, True):
            name = "lagrangian_ppo" if adaptive else "fixed_penalty_ppo"
            models.append((name, train_model(seed, args.timesteps, adaptive, args.output, hashes, software)))
        for name, model in models:
            path = legacy_path if name == "legacy_ppo" else args.output / "models" / name / f"seed_{seed}.zip"
            model_hashes[f"{name}/{seed}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"Evaluating {name}, seed {seed}", flush=True)
            for scenario in args.scenario_seeds:
                for filtered in (False, True):
                    result, _ = evaluate_episode(model, scenario, LINE_LIMIT, filtered)
                    result["method"] = name
                    result["training_seed"] = seed
                    rows.append(result)
    write_rows(args.output / "episode_metrics.csv", rows)
    metadata = {
        "training_seeds": args.training_seeds,
        "scenario_seeds": args.scenario_seeds,
        "new_model_training_timesteps": args.timesteps,
        "line_limit_amperes": LINE_LIMIT,
        "line_limit_provenance": "Hypothetical uniform threshold, not verified conductor or switch ampacity.",
        "training_filter_enabled": False,
        "cost": "max(0, post-dispatch constraint score minus no-EV baseline score), summed per episode",
        "reward": "unpenalized service/tariff/reactive reward minus multiplier times incremental constraint cost",
        "dual_update": "lambda <- clip(lambda + dual_rate * (episode_cost - cost_limit), 0, maximum_multiplier) after each episode",
        "initial_multiplier": INITIAL_MULTIPLIER,
        "dual_rate": DUAL_RATE,
        "cost_limit_per_episode": COST_LIMIT,
        "maximum_multiplier": MAXIMUM_MULTIPLIER,
        "comparison": "Fixed and adaptive penalties use identical training settings and no filter. Legacy PPO was trained with a voltage/transformer filter and no line-current limits.",
        "checkpoint_sha256": model_hashes,
        "input_sha256": hashes,
        "software": software,
    }
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Line-aware PPO comparison written to {args.output}")


if __name__ == "__main__":
    main()
