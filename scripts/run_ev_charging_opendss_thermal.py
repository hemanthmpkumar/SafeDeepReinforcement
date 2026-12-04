from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from run_ev_charging_opendss_ablations import ROOT, write_rows
from run_ev_charging_opendss_ppo_comparison import validate_checkpoint
from safe_grid_rl.ev_charging_opendss import OpenDSSChargingEnvironment


def evaluate_episode(
    model: PPO | None, scenario: int, limit: float, filtered: bool
) -> tuple[dict[str, float | int | str | bool], Counter[str]]:
    env = OpenDSSChargingEnvironment(
        ev_count=10, seed=scenario, pv_nameplate_kw=20.4,
        arrival_pattern="evening_cluster", filter_enabled=filtered,
        line_thermal_limit_amperes=limit,
    )
    observation, _ = env.reset(seed=scenario)
    requested_unsafe = baseline_unsafe = post_unsafe = 0
    unsafe_with_safe_baseline = unsafe_with_unsafe_baseline = 0
    safe_baseline_unsafe_request = 0
    filter_steps = line_baseline = line_post = 0
    baseline_score = post_score = 0.0
    incremental_constraint_cost = 0.0
    worst_lines: Counter[str] = Counter()
    for _ in range(env.episode_steps):
        if model is None:
            action = np.concatenate([env.connected.astype(float), np.zeros(env.ev_count)])
        else:
            action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, info = env.step(action)
        baseline_safe = bool(info["baseline_constraint_safe"])
        request_safe = bool(info["requested_constraint_safe"])
        result_safe = bool(info["filter_constraint_safe"])
        requested_unsafe += int(not request_safe)
        baseline_unsafe += int(not baseline_safe)
        post_unsafe += int(not result_safe)
        safe_baseline_unsafe_request += int(baseline_safe and not request_safe)
        unsafe_with_safe_baseline += int(baseline_safe and not result_safe)
        unsafe_with_unsafe_baseline += int(not baseline_safe and not result_safe)
        filter_steps += int(info["filter_activated"])
        line_baseline += int(info["baseline_line_violation_count"] > 0)
        line_post += int(info["line_violation_count"] > 0)
        baseline_score += float(info["baseline_constraint_violation_score"])
        post_score += float(info["constraint_violation_score"])
        incremental_constraint_cost += float(info["incremental_constraint_violation_score"])
        if int(info["line_violation_count"]) > 0:
            worst_lines[env._line_names[int(info["maximum_line_current_index"])]] += 1
        if terminated or truncated:
            break
    result = {
        "scenario_seed": scenario,
        "profile_day_index": env.profile_day_index,
        "line_limit_amperes": limit,
        "filter_enabled": filtered,
        "requested_unsafe_steps": requested_unsafe,
        "baseline_unsafe_steps": baseline_unsafe,
        "post_filter_unsafe_steps": post_unsafe,
        "safe_baseline_unsafe_request_steps": safe_baseline_unsafe_request,
        "unsafe_with_safe_baseline_steps": unsafe_with_safe_baseline,
        "unsafe_with_unsafe_baseline_steps": unsafe_with_unsafe_baseline,
        "baseline_line_unsafe_steps": line_baseline,
        "post_line_unsafe_steps": line_post,
        "filter_activation_steps": filter_steps,
        "baseline_score": baseline_score,
        "post_score": post_score,
        "incremental_constraint_cost": incremental_constraint_cost,
        "mean_charging_satisfaction": float(np.mean(env._satisfaction())),
    }
    env.close()
    return result, worst_lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(2000, 2050)))
    parser.add_argument("--limits", type=float, nargs="+", default=[600.0, 700.0, 800.0])
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ev_charging/opendss_thermal")
    args = parser.parse_args()
    if not args.scenario_seeds or len(set(args.scenario_seeds)) != len(args.scenario_seeds):
        parser.error("Provide unique scenario seeds")
    if not args.limits or len(set(args.limits)) != len(args.limits) or any(
        not np.isfinite(limit) or limit <= 0 for limit in args.limits
    ):
        parser.error("Provide unique positive finite line-current limits")
    torch.set_num_threads(1)
    rows = []
    line_counts: Counter[tuple[float, str, bool, str]] = Counter()
    model_hashes = {}
    models = {}
    if 700.0 in args.limits:
        for seed in range(42, 47):
            path = ROOT / "artifacts/ev_charging/opendss_ppo_comparison/models/ppo" / f"seed_{seed}.zip"
            models[seed] = PPO.load(path, device="cpu")
            validate_checkpoint(models[seed], seed, "PPO")
            model_hashes[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()

    for limit in args.limits:
        methods = [("maximum_charge", -1, None)]
        if limit == 700.0:
            methods.extend(("PPO", seed, model) for seed, model in models.items())
        for method, seed, model in methods:
            print(f"Evaluating {method} seed {seed}, assumed {limit:g} A", flush=True)
            for scenario in args.scenario_seeds:
                for filtered in (False, True):
                    result, worst_lines = evaluate_episode(model, scenario, limit, filtered)
                    result["method"] = method
                    result["training_seed"] = seed
                    rows.append(result)
                    for line, count in worst_lines.items():
                        line_counts[(limit, method, filtered, line)] += count
    write_rows(args.output / "episode_metrics.csv", rows)
    line_rows = [
        {"line_limit_amperes": limit, "method": method, "filter_enabled": filtered,
         "line": line, "hours_as_worst_overloaded_line": count}
        for (limit, method, filtered, line), count in sorted(line_counts.items())
    ]
    if line_rows:
        write_rows(args.output / "worst_lines.csv", line_rows)
    metadata = {
        "scenario_seeds": args.scenario_seeds,
        "line_limits_amperes": args.limits,
        "line_limits_provenance": "Hypothetical uniform thresholds, not verified conductor or switch ratings.",
        "line_measurement": "Maximum phase-current magnitude across both terminals of each enabled OpenDSS line, including switches.",
        "line_score": "100 times the sum over lines of positive current/rating excess; added to the existing voltage and transformer score.",
        "methods": "Maximum charge at all thresholds; five previously trained PPO checkpoints at 700 A.",
        "ppo_training": "Trained with voltage/transformer filter, without line-current limits; no-filter evaluation is an intervention, not unconstrained PPO training.",
        "checkpoint_sha256": model_hashes,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Thermal sensitivity results written to {args.output}")


if __name__ == "__main__":
    main()
