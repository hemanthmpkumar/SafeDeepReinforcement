from __future__ import annotations

import csv
import hashlib
import json

import torch
from stable_baselines3 import A2C

from run_ev_charging_opendss_ablations import (
    ABLATIONS,
    ROOT,
    evaluate_model,
    summarize,
    train_model,
    write_rows,
)


def main() -> None:
    torch.set_num_threads(1)
    original = ROOT / "artifacts" / "ev_charging" / "opendss_ablations"
    comparison = ROOT / "artifacts" / "ev_charging" / "opendss_ppo_comparison"
    output = ROOT / "artifacts" / "ev_charging" / "opendss_extended_ablations"
    seeds = [42, 43, 44, 45, 46]
    scenarios = list(range(2000, 2050))
    with (original / "ablation_training_returns.csv").open(newline="", encoding="utf-8") as file:
        training_rows = list(csv.DictReader(file))
    rows = []
    model_hashes = {}
    for arm in ABLATIONS:
        for seed in seeds:
            if seed <= 44:
                path = original / "models" / arm.name / f"seed_{seed}.zip"
            elif arm.name == "baseline":
                path = comparison / "models" / "baseline" / f"seed_{seed}.zip"
            else:
                path = output / "models" / arm.name / f"seed_{seed}.zip"
                curve_path = output / "training_curves" / arm.name / f"seed_{seed}.csv"
                if not path.exists():
                    print(f"Training {arm.name}, seed {seed}", flush=True)
                    model, curve = train_model(arm, seed, output, ev_count=10, pv_nameplate_kw=20.4)
                    write_rows(curve_path, curve)
                    del model
                if not curve_path.is_file():
                    raise FileNotFoundError(f"Training curve missing for cached checkpoint: {curve_path}")
                with curve_path.open(newline="", encoding="utf-8") as file:
                    training_rows.extend(csv.DictReader(file))
            model = A2C.load(path, device="cpu")
            if (
                model.seed != seed or model.num_timesteps != arm.training_timesteps
                or model.gamma != arm.gamma or model.action_space.shape != (20,)
                or model.observation_space.shape != (88,)
            ):
                raise ValueError(f"Checkpoint does not match declared ablation: {path}")
            model_hashes[f"{arm.name}/{seed}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            for scenario in scenarios:
                rows.append(evaluate_model(model, arm, seed, scenario, ev_count=10, pv_nameplate_kw=20.4))
            del model
    summaries, paired = summarize(rows, seeds, scenarios)
    write_rows(output / "episode_metrics.csv", rows)
    write_rows(output / "summary.csv", summaries)
    write_rows(output / "paired_differences.csv", paired)
    # Baseline training curves for seeds 45 and 46 were not retained.
    write_rows(output / "training_returns.csv", training_rows)
    metadata = {
        "training_seeds": seeds,
        "scenario_seeds": scenarios,
        "training_timesteps": {arm.name: arm.training_timesteps for arm in ABLATIONS},
        "evaluation": "Deterministic evaluation on shared synthetic evening-clustered scenarios; profile days may overlap training.",
        "training_curves": "Seeds 42-44 for all arms, plus seeds 45-46 for non-baseline arms.",
        "paired_bootstrap": {"resamples": 10000, "seed": 20260624, "method": "two-way percentile bootstrap of training-seed labels and shared scenarios"},
        "checkpoint_sha256": model_hashes,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Extended ablations written to {output}")


if __name__ == "__main__":
    main()
