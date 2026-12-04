from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import A2C

from run_ev_charging_opendss_ablations import (
    ABLATIONS,
    ROOT,
    evaluate_model,
    write_rows,
)


def main() -> None:
    source = ROOT / "artifacts" / "ev_charging" / "opendss_ablations"
    output = ROOT / "artifacts" / "ev_charging" / "opendss_reward_evaluation"
    training_seeds = [42, 43, 44]
    scenario_seeds = list(range(2000, 2050))
    arms = ABLATIONS
    rows = []
    model_hashes = {}
    for arm in arms:
        for seed in training_seeds:
            path = source / "models" / arm.name / f"seed_{seed}.zip"
            model_hashes[f"{arm.name}/{seed}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            model = A2C.load(path, device="cpu")
            for scenario in scenario_seeds:
                rows.append(
                    evaluate_model(
                        model,
                        arm,
                        seed,
                        scenario,
                        ev_count=10,
                        pv_nameplate_kw=20.4,
                    )
                )

    lookup = {
        (row["ablation"], row["training_seed"], row["scenario_seed"]): row
        for row in rows
    }
    summary = []
    for seed in training_seeds:
        baseline = np.array([
            lookup[("baseline", seed, scenario)]["mean_charging_satisfaction"]
            for scenario in scenario_seeds
        ])
        dense = np.array([
            lookup[("dense_service_reward", seed, scenario)]["mean_charging_satisfaction"]
            for scenario in scenario_seeds
        ])
        summary.append({
            "training_seed": seed,
            "scenario_count": len(scenario_seeds),
            "baseline_mean_satisfaction": float(np.mean(baseline)),
            "dense_mean_satisfaction": float(np.mean(dense)),
            "dense_minus_baseline": float(np.mean(dense - baseline)),
        })

    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "episode_metrics.csv", rows)
    write_rows(output / "seed_summary.csv", summary)
    metadata = {
        "training_seeds": training_seeds,
        "scenario_seeds": scenario_seeds,
        "profile_day_indices": sorted({int(row["profile_day_index"]) for row in rows}),
        "evaluation": "Deterministic evaluation of all six existing ablation arms on additional seeded scenarios.",
        "limitations": "Three training seeds; synthetic sessions; profile days may overlap training.",
        "checkpoint_sha256": model_hashes,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Additional reward evaluations written to {output}")


if __name__ == "__main__":
    main()
