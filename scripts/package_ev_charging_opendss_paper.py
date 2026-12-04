from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "tex" / "ev_charging_opendss"
PAPER_DATA = PAPER / "data"
PAPER_FIGURES = PAPER / "figures"
STRESS_SOURCE = ROOT / "artifacts" / "ev_charging" / "opendss_stress"
ABLATION_SOURCE = ROOT / "artifacts" / "ev_charging" / "opendss_ablations"
REWARD_EVAL_SOURCE = ROOT / "artifacts" / "ev_charging" / "opendss_reward_evaluation"
PPO_SOURCE = ROOT / "artifacts" / "ev_charging" / "opendss_ppo_comparison"
EXTENDED_SOURCE = ROOT / "artifacts" / "ev_charging" / "opendss_extended_ablations"
THERMAL_SOURCE = ROOT / "artifacts" / "ev_charging" / "opendss_thermal"
LAGRANGIAN_SOURCE = ROOT / "artifacts" / "ev_charging" / "opendss_lagrangian"
PROFILE_DIR = ROOT / "feeder" / "123Bus"

STRESS_CASE_LABELS = {
    "normal_uniform_10ev": "Uniform arrivals, 10 EVs",
    "normal_clustered_10ev": "Evening cluster, 10 EVs",
    "clustered_20ev": "Evening cluster, 20 EVs",
    "clustered_30ev": "Evening cluster, 30 EVs",
    "clustered_40ev": "Evening cluster, 40 EVs",
    "clustered_20ev_tight_headroom": "Tight headroom, 20 EVs",
}
ABLATION_LABELS = {
    "baseline": "Baseline",
    "lower_discount": "Lower discount",
    "dense_service_reward": "Dense reward",
    "reward_scale_0_1": "Reward scale 0.1",
    "short_training": "Short training",
    "narrow_network": "Narrow network",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_tex(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_inputs_and_results() -> None:
    PAPER_DATA.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    for source_dir, filenames in (
        (
            STRESS_SOURCE,
            ("stress_episode_metrics.csv", "stress_summary.csv", "run_metadata.json"),
        ),
        (
            ABLATION_SOURCE,
            (
                "ablation_episode_metrics.csv",
                "ablation_training_returns.csv",
                "ablation_summary.csv",
                "ablation_paired_differences.csv",
                "run_metadata.json",
            ),
        ),
        (
            REWARD_EVAL_SOURCE,
            ("episode_metrics.csv", "seed_summary.csv", "run_metadata.json"),
        ),
        (
            PPO_SOURCE,
            ("episode_metrics.csv", "seed_summary.csv", "run_metadata.json"),
        ),
        (
            EXTENDED_SOURCE,
            ("episode_metrics.csv", "summary.csv", "paired_differences.csv", "training_returns.csv", "run_metadata.json"),
        ),
        (
            THERMAL_SOURCE,
            ("episode_metrics.csv", "worst_lines.csv", "run_metadata.json"),
        ),
        (
            LAGRANGIAN_SOURCE,
            ("episode_metrics.csv", "run_metadata.json"),
        ),
    ):
        for filename in filenames:
            source = source_dir / filename
            if not source.is_file():
                raise FileNotFoundError(f"Experiment output is missing: {source}")
            destination = PAPER_DATA / f"{source_dir.name}_{filename}"
            if source_dir == ABLATION_SOURCE and filename == "run_metadata.json":
                metadata = json.loads(source.read_text(encoding="utf-8"))
                expected_layout = (
                    "first N active-power fractions, followed by N reactive-power fractions"
                )
                if metadata.get("action_layout") != expected_layout:
                    raise ValueError("A2C metadata does not document the corrected P/Q action layout.")
                metadata["a2c_common"].update(
                    {
                        "gae_lambda": 1.0,
                        "ent_coef": 0.0,
                        "vf_coef": 0.5,
                        "max_grad_norm": 0.5,
                        "rms_prop_eps": 1e-5,
                        "use_rms_prop": True,
                        "normalize_advantage": False,
                    }
                )
                metadata["paired_bootstrap"] = {
                    "method": "two-way percentile bootstrap over training seeds and shared scenarios",
                    "resamples": 10000,
                    "seed": 20260624,
                }
                metadata.setdefault(
                    "constraints",
                    {
                        "voltage_limits_pu": [0.95, 1.05],
                        "transformer_rating_kva": 5000,
                        "transformer_limit_pu": 1.0,
                        "filter_iterations": 14,
                    },
                )
                metadata.setdefault(
                    "tariffs",
                    {
                        "import_usd_per_kwh": [0.11] * 6
                        + [0.18] * 9
                        + [0.32] * 5
                        + [0.18] * 2
                        + [0.13] * 2,
                        "export_usd_per_kwh": [0.05] * 24,
                        "tariff_cost_weight": 0.25,
                    },
                )
                destination.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            elif source_dir == STRESS_SOURCE and filename == "run_metadata.json":
                metadata = json.loads(source.read_text(encoding="utf-8"))
                expected_layout = (
                    "first N active-power fractions, followed by N reactive-power fractions"
                )
                if metadata.get("action_layout") != expected_layout:
                    raise ValueError("Stress metadata does not document the corrected P/Q action layout.")
                metadata.setdefault(
                    "constraints",
                    {
                        "voltage_limits_pu": [0.95, 1.05],
                        "transformer_rating_kva": 5000,
                        "transformer_limit_by_case_pu": "stored in each case definition",
                        "filter_iterations": 14,
                    },
                )
                destination.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            else:
                shutil.copy2(source, destination)

    for filename in (
        "LoadShape1.CSV",
        "LoadShape2.CSV",
        "LoadShape3.CSV",
        "pv_profile_60min.csv",
    ):
        source = PROFILE_DIR / filename
        if not source.is_file():
            raise FileNotFoundError(f"Feeder profile is missing: {source}")
        shutil.copy2(source, PAPER_DATA / filename)


def validate_run_metadata() -> tuple[dict[str, Any], dict[str, Any]]:
    stress_path = PAPER_DATA / "opendss_stress_run_metadata.json"
    ablation_path = PAPER_DATA / "opendss_ablations_run_metadata.json"
    stress = json.loads(stress_path.read_text(encoding="utf-8"))
    ablations = json.loads(ablation_path.read_text(encoding="utf-8"))
    expected_action_layout = (
        "first N active-power fractions, followed by N reactive-power fractions"
    )
    if (
        stress.get("action_layout") != expected_action_layout
        or ablations.get("action_layout") != expected_action_layout
    ):
        raise ValueError("Experiment metadata does not document the corrected P/Q action layout.")
    if stress["scenario_seeds"] != list(range(2000, 2050)) or len(stress["case_definitions"]) != 6:
        raise ValueError("Expected the completed 50-scenario, six-case stress study.")
    if {
        case["name"] for case in stress["case_definitions"]
    } != set(STRESS_CASE_LABELS):
        raise ValueError("Stress metadata does not contain the six declared scenarios.")
    stress_episodes = read_rows(PAPER_DATA / "opendss_stress_stress_episode_metrics.csv")
    if len(stress_episodes) != 600:
        raise ValueError("Expected 600 paired stress episodes (six cases, 50 seeds, two modes).")
    if any(
        not 0 <= int(row["requested_unsafe_steps"]) <= 24
        or int(row["requested_unsafe_steps"]) + int(row["requested_safe_steps"]) != 24
        for row in stress_episodes
    ):
        raise ValueError("Stress requested-unsafe counts must count hours, not voltage nodes.")
    if any(
        int(row["post_constraint_unsafe_steps"])
        != int(row["unsafe_with_safe_baseline_steps"]) + int(row["unsafe_with_unsafe_baseline_steps"])
        for row in stress_episodes
    ):
        raise ValueError("Stress residual-violation partition is inconsistent.")
    if ablations["training_seeds"] != [42, 43, 44]:
        raise ValueError("Expected all three predeclared A2C training seeds.")
    if ablations["evaluation_scenario_seeds"] != [1042, 1043, 1044, 1045, 1046]:
        raise ValueError("Expected all five shared A2C evaluation scenarios.")
    expected_budgets = {
        name: 12_960 if name == "short_training" else 51_840
        for name in ABLATION_LABELS
    }
    if {
        arm["name"]: arm["training_timesteps"] for arm in ablations["ablations"]
    } != expected_budgets:
        raise ValueError("The A2C outputs do not match the predeclared training budgets.")
    episode_rows = read_rows(PAPER_DATA / "opendss_ablations_ablation_episode_metrics.csv")
    if len(episode_rows) != 90 or len(ablations["ablations"]) != 6:
        raise ValueError("Expected 90 A2C evaluation episodes across the six ablation arms.")
    expected_evaluations = {
        (name, seed, scenario)
        for name in ABLATION_LABELS
        for seed in ablations["training_seeds"]
        for scenario in ablations["evaluation_scenario_seeds"]
    }
    actual_evaluations = {
        (row["ablation"], int(row["training_seed"]), int(row["scenario_seed"]))
        for row in episode_rows
    }
    if actual_evaluations != expected_evaluations:
        raise ValueError("A2C evaluation rows do not match the declared seed/scenario design.")
    training_rows = read_rows(
        PAPER_DATA / "opendss_ablations_ablation_training_returns.csv"
    )
    expected_training_episodes = sum(
        int(arm["training_timesteps"]) // 24 * len(ablations["training_seeds"])
        for arm in ablations["ablations"]
    )
    if len(training_rows) != expected_training_episodes:
        raise ValueError("Training-curve CSV is incomplete for the declared step budgets.")
    reward_metadata = json.loads(
        (PAPER_DATA / "opendss_reward_evaluation_run_metadata.json").read_text(encoding="utf-8")
    )
    reward_rows = read_rows(PAPER_DATA / "opendss_reward_evaluation_episode_metrics.csv")
    expected_reward_evaluations = {
        (arm, seed, scenario)
        for arm in ABLATION_LABELS
        for seed in ablations["training_seeds"]
        for scenario in range(2000, 2050)
    }
    actual_reward_evaluations = {
        (row["ablation"], int(row["training_seed"]), int(row["scenario_seed"]))
        for row in reward_rows
    }
    if (
        reward_metadata["training_seeds"] != ablations["training_seeds"]
        or reward_metadata["scenario_seeds"] != list(range(2000, 2050))
        or len(reward_rows) != len(expected_reward_evaluations)
        or actual_reward_evaluations != expected_reward_evaluations
    ):
        raise ValueError("Additional reward evaluation is incomplete or inconsistent.")
    for arm, seed in ((arm, seed) for arm in ABLATION_LABELS for seed in ablations["training_seeds"]):
        path = ABLATION_SOURCE / "models" / arm / f"seed_{seed}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != reward_metadata["checkpoint_sha256"][f"{arm}/{seed}"]:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
    comparison_metadata = json.loads(
        (PAPER_DATA / "opendss_ppo_comparison_run_metadata.json").read_text(encoding="utf-8")
    )
    comparison_rows = read_rows(PAPER_DATA / "opendss_ppo_comparison_episode_metrics.csv")
    expected_comparison = {
        (algorithm, pattern, seed, scenario)
        for algorithm in ("A2C", "PPO")
        for pattern in ("evening_cluster", "uniform")
        for seed in range(42, 47)
        for scenario in range(2000, 2050)
    }
    actual_comparison = {
        (row["algorithm"], row["arrival_pattern"], int(row["training_seed"]), int(row["scenario_seed"]))
        for row in comparison_rows
    }
    if (
        comparison_metadata["training_seeds"] != list(range(42, 47))
        or comparison_metadata["scenario_seeds"] != list(range(2000, 2050))
        or comparison_metadata["training_timesteps_per_model"] != 51_840
        or comparison_metadata["evaluation_arrival_patterns"] != ["evening_cluster", "uniform"]
        or len(comparison_metadata["checkpoint_sha256"]) != 10
        or len(comparison_rows) != len(expected_comparison)
        or actual_comparison != expected_comparison
    ):
        raise ValueError("A2C/PPO comparison is incomplete or inconsistent.")
    for algorithm in ("A2C", "PPO"):
        for seed in range(42, 47):
            directory = (
                ABLATION_SOURCE / "models" / "baseline"
                if algorithm == "A2C" and seed <= 44
                else PPO_SOURCE / "models" / ("baseline" if algorithm == "A2C" else "ppo")
            )
            path = directory / f"seed_{seed}.zip"
            if hashlib.sha256(path.read_bytes()).hexdigest() != comparison_metadata["checkpoint_sha256"][f"{algorithm}/{seed}"]:
                raise ValueError(f"Checkpoint hash mismatch: {path}")
    extended_metadata = json.loads(
        (PAPER_DATA / "opendss_extended_ablations_run_metadata.json").read_text(encoding="utf-8")
    )
    extended_rows = read_rows(PAPER_DATA / "opendss_extended_ablations_episode_metrics.csv")
    expected_extended = {
        (arm, seed, scenario)
        for arm in ABLATION_LABELS
        for seed in range(42, 47)
        for scenario in range(2000, 2050)
    }
    actual_extended = {
        (row["ablation"], int(row["training_seed"]), int(row["scenario_seed"]))
        for row in extended_rows
    }
    if (
        extended_metadata["training_seeds"] != list(range(42, 47))
        or extended_metadata["scenario_seeds"] != list(range(2000, 2050))
        or extended_metadata["training_timesteps"] != expected_budgets
        or len(extended_rows) != len(expected_extended)
        or actual_extended != expected_extended
        or len(extended_metadata["checkpoint_sha256"]) != 30
    ):
        raise ValueError("Five-seed ablation evaluation is incomplete or inconsistent.")
    extended_summaries = read_rows(PAPER_DATA / "opendss_extended_ablations_summary.csv")
    if len(extended_summaries) != len(ABLATION_LABELS) or {
        row["ablation"] for row in extended_summaries
    } != set(ABLATION_LABELS):
        raise ValueError("Five-seed ablation summary does not contain every arm exactly once.")
    for summary in extended_summaries:
        values = [
            float(row["mean_charging_satisfaction"])
            for row in extended_rows if row["ablation"] == summary["ablation"]
        ]
        if abs(float(summary["mean_mean_charging_satisfaction"]) - float(np.mean(values))) > 1e-10:
            raise ValueError(f"Ablation summary does not match episode data: {summary['ablation']}")
    for arm in ABLATION_LABELS:
        for seed in range(42, 47):
            if seed <= 44:
                directory = ABLATION_SOURCE / "models" / arm
            elif arm == "baseline":
                directory = PPO_SOURCE / "models" / "baseline"
            else:
                directory = EXTENDED_SOURCE / "models" / arm
            path = directory / f"seed_{seed}.zip"
            if hashlib.sha256(path.read_bytes()).hexdigest() != extended_metadata["checkpoint_sha256"][f"{arm}/{seed}"]:
                raise ValueError(f"Extended ablation checkpoint hash mismatch: {path}")
    thermal_metadata = json.loads(
        (PAPER_DATA / "opendss_thermal_run_metadata.json").read_text(encoding="utf-8")
    )
    thermal_rows = read_rows(PAPER_DATA / "opendss_thermal_episode_metrics.csv")
    expected_thermal = {
        (limit, method, seed, scenario, filtered)
        for limit in (600.0, 700.0, 800.0)
        for method, seeds in (("maximum_charge", [-1]), ("PPO", list(range(42, 47))))
        if method == "maximum_charge" or limit == 700.0
        for seed in seeds
        for scenario in range(2000, 2050)
        for filtered in ("False", "True")
    }
    actual_thermal = {
        (float(row["line_limit_amperes"]), row["method"], int(row["training_seed"]),
         int(row["scenario_seed"]), row["filter_enabled"])
        for row in thermal_rows
    }
    if (
        thermal_metadata["scenario_seeds"] != list(range(2000, 2050))
        or thermal_metadata["line_limits_amperes"] != [600.0, 700.0, 800.0]
        or len(thermal_rows) != len(expected_thermal)
        or actual_thermal != expected_thermal
        or any(int(row["post_filter_unsafe_steps"]) != int(row["unsafe_with_safe_baseline_steps"])
               + int(row["unsafe_with_unsafe_baseline_steps"]) for row in thermal_rows)
        or thermal_metadata["checkpoint_sha256"] != {
            str(seed): comparison_metadata["checkpoint_sha256"][f"PPO/{seed}"]
            for seed in range(42, 47)
        }
    ):
        raise ValueError("Hypothetical thermal sensitivity evaluation is incomplete or inconsistent.")
    lagrangian_metadata = json.loads(
        (PAPER_DATA / "opendss_lagrangian_run_metadata.json").read_text(encoding="utf-8")
    )
    lagrangian_rows = read_rows(PAPER_DATA / "opendss_lagrangian_episode_metrics.csv")
    expected_lagrangian = {
        (method, seed, scenario, filtered)
        for method in ("legacy_ppo", "fixed_penalty_ppo", "lagrangian_ppo")
        for seed in range(42, 47)
        for scenario in range(2000, 2050)
        for filtered in ("False", "True")
    }
    actual_lagrangian = {
        (row["method"], int(row["training_seed"]), int(row["scenario_seed"]), row["filter_enabled"])
        for row in lagrangian_rows
    }
    if (
        lagrangian_metadata["training_seeds"] != list(range(42, 47))
        or lagrangian_metadata["scenario_seeds"] != list(range(2000, 2050))
        or lagrangian_metadata["new_model_training_timesteps"] != 51_840
        or lagrangian_metadata["line_limit_amperes"] != 700.0
        or lagrangian_metadata["training_filter_enabled"] is not False
        or lagrangian_metadata["initial_multiplier"] != 100.0
        or lagrangian_metadata["dual_rate"] != 0.05
        or lagrangian_metadata["cost_limit_per_episode"] != 0.0
        or lagrangian_metadata["maximum_multiplier"] != 1000.0
        or len(lagrangian_rows) != len(expected_lagrangian)
        or actual_lagrangian != expected_lagrangian
    ):
        raise ValueError("Line-aware PPO comparison is incomplete or inconsistent.")
    for path, digest in lagrangian_metadata["input_sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Line-aware PPO training input hash mismatch: {path}")
    for method in ("legacy_ppo", "fixed_penalty_ppo", "lagrangian_ppo"):
        for seed in range(42, 47):
            directory = (
                PPO_SOURCE / "models" / "ppo"
                if method == "legacy_ppo" else LAGRANGIAN_SOURCE / "models" / method
            )
            path = directory / f"seed_{seed}.zip"
            if hashlib.sha256(path.read_bytes()).hexdigest() != lagrangian_metadata["checkpoint_sha256"][f"{method}/{seed}"]:
                raise ValueError(f"Line-aware PPO checkpoint hash mismatch: {path}")
            if method == "legacy_ppo":
                continue
            history = read_rows(LAGRANGIAN_SOURCE / "training_curves" / method / f"seed_{seed}.csv")
            if len(history) != 2160:
                raise ValueError(f"Line-aware PPO training history is incomplete: {method}/{seed}")
            multiplier = 100.0
            for episode, row in enumerate(history, start=1):
                if int(row["episode"]) != episode or abs(float(row["multiplier_used"]) - multiplier) > 1e-8:
                    raise ValueError(f"Line-aware PPO multiplier history is inconsistent: {method}/{seed}")
                rate = 0.05 if method == "lagrangian_ppo" else 0.0
                multiplier = min(1000.0, max(0.0, multiplier + rate * float(row["cost"])))
                if abs(float(row["next_multiplier"]) - multiplier) > 1e-8:
                    raise ValueError(f"Line-aware PPO multiplier update is inconsistent: {method}/{seed}")
    return stress, ablations


def make_result_tables_and_macros() -> None:
    stress_rows = read_rows(PAPER_DATA / "opendss_stress_stress_summary.csv")
    ablation_rows = read_rows(PAPER_DATA / "opendss_extended_ablations_summary.csv")
    paired_rows = read_rows(PAPER_DATA / "opendss_extended_ablations_paired_differences.csv")
    expanded_rows = read_rows(PAPER_DATA / "opendss_extended_ablations_episode_metrics.csv")
    stress_episodes = read_rows(PAPER_DATA / "opendss_stress_stress_episode_metrics.csv")
    thermal_rows = read_rows(PAPER_DATA / "opendss_thermal_episode_metrics.csv")
    lagrangian_rows = read_rows(PAPER_DATA / "opendss_lagrangian_episode_metrics.csv")
    comparison_rows = read_rows(PAPER_DATA / "opendss_ppo_comparison_episode_metrics.csv")
    comparison_seed_rows = read_rows(PAPER_DATA / "opendss_ppo_comparison_seed_summary.csv")
    stress_by_key = {
        (row["case"], row["filter_enabled"]): row for row in stress_rows
    }
    ablation_by_name = {row["ablation"]: row for row in ablation_rows}
    paired_satisfaction = {
        row["ablation"]: row
        for row in paired_rows
        if row["metric"] == "mean_charging_satisfaction"
    }
    expanded_lookup = {
        (row["ablation"], int(row["training_seed"]), int(row["scenario_seed"])): float(row["mean_charging_satisfaction"])
        for row in expanded_rows
    }
    reward_deltas = [
        np.mean([
            expanded_lookup[("dense_service_reward", seed, scenario)]
            - expanded_lookup[("baseline", seed, scenario)]
            for scenario in range(2000, 2050)
        ])
        for seed in range(42, 47)
    ]
    filtered_stress = [row for row in stress_episodes if row["filter_enabled"] == "True"]

    macros = [
        r"\newcommand{\StressTwentyFilterActivation}{"
        + f"{100 * int(stress_by_key[('clustered_20ev', 'True')]['episodes_with_filter_activation']) / int(stress_by_key[('clustered_20ev', 'True')]['scenario_count']):.0f}"
        + r"}",
        r"\newcommand{\StressTightFilterActivation}{"
        + f"{100 * int(stress_by_key[('clustered_20ev_tight_headroom', 'True')]['episodes_with_filter_activation']) / int(stress_by_key[('clustered_20ev_tight_headroom', 'True')]['scenario_count']):.0f}"
        + r"}",
        r"\newcommand{\AblationBaselineSatisfaction}{"
        + f"{100 * float(ablation_by_name['baseline']['mean_mean_charging_satisfaction']):.1f}"
        + r"}",
        r"\newcommand{\AblationDenseDelta}{"
        + f"{100 * float(paired_satisfaction['dense_service_reward']['mean_paired_difference']):+.1f}"
        + r"}",
        r"\newcommand{\RewardEvalDays}{"
        + str(len({int(row["profile_day_index"]) for row in expanded_rows})) + r"}",
        r"\newcommand{\RewardEvalBaseline}{"
        + f"{100 * float(ablation_by_name['baseline']['mean_mean_charging_satisfaction']):.1f}"
        + r"}",
        r"\newcommand{\RewardEvalDense}{"
        + f"{100 * float(ablation_by_name['dense_service_reward']['mean_mean_charging_satisfaction']):.1f}"
        + r"}",
        r"\newcommand{\RewardEvalDelta}{"
        + f"{100 * np.mean(reward_deltas):+.1f}"
        + r"}",
        r"\newcommand{\RewardEvalSeedDeltas}{"
        + ", ".join(f"{100 * delta:+.1f}" for delta in reward_deltas)
        + r"}",
        r"\newcommand{\StressResidualEpisodes}{"
        + str(sum(int(row["post_constraint_unsafe_steps"]) > 0 for row in filtered_stress)) + r"}",
        r"\newcommand{\StressResidualPercent}{"
        + f"{100 * sum(int(row['post_constraint_unsafe_steps']) > 0 for row in filtered_stress) / len(filtered_stress):.1f}" + r"}",
        r"\newcommand{\StressResidualHoursSafeBase}{"
        + str(sum(int(row["unsafe_with_safe_baseline_steps"]) for row in filtered_stress)) + r"}",
        r"\newcommand{\StressResidualHoursUnsafeBase}{"
        + str(sum(int(row["unsafe_with_unsafe_baseline_steps"]) for row in filtered_stress)) + r"}",
    ]
    for pattern, prefix in (("evening_cluster", "PPOEvening"), ("uniform", "PPOUniform")):
        selected = [row for row in comparison_seed_rows if row["arrival_pattern"] == pattern]
        if {int(row["training_seed"]) for row in selected} != set(range(42, 47)) or len(selected) != 5:
            raise ValueError(f"Missing comparison seed summaries for {pattern}")
        for name, key in (
            ("ActorCritic", "a2c_mean_satisfaction"),
            ("PPO", "ppo_mean_satisfaction"),
            ("Delta", "ppo_minus_a2c"),
        ):
            value = 100 * np.mean([float(row[key]) for row in selected])
            macros.append(f"\\newcommand{{\\{prefix}{name}}}{{{value:+.1f}}}" if name == "Delta"
                          else f"\\newcommand{{\\{prefix}{name}}}{{{value:.1f}}}")
        macros.append(
            f"\\newcommand{{\\{prefix}SeedDeltas}}{{"
            + ", ".join(f"{100 * float(row['ppo_minus_a2c']):+.1f}" for row in selected)
            + "}"
        )
    for method, prefix in (("maximum_charge", "ThermalGreedy"), ("PPO", "ThermalPPO")):
        for enabled, suffix in (("True", "On"), ("False", "Off")):
            selected = [
                row for row in thermal_rows
                if float(row["line_limit_amperes"]) == 700.0
                and row["method"] == method and row["filter_enabled"] == enabled
            ]
            for name, key, scale in (
                ("Sat", "mean_charging_satisfaction", 100.0),
                ("Base", "baseline_unsafe_steps", 1.0),
                ("Post", "post_filter_unsafe_steps", 1.0),
            ):
                value = scale * np.mean([float(row[key]) for row in selected])
                macros.append(f"\\newcommand{{\\{prefix}{suffix}{name}}}{{{value:.1f}}}")
    for method, prefix in (("fixed_penalty_ppo", "FixedPPO"), ("lagrangian_ppo", "DualPPO")):
        for enabled, suffix in (("True", "On"), ("False", "Off")):
            selected = [
                row for row in lagrangian_rows
                if row["method"] == method and row["filter_enabled"] == enabled
            ]
            for name, key, scale in (
                ("Sat", "mean_charging_satisfaction", 100.0),
                ("Cost", "incremental_constraint_cost", 1.0),
                ("Post", "post_filter_unsafe_steps", 1.0),
            ):
                value = scale * np.mean([float(row[key]) for row in selected])
                formatted = f"{value:.2f}" if name == "Cost" else f"{value:.1f}"
                macros.append(f"\\newcommand{{\\{prefix}{suffix}{name}}}{{{formatted}}}")
    final_multipliers = [
        float(read_rows(LAGRANGIAN_SOURCE / "training_curves" / "lagrangian_ppo" / f"seed_{seed}.csv")[-1]["next_multiplier"])
        for seed in range(42, 47)
    ]
    macros.append(
        r"\newcommand{\DualFinalMultipliers}{"
        + ", ".join(f"{value:.1f}" for value in final_multipliers) + "}"
    )
    macros.append(
        r"\newcommand{\DualCeilingCount}{"
        + str(sum(value >= 1000.0 - 1e-8 for value in final_multipliers)) + "}"
    )
    for method, prefix in (("fixed_penalty_ppo", "FixedPPO"), ("lagrangian_ppo", "DualPPO")):
        seed_costs = [
            np.mean([
                float(row["incremental_constraint_cost"])
                for row in lagrangian_rows
                if row["method"] == method and row["filter_enabled"] == "False"
                and int(row["training_seed"]) == seed
            ])
            for seed in range(42, 47)
        ]
        macros.append(
            f"\\newcommand{{\\{prefix}OffCostRange}}"
            f"{{{min(seed_costs):.2f}--{max(seed_costs):.2f}}}"
        )
    write_tex(PAPER_DATA / "result_macros.tex", macros)

    stress_table = [
        r"\begin{tabular}{p{0.22\textwidth}lcrp{0.22\textwidth}rr}",
        r"\toprule",
        r"Scenario & Filter & Activation & Mean active & Unsafe steps & Score change & Satisfaction \\",
        r" & & (episodes) & steps & requested / baseline / post-filter & (score) & (\%) \\",
        r"\midrule",
    ]
    case_order = list(STRESS_CASE_LABELS)
    for case in case_order:
        for enabled, label in (("False", "Off"), ("True", "On")):
            row = stress_by_key[(case, enabled)]
            activation = (
                int(row["episodes_with_filter_activation"])
                if enabled == "True"
                else 0
            )
            total = int(row["scenario_count"])
            stress_table.append(
                f"{STRESS_CASE_LABELS[case]} & {label} & {activation}/{total} & "
                f"{float(row['mean_filter_activation_steps']):.2f} & "
                f"{float(row['mean_requested_unsafe_steps']):.1f} / "
                f"{float(row['mean_baseline_unsafe_steps']):.1f} / "
                f"{float(row['mean_post_filter_violation_steps']):.1f} & "
                f"{float(row['mean_filter_violation_score_delta']):+.2f} & "
                f"{100 * float(row['mean_satisfaction']):.1f} \\\\"
            )
    stress_table.extend((r"\bottomrule", r"\end{tabular}"))
    write_tex(PAPER_DATA / "stress_table.tex", stress_table)

    ablation_table = [
        r"\begin{tabular}{p{0.23\columnwidth}p{0.25\columnwidth}p{0.22\columnwidth}p{0.20\columnwidth}}",
        r"\toprule",
        r"Arm & Satisfaction (\%), mean $\pm$ SD & Filter / unsafe (h) & Export / Q (kWh / kvarh) \\",
        r"\midrule",
    ]
    for name in ABLATION_LABELS:
        row = ablation_by_name[name]
        ablation_table.append(
            f"{ABLATION_LABELS[name]} & {100 * float(row['mean_mean_charging_satisfaction']):.1f} "
            f"$\\pm$ {100 * float(row['std_mean_charging_satisfaction']):.1f} & "
            f"{float(row['mean_filter_activation_steps']):.2f} / "
            f"{float(row['mean_post_filter_violation_steps']):.2f} & "
            f"{float(row['mean_export_energy_kwh']):.1f} / "
            f"{float(row['mean_reactive_energy_kvarh']):.1f} \\\\"
        )
    ablation_table.extend((r"\bottomrule", r"\end{tabular}"))
    write_tex(PAPER_DATA / "ablation_table.tex", ablation_table)

    paired_table = [
        r"\begin{tabular}{p{0.24\columnwidth}p{0.40\columnwidth}p{0.28\columnwidth}}",
        r"\toprule",
        r"Arm & Paired satisfaction difference (pp) & 95\% interval (pp) \\",
        r"\midrule",
    ]
    for name in ABLATION_LABELS:
        if name == "baseline":
            continue
        row = paired_satisfaction[name]
        paired_table.append(
            f"{ABLATION_LABELS[name]} & "
            f"{100 * float(row['mean_paired_difference']):+.2f} & "
            f"[{100 * float(row['interval_low_seed_scenario_bootstrap']):+.2f}, "
            f"{100 * float(row['interval_high_seed_scenario_bootstrap']):+.2f}] \\\\"
        )
    paired_table.extend((r"\bottomrule", r"\end{tabular}"))
    write_tex(PAPER_DATA / "paired_table.tex", paired_table)

    expanded_table = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Arm & 42 & 43 & 44 & 45 & 46 & Mean \\",
        r"\midrule",
    ]
    for name in ABLATION_LABELS:
        seed_means = [
            np.mean([
                float(row["mean_charging_satisfaction"])
                for row in expanded_rows
                if row["ablation"] == name and int(row["training_seed"]) == seed
            ])
            for seed in (42, 43, 44, 45, 46)
        ]
        expanded_table.append(
            f"{ABLATION_LABELS[name]} & "
            + " & ".join(f"{100 * value:.1f}" for value in seed_means)
            + f" & {100 * np.mean(seed_means):.1f} \\\\"
        )
    expanded_table.extend((r"\bottomrule", r"\end{tabular}"))
    write_tex(PAPER_DATA / "expanded_ablation_table.tex", expanded_table)

    thermal_table = [
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"A & Method & Filter & Sat. & Base/post & Line & Active & $\Delta$score \\",
        r" & & & (\%) & unsafe (h) & post (h) & (h) & \\",
        r"\midrule",
    ]
    for limit in (600.0, 700.0, 800.0):
        for method in (("maximum_charge", "PPO") if limit == 700.0 else ("maximum_charge",)):
            for filtered in ("False", "True"):
                selected = [
                    row for row in thermal_rows
                    if float(row["line_limit_amperes"]) == limit
                    and row["method"] == method and row["filter_enabled"] == filtered
                ]
                mean = lambda key: float(np.mean([float(row[key]) for row in selected]))
                delta = float(np.mean([float(row["post_score"]) - float(row["baseline_score"]) for row in selected]))
                thermal_table.append(
                    f"{limit:.0f} & {'Greedy' if method == 'maximum_charge' else 'PPO'} & "
                    f"{'On' if filtered == 'True' else 'Off'} & {100 * mean('mean_charging_satisfaction'):.1f} & "
                    f"{mean('baseline_unsafe_steps'):.1f}/{mean('post_filter_unsafe_steps'):.1f} & "
                    f"{mean('post_line_unsafe_steps'):.1f} & {mean('filter_activation_steps'):.1f} & {delta:+.1f} \\\\"
                )
    thermal_table.extend((r"\bottomrule", r"\end{tabular}"))
    write_tex(PAPER_DATA / "thermal_table.tex", thermal_table)

    lagrangian_table = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Training & Filter & Sat. & Base/post & Line & Cost \\",
        r" & & (\%) & unsafe (h) & post (h) & \\",
        r"\midrule",
    ]
    for method, label in (
        ("legacy_ppo", "Legacy PPO"),
        ("fixed_penalty_ppo", "Fixed PPO"),
        ("lagrangian_ppo", "Dual PPO"),
    ):
        for filtered in ("False", "True"):
            selected = [
                row for row in lagrangian_rows
                if row["method"] == method and row["filter_enabled"] == filtered
            ]
            def mean(key: str) -> float:
                return float(np.mean([float(row[key]) for row in selected]))
            lagrangian_table.append(
                f"{label} & {'On' if filtered == 'True' else 'Off'} & "
                f"{100 * mean('mean_charging_satisfaction'):.1f} & "
                f"{mean('baseline_unsafe_steps'):.1f}/{mean('post_filter_unsafe_steps'):.1f} & "
                f"{mean('post_line_unsafe_steps'):.1f} & {mean('incremental_constraint_cost'):.2f} \\\\"
            )
    lagrangian_table.extend((r"\bottomrule", r"\end{tabular}"))
    write_tex(PAPER_DATA / "lagrangian_table.tex", lagrangian_table)

    comparison_table = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Arrivals & A2C (\%) & PPO (\%) & $\Delta$ (pp) & Violations \\",
        r" & & & & A2C / PPO (h) \\",
        r"\midrule",
    ]
    for pattern, label in (("evening_cluster", "Evening cluster"), ("uniform", "Uniform shift")):
        by_algorithm = {
            algorithm: [row for row in comparison_rows if row["algorithm"] == algorithm and row["arrival_pattern"] == pattern]
            for algorithm in ("A2C", "PPO")
        }
        satisfaction = {
            algorithm: 100 * np.mean([float(row["mean_charging_satisfaction"]) for row in rows])
            for algorithm, rows in by_algorithm.items()
        }
        violations = {
            algorithm: np.mean([float(row["post_filter_violation_steps"]) for row in rows])
            for algorithm, rows in by_algorithm.items()
        }
        comparison_table.append(
            f"{label} & {satisfaction['A2C']:.1f} & {satisfaction['PPO']:.1f} & "
            f"{satisfaction['PPO'] - satisfaction['A2C']:+.1f} & "
            f"{violations['A2C']:.1f} / {violations['PPO']:.1f} \\\\"
        )
    comparison_table.extend((r"\bottomrule", r"\end{tabular}"))
    write_tex(PAPER_DATA / "ppo_comparison_table.tex", comparison_table)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_workflow_figure() -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, axis = plt.subplots(figsize=(12.4, 5.8))
    axis.set_xlim(0, 12.4)
    axis.set_ylim(0, 5.8)
    axis.axis("off")

    colors = {
        "input": ("#EEF4F8", "#64839A"),
        "policy": ("#EAF1FA", "#4C6F9A"),
        "filter": ("#FFF4DF", "#B88735"),
        "powerflow": ("#E8F3EE", "#4D806A"),
        "state": ("#F1EDF8", "#79669A"),
        "study": ("#F6F7F8", "#78858C"),
        "arrow": "#536773",
    }

    def add_box(
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        detail: str,
        color: str,
    ) -> None:
        face, edge = colors[color]
        axis.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.08,rounding_size=0.12",
                edgecolor=edge,
                facecolor=face,
                linewidth=1.25,
            )
        )
        axis.text(
            x + width / 2,
            y + height * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#263943",
        )
        axis.text(
            x + width / 2,
            y + height * 0.30,
            detail,
            ha="center",
            va="center",
            fontsize=8,
            color="#43545D",
            linespacing=1.2,
        )

    axis.text(
        8.45,
        5.5,
        "SIMULATION INPUTS",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#667780",
    )
    add_box(
        5.45,
        4.65,
        2.65,
        0.72,
        "Feeder and profiles",
        "IEEE 123-bus; 3 load shapes; PV",
        "input",
    )
    add_box(
        8.55,
        4.65,
        2.95,
        0.72,
        "EV sessions and tariffs",
        "Synthetic sessions; assumed TOU rates",
        "input",
    )

    axis.text(
        6.0,
        4.14,
        "CLOSED-LOOP CONTROL",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#667780",
    )
    boxes = (
        (0.5, 3.05, 2.0, 0.88, "RL controller", "Policy selects signed P and Q", "policy"),
        (3.0, 3.05, 2.05, 0.88, "Constraint filter", "Applies equipment limits;\nscales unsafe requests", "filter"),
        (5.55, 3.05, 2.5, 0.88, "OpenDSS power flow", "Hourly IEEE 123-bus snapshot;\nvoltage and transformer loading", "powerflow"),
        (8.6, 3.05, 2.9, 0.88, "State and reward", "EV service, tariff cost,\nreactive energy, violations", "state"),
    )
    for box in boxes:
        add_box(*box)

    def arrow(
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        label: str | None = None,
        label_y: float | None = None,
    ) -> None:
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.25,
                color=colors["arrow"],
            )
        )
        if label:
            axis.text(
                (start[0] + end[0]) / 2,
                label_y if label_y is not None else start[1] + 0.16,
                label,
                ha="center",
                va="center",
                fontsize=7.5,
                color="#43545D",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
            )

    arrow((2.5, 3.49), (2.97, 3.49), label="P/Q request")
    arrow((5.07, 3.49), (5.52, 3.49), label="filtered dispatch")
    arrow((8.07, 3.49), (8.57, 3.49), label="power-flow results")
    arrow((8.0, 4.62), (8.0, 3.96))
    arrow((10.02, 4.62), (10.02, 3.96))

    axis.plot(
        [10.02, 10.02],
        [3.05, 2.48],
        color=colors["arrow"],
        linewidth=1.15,
    )
    axis.plot(
        [10.02, 1.5],
        [2.48, 2.48],
        color=colors["arrow"],
        linewidth=1.15,
    )
    axis.text(
        5.76,
        2.66,
        "next observation + reward",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#43545D",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
    )
    arrow(
        (1.5, 2.48),
        (1.5, 3.05),
    )

    axis.text(
        0.5,
        1.98,
        "EVALUATION DESIGN",
        ha="left",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#667780",
    )
    add_box(
        0.5,
        0.62,
        5.25,
        1.05,
        "Constraint stress tests",
        "6 fleet/headroom cases; 50 scenario seeds per case\n"
        "Maximum-charge requests; filter enabled vs. disabled",
        "study",
    )
    add_box(
        6.15,
        0.62,
        5.35,
        1.05,
        "Controller evaluations",
        "6 A2C arms: 5 seeds, 50 shared scenarios\n"
        "PPO and greedy; assumed line-current stress",
        "study",
    )
    axis.text(
        6.0,
        0.24,
        "Reported measures: voltage/transformer violations; satisfaction; tariff cost; export and reactive energy",
        ha="center",
        va="center",
        fontsize=8,
        color="#43545D",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    fig.savefig(
        PAPER_FIGURES / "opendss_workflow.pdf",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)


def make_profile_figure() -> None:
    loads = [
        np.asarray(
            [float(row["Load(kW)"]) for row in read_rows(PAPER_DATA / f"LoadShape{i}.CSV")],
            dtype=float,
        )
        for i in range(1, 4)
    ]
    pv_rows = read_rows(PAPER_DATA / "pv_profile_60min.csv")
    pv = np.asarray([float(row["Power(kW)"]) for row in pv_rows], dtype=float)
    stress_rows = read_rows(PAPER_DATA / "opendss_extended_ablations_episode_metrics.csv")
    profile_day = int(
        next(row for row in stress_rows if int(row["scenario_seed"]) == 2000)["profile_day_index"]
    )
    start = profile_day * 24
    hours = np.arange(24)
    average_load = np.mean(np.stack(loads), axis=0)
    load_day = average_load[start : start + 24]
    pv_day = pv[start : start + 24]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7))
    axes[0].plot(hours, load_day / float(np.mean(average_load)), color="#3977A8", linewidth=1.8)
    axes[0].set_title("Feeder load multiplier")
    axes[1].plot(hours, pv_day / float(np.max(pv)), color="#C66B4E", linewidth=1.8)
    axes[1].set_title("Normalized PV profile")
    for axis in axes:
        axis.set_xlabel("Hour")
        axis.set_xlim(0, 23)
        axis.grid(axis="y", color="#D9DEE2", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Normalized input")
    axes[1].set_ylabel("Normalized input")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(PAPER_FIGURES / "daily_profiles.pdf", bbox_inches="tight")
    plt.close(fig)


def make_stress_figure() -> None:
    rows = read_rows(PAPER_DATA / "opendss_stress_stress_summary.csv")
    filtered = {row["case"]: row for row in rows if row["filter_enabled"] == "True"}
    cases = list(STRESS_CASE_LABELS)
    baseline = [float(filtered[case]["mean_baseline_violation_steps"]) for case in cases]
    requested = [float(filtered[case]["mean_requested_unsafe_steps"]) for case in cases]
    post_filter = [float(filtered[case]["mean_post_filter_violation_steps"]) for case in cases]
    y = np.arange(len(cases))
    height = 0.23

    fig, axis = plt.subplots(figsize=(8.0, 3.4))
    axis.barh(y - height, baseline, height, label="No-EV baseline", color="#8B969D")
    axis.barh(y, requested, height, label="Requested dispatch", color="#D28B44")
    axis.barh(y + height, post_filter, height, label="After filter", color="#4F8E7C")
    axis.set_yticks(y, [STRESS_CASE_LABELS[case] for case in cases])
    axis.invert_yaxis()
    axis.set_xlabel("Mean hourly violation steps per 24-hour episode")
    axis.set_xlim(left=0)
    axis.grid(axis="x", color="#D9DEE2", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
    )
    fig.tight_layout()
    fig.savefig(PAPER_FIGURES / "stress_results.pdf", bbox_inches="tight")
    plt.close(fig)


def make_ablation_figure() -> None:
    rows = {row["ablation"]: row for row in read_rows(PAPER_DATA / "opendss_extended_ablations_summary.csv")}
    names = list(ABLATION_LABELS)
    means = np.asarray(
        [100 * float(rows[name]["mean_mean_charging_satisfaction"]) for name in names]
    )
    stds = np.asarray(
        [100 * float(rows[name]["std_mean_charging_satisfaction"]) for name in names]
    )
    y = np.arange(len(names))
    fig, axis = plt.subplots(figsize=(7.0, 3.5))
    axis.barh(y, means, xerr=stds, capsize=3, color="#4F8E7C", alpha=0.9)
    axis.set_yticks(y, [ABLATION_LABELS[name] for name in names])
    axis.invert_yaxis()
    axis.set_xlabel("Mean delivered-energy satisfaction (%)")
    axis.set_xlim(left=0)
    axis.grid(axis="x", color="#D9DEE2", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PAPER_FIGURES / "ablation_satisfaction.pdf", bbox_inches="tight")
    plt.close(fig)


def make_learning_curve() -> None:
    rows = read_rows(PAPER_DATA / "opendss_ablations_ablation_training_returns.csv")
    grouped: dict[int, dict[int, float]] = {}
    for row in rows:
        if row["ablation"] != "baseline":
            continue
        seed = int(row["training_seed"])
        episode = int(row["episode"])
        grouped.setdefault(seed, {})[episode] = float(row["episode_return"])

    fig, axis = plt.subplots(figsize=(7.0, 2.8))
    curves = []
    for seed, episodes in sorted(grouped.items()):
        x = np.asarray(sorted(episodes), dtype=int)
        values = np.asarray([episodes[int(episode)] for episode in x], dtype=float)
        window = min(24, values.size)
        smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
        curves.append(smoothed)
        axis.plot(
            x[window - 1 :],
            smoothed,
            linewidth=0.9,
            alpha=0.55,
            label=f"Seed {seed}",
        )
    if curves:
        common_length = min(map(len, curves))
        mean = np.mean([curve[-common_length:] for curve in curves], axis=0)
        axis.plot(
            np.arange(window, window + common_length),
            mean,
            color="#2E6458",
            linewidth=1.7,
            label="Across-seed mean",
        )
    axis.axhline(0, color="#59656D", linewidth=0.7)
    axis.set_xlabel("Training episode")
    axis.set_ylabel("24-episode rolling return")
    axis.grid(axis="y", color="#D9DEE2", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(PAPER_FIGURES / "baseline_learning_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    copy_inputs_and_results()
    validate_run_metadata()
    make_result_tables_and_macros()
    set_plot_style()
    make_workflow_figure()
    make_profile_figure()
    make_stress_figure()
    make_ablation_figure()
    make_learning_curve()
    print(f"Standalone OpenDSS paper data and figures written to {PAPER}")


if __name__ == "__main__":
    main()
