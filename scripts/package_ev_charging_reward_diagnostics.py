from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_ev_charging_failure_benchmark import ROOT, software_versions, write_rows
from run_ev_charging_reward_diagnostics import FIXED_ALPHA, ORIGINAL, diagnostic_hashes


SOURCE = ROOT / "artifacts/ev_charging/reward_diagnostics"
PAPER = ROOT / "tex/ev_charging_control"
SEEDS = tuple(range(42, 52))
SCENARIOS = tuple(range(1042, 1072))
ALGORITHMS = ("a2c", "ppo", "sac", "sac_fixed")
REGIMES = ("baseline", "dense_reward")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_fixed_runs(hashes: dict[str, str], software: dict[str, str]) -> None:
    for regime in REGIMES:
        for seed in SEEDS:
            directory = SOURCE / "fixed_sac" / regime
            record = json.loads((directory / f"seed_{seed}.json").read_text(encoding="utf-8"))
            expected = {
                "regime": regime, "seed": seed, "timesteps": 51_840,
                "scenarios": list(SCENARIOS), "entropy_coefficient": FIXED_ALPHA,
                "input_sha256": hashes, "software": software,
            }
            if record["configuration"] != expected:
                raise ValueError(f"Fixed-SAC configuration mismatch: {regime}/{seed}")
            for suffix in (".zip", "_training.csv", "_evaluation.csv"):
                name = f"seed_{seed}{suffix}"
                if digest(directory / name) != record["sha256"][name]:
                    raise ValueError(f"Fixed-SAC hash mismatch: {directory / name}")
            if len(read_rows(directory / f"seed_{seed}_training.csv")) != 180:
                raise ValueError(f"Fixed-SAC training history incomplete: {regime}/{seed}")
            rows = read_rows(directory / f"seed_{seed}_evaluation.csv")
            if len(rows) != len(SCENARIOS) or {int(row["scenario_seed"]) for row in rows} != set(SCENARIOS):
                raise ValueError(f"Fixed-SAC evaluations incomplete: {regime}/{seed}")


def validated_probe(
    regime: str, algorithm: str, seed: int | None, hashes: dict[str, str], software: dict[str, str],
) -> list[dict[str, str]]:
    source_regime = "tight_headroom" if regime == "severe_headroom" else regime
    directory = SOURCE / "probes" / regime / algorithm
    label = "reference" if seed is None else f"seed_{seed}"
    csv_path = directory / f"{label}.csv"
    if algorithm == "sac_fixed":
        checkpoint = SOURCE / "fixed_sac" / source_regime / f"seed_{seed}.zip"
    elif algorithm in ("a2c", "ppo", "sac"):
        checkpoint = ORIGINAL / "runs" / source_regime / algorithm / f"seed_{seed}.zip"
    else:
        checkpoint = None
    expected = {
        "regime": regime, "algorithm": algorithm, "seed": seed, "scenarios": list(SCENARIOS),
        "input_sha256": hashes, "software": software,
        "checkpoint_sha256": digest(checkpoint) if checkpoint else None,
    }
    record = json.loads((directory / f"{label}.json").read_text(encoding="utf-8"))
    if record["configuration"] != expected or record["sha256"] != digest(csv_path):
        raise ValueError(f"Diagnostic provenance mismatch: {csv_path}")
    rows = read_rows(csv_path)
    if (
        len(rows) != len(SCENARIOS)
        or {int(row["scenario_seed"]) for row in rows} != set(SCENARIOS)
        or any(row["regime"] != regime or row["algorithm"] != algorithm for row in rows)
        or any(row["training_seed"] != (str(seed) if seed is not None else "") for row in rows)
        or any(sum(int(row[f"action_bin_{i:02}"]) for i in range(20)) != int(row["connected_action_count"]) for row in rows)
    ):
        raise ValueError(f"Diagnostic rows incomplete: {csv_path}")
    if regime in REGIMES and algorithm in ALGORITHMS:
        directory = (
            SOURCE / "fixed_sac" / regime
            if algorithm == "sac_fixed" else ORIGINAL / "runs" / regime / algorithm
        )
        previous = {
            int(row["scenario_seed"]): row
            for row in read_rows(directory / f"seed_{seed}_evaluation.csv")
            if row["regime"] == regime
        }
        for row in rows:
            reference = previous[int(row["scenario_seed"])]
            if not np.isclose(float(row["satisfaction"]), float(reference["satisfaction"]), atol=1e-10, rtol=0):
                raise ValueError(f"Diagnostic satisfaction disagrees with evaluation: {csv_path}")
            if not np.isclose(float(row["episode_return"]), float(reference["original_return"]), atol=1e-5, rtol=0):
                raise ValueError(f"Diagnostic return disagrees with evaluation: {csv_path}")
    return rows


def mean_field(rows: list[dict[str, str]], name: str) -> float:
    return float(np.mean([float(row[name]) for row in rows]))


def histogram(rows: list[dict[str, str]]) -> np.ndarray:
    return np.mean([
        np.array([int(row[f"action_bin_{i:02}"]) for i in range(20)], dtype=float)
        / int(row["connected_action_count"])
        for row in rows
    ], axis=0)


def main() -> None:
    hashes, software = diagnostic_hashes(), software_versions()
    validate_fixed_runs(hashes, software)
    indexed: dict[tuple[str, str], list[dict[str, str]]] = {}
    for regime in REGIMES:
        for algorithm in ALGORITHMS:
            indexed[(regime, algorithm)] = [
                row for seed in SEEDS for row in validated_probe(regime, algorithm, seed, hashes, software)
            ]
    for algorithm in ("a2c", "ppo", "sac"):
        indexed[("severe_headroom", algorithm)] = [
            row for seed in SEEDS for row in validated_probe("severe_headroom", algorithm, seed, hashes, software)
        ]
    indexed[("severe_headroom", "max_rate")] = validated_probe("severe_headroom", "max_rate", None, hashes, software)
    indexed[("baseline", "half_rate")] = validated_probe("baseline", "half_rate", None, hashes, software)
    stress_rows = [row for (regime, _), rows in indexed.items() if regime == "severe_headroom" for row in rows]
    if not all(
        int(row["post_transformer_unsafe_steps"]) >= int(row["baseline_transformer_unsafe_steps"]) > 0
        and float(row["transformer_penalty"]) == -10 * int(row["post_transformer_unsafe_steps"])
        for row in stress_rows
    ):
        raise ValueError("Severe headroom did not exercise the expected no-EV baseline and penalty.")

    all_rows = [row for rows in indexed.values() for row in rows]
    write_rows(PAPER / "data/reward_diagnostic_episodes.csv", all_rows)
    summary = []
    for (regime, algorithm), rows in indexed.items():
        hist = histogram(rows)
        row = {
            "regime": regime, "algorithm": algorithm, "mean_satisfaction": mean_field(rows, "satisfaction"),
            "fraction_action_below_005": hist[0],
            "fraction_action_045_to_055": hist[9] + hist[10],
            "mean_connected_evs": mean_field(rows, "mean_connected_evs"),
            "mean_filter_steps": mean_field(rows, "filter_steps"),
            "mean_baseline_unsafe_steps": mean_field(rows, "baseline_transformer_unsafe_steps"),
            "mean_post_transformer_unsafe_steps": mean_field(rows, "post_transformer_unsafe_steps"),
            "mean_transformer_penalty": mean_field(rows, "transformer_penalty"),
        }
        for field in ("value_minus_deterministic_return", "absolute_value_return_gap", "sac_joint_entropy_sample", "sac_entropy_coefficient"):
            row[field] = mean_field(rows, field) if rows[0][field] else ""
        summary.append(row)
    write_rows(PAPER / "data/reward_diagnostic_summary.csv", summary)

    lookup = {
        (regime, algorithm, int(row["training_seed"]), int(row["scenario_seed"])): float(row["satisfaction"])
        for (regime, algorithm), rows in indexed.items()
        if regime in REGIMES and algorithm in ALGORITHMS for row in rows
    }
    rng = np.random.default_rng(20261204)
    effects = []
    for label, terms in (
        ("fixed_sac_dense_minus_delayed", ((1, "dense_reward", "sac_fixed"), (-1, "baseline", "sac_fixed"))),
        ("fixed_minus_auto_delayed", ((1, "baseline", "sac_fixed"), (-1, "baseline", "sac"))),
        ("fixed_minus_auto_dense", ((1, "dense_reward", "sac_fixed"), (-1, "dense_reward", "sac"))),
        ("timing_by_entropy_interaction", (
            (1, "dense_reward", "sac_fixed"), (-1, "baseline", "sac_fixed"),
            (-1, "dense_reward", "sac"), (1, "baseline", "sac"),
        )),
    ):
        differences = np.array([
            [
                sum(weight * lookup[(regime, algorithm, seed, scenario)] for weight, regime, algorithm in terms)
                for scenario in SCENARIOS
            ]
            for seed in SEEDS
        ])
        boot = np.empty(10_000)
        for i in range(len(boot)):
            seed_indices = rng.integers(0, len(SEEDS), size=len(SEEDS))
            scenario_indices = rng.integers(0, len(SCENARIOS), size=len(SCENARIOS))
            boot[i] = np.mean(differences[np.ix_(seed_indices, scenario_indices)])
        low, high = np.quantile(boot, (0.025, 0.975))
        effects.append({"effect": label, "difference": float(np.mean(differences)), "low": low, "high": high})
    write_rows(PAPER / "data/reward_diagnostic_effects.csv", effects)

    named = {(row["regime"], row["algorithm"]): row for row in summary}
    macros = []
    for regime, prefix in (("baseline", "Delayed"), ("dense_reward", "Dense")):
        for algorithm, name in (("a2c", "A"), ("ppo", "P"), ("sac", "S"), ("sac_fixed", "Fixed")):
            row = named[(regime, algorithm)]
            for field, suffix, scale in (
                ("mean_satisfaction", "Satisfaction", 100), ("fraction_action_below_005", "LowAction", 100),
                ("fraction_action_045_to_055", "MidAction", 100), ("mean_connected_evs", "Connected", 1),
            ):
                macros.append(f"\\newcommand{{\\Diag{prefix}{name}{suffix}}}{{{scale * float(row[field]):.1f}}}")
            if algorithm in ("a2c", "ppo"):
                for field, suffix in (("value_minus_deterministic_return", "Bias"), ("absolute_value_return_gap", "AbsGap")):
                    value = f"{float(row[field]):+.2f}" if suffix == "Bias" else f"{float(row[field]):.2f}"
                    macros.append(f"\\newcommand{{\\Diag{prefix}{name}{suffix}}}{{{value}}}")
            else:
                macros.append(f"\\newcommand{{\\Diag{prefix}{name}Alpha}}{{{float(row['sac_entropy_coefficient']):.3f}}}")
                macros.append(f"\\newcommand{{\\Diag{prefix}{name}Entropy}}{{{float(row['sac_joint_entropy_sample']):.2f}}}")
    half = named[("baseline", "half_rate")]
    macros.append(f"\\newcommand{{\\DiagHalfSatisfaction}}{{{100 * float(half['mean_satisfaction']):.1f}}}")
    for algorithm, name in (("max_rate", "Max"), ("a2c", "A"), ("ppo", "P"), ("sac", "S")):
        row = named[("severe_headroom", algorithm)]
        for field, suffix in (
            ("mean_filter_steps", "Filter"), ("mean_baseline_unsafe_steps", "BaselineUnsafe"),
            ("mean_post_transformer_unsafe_steps", "Unsafe"), ("mean_transformer_penalty", "Penalty"),
        ):
            macros.append(f"\\newcommand{{\\DiagStress{name}{suffix}}}{{{float(row[field]):.1f}}}")
    for effect in effects:
        prefix = {
            "fixed_sac_dense_minus_delayed": "Timing",
            "fixed_minus_auto_delayed": "FixedDelayed",
            "fixed_minus_auto_dense": "FixedDense",
            "timing_by_entropy_interaction": "Interaction",
        }[effect["effect"]]
        for field, suffix in (("difference", "Delta"), ("low", "Low"), ("high", "High")):
            macros.append(f"\\newcommand{{\\Diag{prefix}{suffix}}}{{{100 * float(effect[field]):+.1f}}}")
    (PAPER / "data/reward_diagnostic_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2), sharey=True)
    for axis, algorithm in zip(axes, ("a2c", "ppo", "sac")):
        for regime, label, color in (("baseline", "Delayed", "#3977a8"), ("dense_reward", "Dense", "#d08132")):
            hist = histogram(indexed[(regime, algorithm)])
            axis.stairs(100 * hist, np.linspace(0, 1, 21), label=label, color=color, linewidth=1.5)
        axis.set_title(algorithm.upper(), fontsize=9)
        axis.set_xlabel("Connected-EV requested action", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Episode-mean bin share (%)", fontsize=8)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout(pad=0.5)
    fig.savefig(PAPER / "figures/reward_action_histograms.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2), sharey=True)
    for axis, algorithm in zip(axes, ("a2c", "ppo", "sac")):
        for regime, label, color in (("baseline", "Delayed", "#3977a8"), ("dense_reward", "Dense", "#d08132")):
            histories = [
                np.asarray([float(row["training_return"]) for row in read_rows(
                    ORIGINAL / "runs" / regime / algorithm / f"seed_{seed}_training.csv"
                )]) for seed in SEEDS
            ]
            curves = [np.convolve(history, np.ones(15) / 15, mode="valid") for history in histories]
            axis.plot(np.arange(15, 181), np.mean(curves, axis=0), label=label, color=color)
        axis.set_title(algorithm.upper(), fontsize=9)
        axis.set_xlabel("Training episode", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Training return (15-episode mean)", fontsize=8)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout(pad=0.5)
    fig.savefig(PAPER / "figures/reward_learning_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Validated diagnostics and generated reward/constraint analysis.")


if __name__ == "__main__":
    main()
