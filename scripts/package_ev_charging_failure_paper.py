from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/ev_charging/failure_benchmark"
PAPER = ROOT / "tex/ev_charging_control"
DATA = PAPER / "data"
REGIMES = (
    "baseline", "dense_reward", "short_deadline", "long_deadline",
    "hidden_deadline", "tight_headroom", "arrival_shift",
)
LABELS = {
    "baseline": "Baseline",
    "dense_reward": "Dense reward",
    "short_deadline": "Short deadline",
    "long_deadline": "Long deadline",
    "hidden_deadline": "Hidden deadline",
    "tight_headroom": "Tight headroom",
    "arrival_shift": "Late-arrival shift",
}
ALGORITHMS = ("a2c", "ppo", "sac")
SEEDS = tuple(range(42, 52))
SCENARIOS = tuple(range(1042, 1072))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metadata = json.loads((SOURCE / "run_metadata.json").read_text(encoding="utf-8"))
    if (
        metadata["training_regimes"] != list(REGIMES[:-1])
        or metadata["evaluation_regimes"] != list(REGIMES)
        or metadata["algorithms"] != list(ALGORITHMS)
        or metadata["training_seeds"] != list(SEEDS)
        or metadata["scenario_seeds"] != list(SCENARIOS)
        or metadata["timesteps"] != 51_840
    ):
        raise ValueError("Failure benchmark does not match the paper protocol.")
    for path, digest in metadata["input_sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training input hash mismatch: {path}")

    all_rows: list[dict[str, str]] = []
    for regime in REGIMES[:-1]:
        for algorithm in ALGORITHMS:
            for seed in SEEDS:
                directory = SOURCE / "runs" / regime / algorithm
                record = json.loads((directory / f"seed_{seed}.json").read_text(encoding="utf-8"))
                expected_config = {
                    "regime": regime, "algorithm": algorithm, "training_seed": seed,
                    "timesteps": 51_840, "scenario_seeds": list(SCENARIOS),
                    "input_sha256": metadata["input_sha256"], "software": metadata["software"],
                }
                if record["configuration"] != expected_config:
                    raise ValueError(f"Inconsistent training configuration: {directory}/{seed}")
                for name, digest in record["sha256"].items():
                    if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                        raise ValueError(f"Run hash mismatch: {directory}/{name}")
                if len(read_rows(directory / f"seed_{seed}_training.csv")) != 180:
                    raise ValueError(f"Incomplete training history: {directory}/{seed}")
                rows = read_rows(directory / f"seed_{seed}_evaluation.csv")
                evaluated = (regime, "arrival_shift") if regime == "baseline" else (regime,)
                keys = {(row["regime"], int(row["scenario_seed"])) for row in rows}
                if (
                    len(rows) != len(evaluated) * len(SCENARIOS)
                    or keys != {(name, scenario) for name in evaluated for scenario in SCENARIOS}
                    or any(row["algorithm"] != algorithm or int(row["training_seed"]) != seed for row in rows)
                ):
                    raise ValueError(f"Incomplete evaluation: {directory}/{seed}")
                if any(
                    not np.isclose(float(row["original_return"]), float(row["training_objective_return"]), atol=1e-5)
                    for row in rows
                ):
                    raise ValueError(f"Episode reward totals do not agree: {directory}/{seed}")
                all_rows.extend(rows)

    references = read_rows(SOURCE / "max_rate_episodes.csv")
    if (
        len(references) != len(REGIMES) * len(SCENARIOS)
        or {(row["regime"], int(row["scenario_seed"])) for row in references}
        != {(regime, scenario) for regime in REGIMES for scenario in SCENARIOS}
        or any(row["algorithm"] != "max_rate" for row in references)
    ):
        raise ValueError("Maximum-rate reference evaluation is incomplete.")
    if not any(int(row["filter_steps"]) > 0 for row in references if row["regime"] == "tight_headroom"):
        raise ValueError("Tight-headroom reference did not activate the filter.")
    all_rows.extend(references)
    write_rows(DATA / "failure_episode_metrics.csv", all_rows)

    indexed = defaultdict(list)
    for row in all_rows:
        indexed[(row["regime"], row["algorithm"])].append(row)
    table = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Regime & Max-rate & A2C & PPO & SAC \\",
        r"\midrule",
    ]
    summary: list[dict[str, str]] = []
    seed_means: dict[tuple[str, str], list[float]] = {}
    for regime in REGIMES:
        cells = []
        for algorithm in ("max_rate", *ALGORITHMS):
            rows = indexed[(regime, algorithm)]
            if algorithm == "max_rate":
                means = [float(np.mean([float(row["satisfaction"]) for row in rows]))]
            else:
                means = [
                    float(np.mean([float(row["satisfaction"]) for row in rows if int(row["training_seed"]) == seed]))
                    for seed in SEEDS
                ]
            seed_means[(regime, algorithm)] = means
            cells.append(f"{100 * np.mean(means):.1f}")
            summary.append({
                "regime": regime, "algorithm": algorithm,
                "mean_satisfaction": f"{np.mean(means):.10f}",
                "min_seed_mean": f"{min(means):.10f}", "max_seed_mean": f"{max(means):.10f}",
                "mean_requested_action": f"{np.mean([float(row['mean_requested_action']) for row in rows]):.10f}",
                "fraction_near_zero_action": f"{np.mean([float(row['fraction_near_zero_action']) for row in rows]):.10f}",
                "mean_filter_steps": f"{np.mean([float(row['filter_steps']) for row in rows]):.10f}",
                "mean_post_unsafe_steps": f"{np.mean([float(row['post_unsafe_steps']) for row in rows]):.10f}",
                "mean_connection_steps": f"{np.mean([float(row['mean_connection_steps']) for row in rows]):.10f}",
            })
        table.append(f"{LABELS[regime]} & " + " & ".join(cells) + r" \\")
    table.extend((r"\bottomrule", r"\end{tabular}"))
    (DATA / "failure_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    write_rows(DATA / "failure_summary.csv", summary)

    lookup = {
        (row["regime"], row["algorithm"], int(row["training_seed"]), int(row["scenario_seed"])): float(row["satisfaction"])
        for row in all_rows if row["algorithm"] != "max_rate"
    }
    rng = np.random.default_rng(20261203)
    effects = []
    for algorithm in ALGORITHMS:
        differences = np.asarray([
            [
                lookup[("dense_reward", algorithm, seed, scenario)]
                - lookup[("baseline", algorithm, seed, scenario)]
                for scenario in SCENARIOS
            ]
            for seed in SEEDS
        ])
        boot = np.empty(10_000)
        for i in range(len(boot)):
            seeds = rng.integers(0, len(SEEDS), size=len(SEEDS))
            scenarios = rng.integers(0, len(SCENARIOS), size=len(SCENARIOS))
            boot[i] = np.mean(differences[np.ix_(seeds, scenarios)])
        low, high = np.quantile(boot, (0.025, 0.975))
        effects.append({
            "algorithm": algorithm, "dense_minus_delayed": f"{np.mean(differences):.10f}",
            "interval_low": f"{low:.10f}", "interval_high": f"{high:.10f}",
        })
    write_rows(DATA / "failure_reward_effects.csv", effects)

    by_key = {(row["regime"], row["algorithm"]): row for row in summary}
    macros = []
    for regime in REGIMES:
        for algorithm in ("max_rate", *ALGORITHMS):
            name = {
                "baseline": "Baseline", "dense_reward": "Dense", "short_deadline": "Short",
                "long_deadline": "Long", "hidden_deadline": "Hidden",
                "tight_headroom": "Tight", "arrival_shift": "Shift",
            }[regime] + {"max_rate": "Max", "a2c": "A", "ppo": "P", "sac": "S"}[algorithm]
            row = by_key[(regime, algorithm)]
            macros.append(f"\\newcommand{{\\Failure{name}}}{{{100 * float(row['mean_satisfaction']):.1f}}}")
            if algorithm != "max_rate":
                macros.append(
                    f"\\newcommand{{\\Failure{name}Range}}"
                    f"{{{100 * float(row['min_seed_mean']):.1f}--{100 * float(row['max_seed_mean']):.1f}}}"
                )
    for effect in effects:
        prefix = {"a2c": "A", "ppo": "P", "sac": "S"}[effect["algorithm"]]
        for field, suffix in (("dense_minus_delayed", "Delta"), ("interval_low", "Low"), ("interval_high", "High")):
            macros.append(f"\\newcommand{{\\FailureReward{prefix}{suffix}}}{{{100 * float(effect[field]):+.1f}}}")
    for algorithm, prefix in (("max_rate", "Max"), ("a2c", "A"), ("ppo", "P"), ("sac", "S")):
        row = by_key[("tight_headroom", algorithm)]
        macros.append(f"\\newcommand{{\\FailureTight{prefix}Filter}}{{{float(row['mean_filter_steps']):.1f}}}")
        macros.append(f"\\newcommand{{\\FailureTight{prefix}Unsafe}}{{{float(row['mean_post_unsafe_steps']):.1f}}}")
    for regime, prefix in (("baseline", "Baseline"), ("dense_reward", "Dense")):
        row = by_key[(regime, "a2c")]
        macros.append(f"\\newcommand{{\\Failure{prefix}ANearZero}}{{{100 * float(row['fraction_near_zero_action']):.1f}}}")
        macros.append(f"\\newcommand{{\\Failure{prefix}AMeanAction}}{{{float(row['mean_requested_action']):.2f}}}")
    (DATA / "failure_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.2), sharey=True)
    for ax, algorithm in zip(axes, ALGORITHMS):
        baseline = np.asarray(seed_means[("baseline", algorithm)]) * 100
        dense = np.asarray(seed_means[("dense_reward", algorithm)]) * 100
        for left, right in zip(baseline, dense):
            ax.plot([0, 1], [left, right], color="#8c9ca5", alpha=0.65, linewidth=1)
        ax.scatter(np.zeros(len(baseline)), baseline, s=12, color="#3977a8")
        ax.scatter(np.ones(len(dense)), dense, s=12, color="#d08132")
        ax.set_xticks([0, 1], ["Delayed", "Dense"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(algorithm.upper(), fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Mean satisfaction (%)", fontsize=8)
    fig.tight_layout(pad=0.5)
    fig.savefig(PAPER / "figures/failure_reward_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Validated benchmark and generated failure-regime tables, macros, and figure.")


if __name__ == "__main__":
    main()
