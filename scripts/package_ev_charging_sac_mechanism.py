from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from package_ev_charging_reward_diagnostics import validate_fixed_runs
from run_ev_charging_entropy_mask import ALPHA, experiment_hashes
from run_ev_charging_failure_benchmark import ROOT, software_versions, write_rows
from run_ev_charging_reward_diagnostics import diagnostic_hashes
from run_ev_charging_sac_audit import NOISE_REPLICATES, audit_hashes, checkpoint_path


ARTIFACTS = ROOT / "artifacts/ev_charging"
PAPER = ROOT / "tex/ev_charging_control"
SEEDS = tuple(range(42, 52))
SCENARIOS = tuple(range(1042, 1072))
REGIMES = ("baseline", "dense_reward")
METHODS = ("auto", "low", "full", "connected")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def deterministic_rows(regime: str, method: str, seed: int) -> list[dict[str, str]]:
    if method == "auto":
        path = ARTIFACTS / "failure_benchmark/runs" / regime / "sac" / f"seed_{seed}_evaluation.csv"
    elif method == "low":
        path = ARTIFACTS / "reward_diagnostics/fixed_sac" / regime / f"seed_{seed}_evaluation.csv"
    else:
        path = ARTIFACTS / "entropy_mask" / regime / method / f"seed_{seed}_evaluation.csv"
    rows = [row for row in read_rows(path) if row["regime"] == regime]
    if len(rows) != len(SCENARIOS) or {int(row["scenario_seed"]) for row in rows} != set(SCENARIOS):
        raise ValueError(f"Incomplete deterministic evaluation: {path}")
    return rows


def validate_training() -> None:
    hashes, software = experiment_hashes(), software_versions()
    validate_fixed_runs(diagnostic_hashes(), software)
    for regime in REGIMES:
        for method in ("full", "connected"):
            for seed in SEEDS:
                directory = ARTIFACTS / "entropy_mask" / regime / method
                record = json.loads((directory / f"seed_{seed}.json").read_text(encoding="utf-8"))
                expected = {
                    "regime": regime, "entropy_scope": method, "seed": seed, "timesteps": 51_840,
                    "scenario_seeds": list(SCENARIOS), "entropy_coefficient": ALPHA,
                    "input_sha256": hashes, "software": software,
                }
                if record["configuration"] != expected:
                    raise ValueError(f"Incorrect masked-entropy run configuration: {directory}/{seed}")
                for suffix in (".zip", "_training.csv", "_evaluation.csv"):
                    name = f"seed_{seed}{suffix}"
                    if digest(directory / name) != record["sha256"][name]:
                        raise ValueError(f"Masked-entropy output mismatch: {directory / name}")
                if len(read_rows(directory / f"seed_{seed}_training.csv")) != 180:
                    raise ValueError(f"Incomplete masked-entropy history: {directory}/{seed}")
                rows = deterministic_rows(regime, method, seed)
                if any(row["algorithm"] != f"sac_{method}" or int(row["training_seed"]) != seed for row in rows):
                    raise ValueError(f"Mislabelled masked-entropy evaluations: {directory}/{seed}")


def validated_audit(regime: str, method: str, seed: int) -> list[dict[str, str]]:
    directory = ARTIFACTS / "sac_audit" / regime / method
    data = directory / f"seed_{seed}.csv"
    record = json.loads((directory / f"seed_{seed}.json").read_text(encoding="utf-8"))
    expected = {
        "regime": regime, "method": method, "seed": seed, "scenarios": list(SCENARIOS),
        "noise_replicates": list(NOISE_REPLICATES), "input_sha256": audit_hashes(),
        "software": software_versions(), "checkpoint_sha256": digest(checkpoint_path(regime, method, seed)),
    }
    if record["configuration"] != expected or record["sha256"] != digest(data):
        raise ValueError(f"SAC audit provenance mismatch: {data}")
    rows = read_rows(data)
    if (
        len(rows) != len(SCENARIOS) * len(NOISE_REPLICATES)
        or {(int(row["scenario_seed"]), int(row["noise_replicate"])) for row in rows}
        != {(scenario, noise) for scenario in SCENARIOS for noise in NOISE_REPLICATES}
        or any(row["method"] != method or row["regime"] != regime or int(row["training_seed"]) != seed for row in rows)
    ):
        raise ValueError(f"Incomplete or mislabelled SAC audit: {data}")
    return rows


def main() -> None:
    validate_training()
    audits: dict[tuple[str, str], list[dict[str, str]]] = {}
    deterministic: dict[tuple[str, str, int, int], float] = {}
    all_deterministic: list[dict[str, str]] = []
    for regime in REGIMES:
        for method in METHODS:
            audits[(regime, method)] = []
            for seed in SEEDS:
                audits[(regime, method)].extend(validated_audit(regime, method, seed))
                for row in deterministic_rows(regime, method, seed):
                    deterministic[(regime, method, seed, int(row["scenario_seed"]))] = float(row["satisfaction"])
                    if method in ("full", "connected"):
                        all_deterministic.append(row)
    write_rows(PAPER / "data/entropy_mask_evaluation.csv", all_deterministic)
    write_rows(PAPER / "data/sac_audit_episodes.csv", [row for rows in audits.values() for row in rows])

    stochastic = {}
    summary = []
    for (regime, method), rows in audits.items():
        for seed in SEEDS:
            for scenario in SCENARIOS:
                samples = [
                    float(row["satisfaction"]) for row in rows
                    if int(row["training_seed"]) == seed and int(row["scenario_seed"]) == scenario
                ]
                if len(samples) != len(NOISE_REPLICATES):
                    raise ValueError("Missing stochastic evaluation replicates.")
                stochastic[(regime, method, seed, scenario)] = float(np.mean(samples))
        mean = lambda field: float(np.mean([float(row[field]) for row in rows]))
        summary.append({
            "regime": regime, "method": method,
            "deterministic_satisfaction": float(np.mean([
                deterministic[(regime, method, seed, scenario)] for seed in SEEDS for scenario in SCENARIOS
            ])),
            "stochastic_satisfaction": mean("satisfaction"),
            **{field: mean(field) for field in (
                "connected_entropy", "inactive_entropy", "q_minus_finite_soft_return",
                "absolute_q_finite_gap", "q_minus_bootstrapped_soft_return",
                "absolute_q_bootstrapped_gap", "absolute_twin_q_gap",
            )},
        })
    write_rows(PAPER / "data/sac_mechanism_summary.csv", summary)

    rng = np.random.default_rng(20261205)
    effects = []
    comparisons: list[tuple[str, list[tuple[float, dict, str, str]]]] = []
    for method in METHODS:
        comparisons.extend([
            (f"{method}_dense_minus_delayed", [
                (1, deterministic, "dense_reward", method), (-1, deterministic, "baseline", method),
            ]),
            *[
                (f"{method}_{regime}_stochastic_minus_deterministic", [
                    (1, stochastic, regime, method), (-1, deterministic, regime, method),
                ]) for regime in REGIMES
            ],
        ])
    comparisons.append(("connected_minus_full_timing_interaction", [
        (1, deterministic, "dense_reward", "connected"), (-1, deterministic, "baseline", "connected"),
        (-1, deterministic, "dense_reward", "full"), (1, deterministic, "baseline", "full"),
    ]))
    comparisons.append(("low_minus_full_timing_interaction", [
        (1, deterministic, "dense_reward", "low"), (-1, deterministic, "baseline", "low"),
        (-1, deterministic, "dense_reward", "full"), (1, deterministic, "baseline", "full"),
    ]))
    for label, terms in comparisons:
        differences = np.array([
            [
                sum(weight * lookup[(regime, method, seed, scenario)] for weight, lookup, regime, method in terms)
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
    write_rows(PAPER / "data/sac_mechanism_effects.csv", effects)

    named = {(row["regime"], row["method"]): row for row in summary}
    macros = []
    for regime, prefix in (("baseline", "Delayed"), ("dense_reward", "Dense")):
        for method, name in (("auto", "Auto"), ("low", "Low"), ("full", "Full"), ("connected", "Mask")):
            row = named[(regime, method)]
            for field, suffix, scale in (
                ("deterministic_satisfaction", "Det", 100), ("stochastic_satisfaction", "Stoch", 100),
                ("connected_entropy", "ActiveEntropy", 1), ("inactive_entropy", "InactiveEntropy", 1),
                ("q_minus_finite_soft_return", "QFiniteBias", 1),
                ("q_minus_bootstrapped_soft_return", "QBootBias", 1),
                ("absolute_q_bootstrapped_gap", "QBootAbs", 1),
                ("absolute_twin_q_gap", "QTwin", 1),
            ):
                macros.append(f"\\newcommand{{\\Mech{prefix}{name}{suffix}}}{{{scale * float(row[field]):.2f}}}")
    for effect in effects:
        name = "".join(part.capitalize() for part in str(effect["effect"]).split("_"))
        for field, suffix in (("difference", "Delta"), ("low", "Low"), ("high", "High")):
            value = 100 * float(effect[field])
            formatted = f"{value:+.2f}" if "interaction" in str(effect["effect"]) else f"{value:+.1f}"
            macros.append(f"\\newcommand{{\\Mech{name}{suffix}}}{{{formatted}}}")
    (PAPER / "data/sac_mechanism_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    table = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Entropy & \multicolumn{2}{c}{Delayed} & \multicolumn{2}{c}{Dense} \\",
        r"setting & Det. & Stoch. & Det. & Stoch. \\",
        r"\midrule",
    ]
    for method, label in (("auto", "Automatic, full"), ("low", "0.01, full"), ("full", "0.145, full"), ("connected", "0.145, connected")):
        cells = [
            f"{100 * float(named[(regime, method)][field]):.1f}"
            for regime in REGIMES for field in ("deterministic_satisfaction", "stochastic_satisfaction")
        ]
        table.append(label + " & " + " & ".join(cells) + r" \\")
    table.extend((r"\bottomrule", r"\end{tabular}"))
    (PAPER / "data/sac_mechanism_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True)
    for axis, method, title in zip(axes, ("full", "connected"), ("All actions", "Connected only")):
        for seed in SEEDS:
            left = np.mean([deterministic[("baseline", method, seed, scenario)] for scenario in SCENARIOS]) * 100
            right = np.mean([deterministic[("dense_reward", method, seed, scenario)] for scenario in SCENARIOS]) * 100
            axis.plot([0, 1], [left, right], color="#8c9ca5", alpha=0.65, linewidth=1)
            axis.scatter([0, 1], [left, right], s=12, color=["#3977a8", "#d08132"])
        axis.set_xticks([0, 1], ["Delayed", "Dense"])
        axis.set_xlim(-0.3, 1.3)
        axis.set_ylim(0, 105)
        axis.set_title(title, fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean satisfaction (%)", fontsize=8)
    fig.tight_layout(pad=0.5)
    fig.savefig(PAPER / "figures/sac_entropy_mask.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Validated matched entropy intervention and stochastic SAC audits.")


if __name__ == "__main__":
    main()
