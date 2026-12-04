from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

TABLE_1_14 = {
    "DQN": {"profit_kusd": 72.17, "voltage_violations": 11.2, "computation_seconds": 0.27},
    "CSAC": {"profit_kusd": 112.34, "voltage_violations": 5.1, "computation_seconds": 0.155},
    "ARS": {"profit_kusd": 95.77, "voltage_violations": 8.7, "computation_seconds": 0.12},
    "MILP": {"profit_kusd": 102.19, "voltage_violations": 0.0, "computation_seconds": 18.0},
}

TABLE_1_16 = {
    "IEEE 13-bus (bus 675)": [1203, 29, 0],
    "IEEE 34-bus (bus 890)": [11348, 617, 59],
}

TABLE_1_17 = {
    "human_reward_kw": [
        3090.98, 3168.24, 3070.79, 3053.43, 3086.45, 3066.03,
        3046.85, 3036.55, 2629.48, 3075.18, 3093.83, 2918.83,
    ],
    "normalized_model_reward": [1.00, 0.72, 1.00, 1.00, 1.00, 0.97, 1.00, 0.81, 0.96, 0.96, 0.99, 0.95],
}

TABLE_1_18 = [
    {"learning_rate": 0.01, "hidden_layer": "[64, 64]", "tae": 1.365},
    {"learning_rate": 0.001, "hidden_layer": "[64, 64]", "tae": 1.169},
    {"learning_rate": 0.0001, "hidden_layer": "[64, 64]", "tae": 0.561},
    {"learning_rate": 0.00001, "hidden_layer": "[64, 64]", "tae": 0.840},
    {"learning_rate": 0.00005, "hidden_layer": "[64, 64]", "tae": 0.573},
    {"learning_rate": 0.0001, "hidden_layer": "[32, 32]", "tae": 0.581},
    {"learning_rate": 0.0001, "hidden_layer": "[128, 128]", "tae": 0.639},
]

CHAPTER1_FIGURES = [
    {
        "figure": "Figure 1.8",
        "caption": "DRL Algorithm Testing Comparison",
        "status": "table_summary_only",
        "basis_or_blocker": "Table 1.14 metrics replotted; original episodic reward curves are unavailable.",
        "generated_file": "table_1_14_algorithm_metrics.png",
    },
    {
        "figure": "Figure 1.10",
        "caption": "Bus 675 DQN Cumulative Rewards IEEE 13 Bus",
        "status": "original_trace_unavailable_public_rerun_available",
        "basis_or_blocker": "The original traces are unavailable; a separate public-feeder DQN rerun is available.",
        "generated_file": "",
    },
    {
        "figure": "Figure 1.11",
        "caption": "Bus 890 DQN Cumulative Rewards IEEE 34 Bus",
        "status": "original_trace_unavailable_public_rerun_available",
        "basis_or_blocker": "The original traces are unavailable; a separate public-feeder DQN rerun is available.",
        "generated_file": "",
    },
    {
        "figure": "Figure 1.12",
        "caption": "Bus 890 DQN Episode Rewards IEEE 34 Bus",
        "status": "original_trace_unavailable_public_rerun_available",
        "basis_or_blocker": "The original episode traces/checkpoint are unavailable; the public DQN runner does not recreate the original episode count.",
        "generated_file": "",
    },
    {
        "figure": "Figure 1.13",
        "caption": "Bus 890 PV Control DQN Agent PV Powers",
        "status": "original_trace_unavailable_public_rerun_available",
        "basis_or_blocker": "The original PV traces/checkpoint are unavailable; a public-feeder training trace can be recorded.",
        "generated_file": "",
    },
    {
        "figure": "Figure 1.15",
        "caption": "Episodic rewards with hidden layer comparison",
        "status": "table_summary_only",
        "basis_or_blocker": "Table 1.18 TAE values are replotted; original episodic reward traces are unavailable.",
        "generated_file": "table_1_18_tae_summary.png",
    },
    {
        "figure": "Figure 1.16",
        "caption": "Rewards with learning rate 0.0001 at different nodes",
        "status": "table_summary_only",
        "basis_or_blocker": "Table 1.18 TAE values are replotted; original episodic reward traces are unavailable.",
        "generated_file": "table_1_18_tae_summary.png",
    },
]


def _plot_table_1_14(output: Path) -> None:
    labels = list(TABLE_1_14)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#9d755d"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, metric, title, unit in zip(
        axes,
        ("profit_kusd", "voltage_violations", "computation_seconds"),
        ("Average profit", "Average voltage violations", "Average computation time"),
        ("k$", "count", "seconds"),
        strict=True,
    ):
        values = [TABLE_1_14[label][metric] for label in labels]
        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt="%.3g", padding=3)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Chapter 1 — Table 1.14 summary (not training curves)")
    fig.tight_layout()
    fig.savefig(output / "table_1_14_algorithm_metrics.png", dpi=180)
    plt.close(fig)


def _plot_table_1_16(output: Path) -> None:
    labels = list(TABLE_1_16)
    periods = ("Days 1–30", "Days 31–60", "Days 61–90")
    values = np.asarray(list(TABLE_1_16.values()), dtype=float)
    x = np.arange(len(periods))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for index, label in enumerate(labels):
        ax.bar(x + (index - 0.5) * width, values[index], width, label=label)
    ax.set_xticks(x, periods)
    ax.set_ylabel("Bus voltage violation count")
    ax.set_title("Chapter 1 — Table 1.16 evaluation summary")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "table_1_16_voltage_violations.png", dpi=180)
    plt.close(fig)


def _plot_table_1_17(output: Path) -> None:
    faults = np.arange(len(TABLE_1_17["normalized_model_reward"]))
    rewards = np.asarray(TABLE_1_17["normalized_model_reward"])

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].bar(faults, rewards, color="tab:blue")
    axes[0].axhline(0.95, color="darkred", linestyle="--", label="0.95 normalized reward")
    axes[0].set_ylabel("Model / human reward")
    axes[0].set_ylim(0, 1.1)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(faults, TABLE_1_17["human_reward_kw"], color="tab:orange")
    axes[1].set_ylabel("Human restoration reward (kW)")
    axes[1].set_xlabel("Fault case")
    axes[1].set_xticks(faults)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Chapter 1 — Table 1.17 fault-restoration outcomes")
    fig.tight_layout()
    fig.savefig(output / "table_1_17_fault_restoration.png", dpi=180)
    plt.close(fig)


def _plot_table_1_18(output: Path) -> None:
    labels = [
        f"LR {item['learning_rate']:g}\n{item['hidden_layer']}"
        for item in TABLE_1_18
    ]
    values = [item["tae"] for item in TABLE_1_18]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, values, color="tab:purple")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel("Training average error (TAE)")
    ax.set_title("Chapter 1 — Table 1.18 TAE summary (not reward curves)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "table_1_18_tae_summary.png", dpi=180)
    plt.close(fig)


def reproduce() -> Path:
    output = ROOT / "artifacts" / "chapter1_table_summaries"
    output.mkdir(parents=True, exist_ok=True)

    _plot_table_1_14(output)
    _plot_table_1_16(output)
    _plot_table_1_17(output)
    _plot_table_1_18(output)

    pd.DataFrame(CHAPTER1_FIGURES).to_csv(output / "figure_status.csv", index=False)
    summary = {
        "scope": "reported-table summaries only; Chapter 1 experiments were not rerun",
        "sources": ["Thesis Tables 1.14", "1.16", "1.17", "1.18"],
        "blocked_inputs": [
            "PJM March 2016 regulation signal and original split",
            "Original IEEE feeder configurations and exact NSRDB inputs; related public feeder/profile files are in third_party/DSS-Gymnasium",
            "Original DQN/CSAC/ARS training traces and checkpoints",
            "Exact 23-switch model and original switching training data",
        ],
        "table_1_14": TABLE_1_14,
        "table_1_16": TABLE_1_16,
        "table_1_17": TABLE_1_17,
        "table_1_18": TABLE_1_18,
    }
    (output / "chapter1_summary.json").write_text(json.dumps(summary, indent=2))
    return output
