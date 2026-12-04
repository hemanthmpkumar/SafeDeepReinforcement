from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .chapter1_summary import reproduce as reproduce_chapter1
from .chapter2_qsts import (
    BASE_CURVE,
    UNIQUE_CURVES,
    reproduce as reproduce_chapter2,
)


ROOT = Path(__file__).resolve().parents[1]

FIGURES = [
    (1, "1.8", "DRL Algorithm Testing Comparison", "table_summary_only",
     "Table 1.14 metrics; original episodic reward curves are unavailable.",
     "../chapter1_table_summaries/table_1_14_algorithm_metrics.png"),
    (1, "1.10", "Bus 675 DQN Cumulative Rewards IEEE 13 Bus", "blocked",
     "Training traces, IEEE 13-bus model, and thesis NSRDB inputs are unavailable.", ""),
    (1, "1.11", "Bus 890 DQN Cumulative Rewards IEEE 34 Bus", "blocked",
     "Training traces, IEEE 34-bus model, and thesis NSRDB inputs are unavailable.", ""),
    (1, "1.12", "Bus 890 DQN Episode Rewards IEEE 34 Bus", "blocked",
     "Original episode reward traces and checkpoint are unavailable.", ""),
    (1, "1.13", "Bus 890 PV Control DQN Agent PV Powers", "blocked",
     "Original PV power traces and checkpoint are unavailable.", ""),
    (1, "1.15", "Episodic rewards with hidden layer comparison", "table_summary_only",
     "Table 1.18 TAE values; original episodic reward curves are unavailable.",
     "../chapter1_table_summaries/table_1_18_tae_summary.png"),
    (1, "1.16", "Rewards with learning rate 0.0001 at different nodes", "table_summary_only",
     "Table 1.18 TAE values; original episodic reward curves are unavailable.",
     "../chapter1_table_summaries/table_1_18_tae_summary.png"),
    (1, "1.17", "DQN switching actions by training process", "blocked",
     "Stage-wise training action frequencies are not provided as numeric data.", ""),
    (2, "2.1", "Fall 2024 U.S. Solar Capacity and Energy Growth Projections", "blocked",
     "Underlying projection data and source series are unavailable.", ""),
    (2, "2.5", "CMDP Constrained Learning Space", "schematic_redraw",
     "Redrawn from the CMDP voltage and reactive-power constraint description.",
     "figure_2_5_cmdp_constrained_space.png"),
    (2, "2.6", "CMDP Action Space", "schematic_redraw",
     "Redrawn using the reported QV droop breakpoint intervals.",
     "figure_2_6_cmdp_action_space.png"),
    (2, "2.10", "A2C Cumulative Rewards per Learning Rate", "blocked",
     "Original A2C training-return traces and checkpoints are unavailable.", ""),
    (2, "2.11", "A2C Mean Episodic Rewards per Learning Rate", "blocked",
     "Original A2C training-return traces and checkpoints are unavailable.", ""),
    (2, "2.12", "90 Day Bus Voltage Profile Comparison", "blocked",
     "Original 90-day Q-setpoint traces and policy checkpoint are unavailable.", ""),
    (2, "2.13", "Bus 37 PV Voltage and Power Comparison", "blocked",
     "Original Trial 1 Q-setpoint and PV traces are unavailable.", ""),
    (2, "2.14", "Bus 47 PV Voltage and Power Comparison", "blocked",
     "Original Trial 1 Q-setpoint and PV traces are unavailable.", ""),
    (2, "2.15", "Case 2 Training Returns Learning Rate Comparison", "table_summary_only",
     "Table 2.3 total returns are replotted; episode-level training traces are unavailable.",
     "figure_2_15_table_2_3_summary.png"),
    (2, "2.16", "Converged Droop Curves with BF", "table_replot",
     "Recreated from the reported Table 2.5 droop settings.",
     "../chapter2_qsts_best_effort/figure_2_16_table_2_5_replot.png"),
    (2, "2.17", "Converged Droop Curves with BF and VR", "table_replot",
     "Recreated from the reported Table 2.6 droop settings.",
     "../chapter2_qsts_best_effort/figure_2_17_table_2_6_replot.png"),
    (2, "2.18", "Bus Voltage Profile Case Study Comparison", "best_effort_rerun",
     "Hourly OpenDSS rerun; local profiles and inferred site mappings are assumptions.",
     "../chapter2_qsts_best_effort/figure_2_18_best_effort.png"),
    (2, "2.19", "Case 2 DER Real and Reactive Power Output", "best_effort_rerun",
     "Hourly OpenDSS rerun; local profiles and inferred site mappings are assumptions.",
     "../chapter2_qsts_best_effort/figure_2_19_best_effort.png"),
    (2, "2.20", "Pearson Correlation Coefficient Comparison", "table_summary_only",
     "Correlations of Table 2.5 breakpoints; not the thesis DER-pair locality analysis.",
     "figure_2_20_table_breakpoint_correlations.png"),
    (3, "3.3", "Case 1: Phase A Voltage Magnitude Prediction Hour 33", "blocked",
     "Original GP training/testing traces and source net-injection data are unavailable.", ""),
    (3, "3.4", "Case 2 Training: GP Mean Absolute Error Three Phases", "blocked",
     "Original GP training history and model checkpoints are unavailable.", ""),
    (3, "3.5", "Case 3: Phase A Voltage Magnitude Prediction Hour 107", "blocked",
     "Original case-study net-injection data and prediction traces are unavailable.", ""),
    (3, "3.6", "24-Hour GP Model Test Day 5, Hour 112: 3-phase Voltage Prediction", "blocked",
     "Original GP model and test-day traces are unavailable.", ""),
    (3, "3.7", "IEEE 8500-Node System Test Day 2, Hour 37: Phase C Voltage", "blocked",
     "IEEE 8500-node feeder, trained model, and test samples are unavailable.", ""),
    (3, "3.8", "CMOGP 24-Hour MPOPF Solution Weight Correlation", "blocked",
     "Original CMOGP/MPOPF training outputs are unavailable.", ""),
    (3, "3.9", "24-Hour MPOPF Prediction with Coregional Confidence", "blocked",
     "Original MPOPF predictions and coregional confidence traces are unavailable.", ""),
    (3, "3.10", "CMOGP MPOPF Solution Approximation Error: x1000 Cases", "table_summary_only",
     "Tables 3.3–3.4 provide aggregate PF estimator metrics, not the 1000-case error trace.",
     "figure_3_10_table_3_3_3_4_summary.png"),
    (3, "3.11", "5-Day Consecutive Hourly MPOPF Simulation", "blocked",
     "Original MPOPF inputs, BESS settings, and five-day traces are unavailable.", ""),
    (3, "3.12", "5-Day Independent Soc % Hourly MPOPF Simulation", "blocked",
     "Original MPOPF inputs, BESS settings, and five-day traces are unavailable.", ""),
    (4, "4.5", "A2C Training Learning Rate Comparison", "blocked",
     "Original A2C learning-rate traces and checkpoints are unavailable.", ""),
    (4, "4.6", "A2C Training Rewards", "blocked",
     "Original A2C training reward trace and checkpoint are unavailable.", ""),
    (4, "4.7", "Case 1: Legacy Voltage Control, 30-day rewards", "blocked",
     "Original 30-day policy reward traces are unavailable.", ""),
    (4, "4.8", "Case 1: Legacy Voltage Control, 30-day bus voltage measurements", "blocked",
     "Original 30-day voltage traces are unavailable.", ""),
    (4, "4.9", "Case 2: Dynamic Variable Loading, 30-day Rewards", "blocked",
     "Original 30-day policy reward traces are unavailable.", ""),
    (4, "4.10", "Case 2: Dynamic Variable Loading, 30-day bus voltage measurements", "blocked",
     "Original 30-day voltage traces are unavailable.", ""),
    (4, "4.11", "Case 3: Corrupted State Vector vs. Real Data", "reference_data_redraw",
     "Redrawn from the ten true/corrupted values shown in the thesis figure.",
     "figure_4_11_state_vector_redraw.png"),
    (4, "4.12", "Case 3: FDI Attack, 30-day rewards", "blocked",
     "Original FDI-case policy reward traces are unavailable.", ""),
    (4, "4.13", "Case 2: FDI Attack: 30-day bus voltage observations", "blocked",
     "Original observed-voltage traces are unavailable.", ""),
    (4, "4.14", "Case 3: FDI Attack, 30-day true bus voltage measurements", "blocked",
     "Original true-voltage traces are unavailable.", ""),
    (4, "4.15", "Case 3: FDI Attack, 30-day bus voltage measurements worst case", "blocked",
     "Original worst-case voltage traces are unavailable.", ""),
    (4, "4.16", "Case 4: PV Penetration Increase, 30-day rewards", "blocked",
     "Original PV-penetration policy reward traces are unavailable.", ""),
    (4, "4.17", "Case 4: PV Penetration Increase, 30-day bus voltage measurements", "blocked",
     "Original PV-penetration voltage traces are unavailable.", ""),
    (4, "4.18", "Training Sample: Meter One Voltage Measurements", "table_summary_only",
     "Table 4.3 meter samples are replotted; original time-series samples are unavailable.",
     "figure_4_18_table_4_3_meter_samples.png"),
    (4, "4.19", "Training Sample: Meter One Noise Threshold for Classification", "table_summary_only",
     "Table 4.2 noise classes are replotted; original sample trace is unavailable.",
     "figure_4_19_table_4_2_noise_classes.png"),
    (4, "4.21", "Evaluation Samples: All meters with GP probabilities and predictions", "table_summary_only",
     "Table 4.4 accuracy is replotted; per-meter probabilities and predictions are unavailable.",
     "figure_4_21_table_4_4_accuracy.png"),
]

TABLE_2_3_RETURNS = {
    "learning_rate": [0.005, 0.001, 0.0005, 0.0001],
    "Global": [-4918.79, -4873.69, -5864.23, -4959.17],
    "Unique": [-5849.41, -2052.27, -18850.73, -4660.52],
}

PF_METRICS = {
    "Case 1 (24 h)": {
        "LDF": (0.0013, 0.053),
        "DNN": (0.02, 0.1197),
        "GP": (1.67e-9, 2.9e-5),
    },
    "Case 2 (168 h)": {
        "LDF": (0.00013, 0.0069),
        "DNN": (0.0103, 0.0514),
        "GP": (3.94e-10, 1.3e-5),
    },
    "Case 3 (720 h)": {
        "LDF": (3.1e-5, 0.0016),
        "DNN": (7.14e-6, 0.0023),
        "GP": (6.53e-11, 5.44e-6),
    },
    "Case 4 (2160 h)": {
        "LDF": (1.1e-5, 5.6e-4),
        "DNN": (4.12e-8, 1.48e-4),
        "GP": (2.22e-11, 2.93e-6),
    },
}

TRUE_STATE = np.array([0.98973, 0.99319, 1.00998, 0.98932, 0.99913, 0.97832, 0.98596, 0.99144, 0.98226, 0.98474])
CORRUPTED_STATE = np.array([1.03921, 0.93234, 0.0, 0.98932, 0.99913, 0.97832, 0.92991, 1.05713, 0.98226, 0.98474])
METER_SAMPLES = {
    "clean": [0.99445, 0.99682, 1.00422, 0.99462, 0.98995, 0.99113, 0.99276, 0.99585, 0.99114, 0.99657],
    "noisy": [1.04017, 1.01225, 0.98807, 0.99462, 0.99419, 0.99113, 0.99276, 0.96491, 0.93362, 0.98721],
    "label": [1, 0, 0, 0, 0, 0, 0, 1, 1, 0],
}
MONITORING_ACCURACY = {
    "GPC": (0.978, 0.936),
    "Chi-Squared": (0.729, 0.201),
    "DNN": (0.813, 0.684),
}


def _plot_figure_2_5(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between([0.90, 1.00], 0.0, 0.44, color="tab:red", alpha=0.28, label="Injection region")
    ax.fill_between([1.00, 1.10], -0.44, 0.0, color="tab:red", alpha=0.28, label="Absorption region")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set(xlim=(0.90, 1.10), ylim=(-0.50, 0.50), xlabel="Voltage (p.u.)", ylabel="Reactive power (p.u.)")
    ax.set_title("CMDP constrained learning space — schematic")
    ax.text(0.95, 0.22, "Allowed Q injection\n0 ≤ Q ≤ 0.44", ha="center")
    ax.text(1.05, -0.22, "Allowed Q absorption\n−0.44 ≤ Q ≤ 0", ha="center")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figure_2_5_cmdp_constrained_space.png", dpi=180)
    plt.close(fig)


def _plot_figure_2_6(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    intervals = (
        (0.90, BASE_CURVE.v1, "Below V1", "#eeeeee"),
        (BASE_CURVE.v1, BASE_CURVE.v2, "V1", "#b9d8f2"),
        (BASE_CURVE.v2, 1.00, "V2", "#cce8c5"),
        (1.00, BASE_CURVE.v3, "V3", "#f6c2c7"),
        (BASE_CURVE.v3, BASE_CURVE.v4, "V4", "#f7c7b8"),
        (BASE_CURVE.v4, 1.10, "Above V4", "#eeeeee"),
    )
    for left, right, label, color in intervals:
        ax.axvspan(left, right, ymin=0.18, ymax=0.82, color=color, ec="black", alpha=0.8)
        ax.text((left + right) / 2, 0.5, label, ha="center", va="center", fontsize=9)
    ax.set(xlim=(0.90, 1.10), ylim=(0, 1), yticks=[], xlabel="Voltage (p.u.)")
    ax.set_title("CMDP action-space breakpoint intervals — schematic")
    ax.set_xticks(np.arange(0.90, 1.101, 0.02))
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figure_2_6_cmdp_action_space.png", dpi=180)
    plt.close(fig)


def _plot_figure_2_15(output: Path) -> None:
    rates = TABLE_2_3_RETURNS["learning_rate"]
    x = np.arange(len(rates))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, TABLE_2_3_RETURNS["Global"], width, label="Global")
    ax.bar(x + width / 2, TABLE_2_3_RETURNS["Unique"], width, label="Unique")
    ax.set_xticks(x, [f"{rate:g}" for rate in rates])
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Total cumulative reward")
    ax.set_title("Chapter 2 — Table 2.3 total-return summary, not episode traces")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figure_2_15_table_2_3_summary.png", dpi=180)
    plt.close(fig)


def _plot_figure_2_20(output: Path) -> None:
    breakpoints = np.asarray([[c.v1, c.v2, c.v3, c.v4] for c in UNIQUE_CURVES])
    panels = ((0, 1, "V1 vs V2"), (2, 3, "V3 vs V4"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (x_idx, y_idx, title) in zip(axes, panels, strict=True):
        x_values = breakpoints[:, x_idx]
        y_values = breakpoints[:, y_idx]
        corr = float(np.corrcoef(x_values, y_values)[0, 1])
        ax.scatter(x_values, y_values, color="tab:blue")
        for i in range(len(UNIQUE_CURVES)):
            ax.annotate(f"PV{i + 1}", (x_values[i], y_values[i]), xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set_title(f"{title} (r={corr:.3f})")
        ax.set_xlabel("Breakpoint (p.u.)")
        ax.set_ylabel("Breakpoint (p.u.)")
        ax.grid(alpha=0.25)
    fig.suptitle("Table 2.5 breakpoint correlation summary — not original DER-pair analysis")
    fig.tight_layout()
    fig.savefig(output / "figure_2_20_table_breakpoint_correlations.png", dpi=180)
    plt.close(fig)


def _plot_figure_3_10(output: Path) -> None:
    cases = list(PF_METRICS)
    models = ("LDF", "DNN", "GP")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric_idx, title in zip(axes, (0, 1), ("Mean squared error", "Mean absolute error"), strict=True):
        x = np.arange(len(cases))
        width = 0.24
        for model_idx, model in enumerate(models):
            values = [PF_METRICS[case][model][metric_idx] for case in cases]
            ax.bar(x + (model_idx - 1) * width, values, width, label=model)
        ax.set_yscale("log")
        ax.set_xticks(x, cases, rotation=15)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Error (log scale)")
    axes[1].legend()
    fig.suptitle("Tables 3.3–3.4 PF estimator summary, not 1000-case traces")
    fig.tight_layout()
    fig.savefig(output / "figure_3_10_table_3_3_3_4_summary.png", dpi=180)
    plt.close(fig)


def _plot_figure_4_11(output: Path) -> None:
    meter = np.arange(1, len(TRUE_STATE) + 1)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(meter, TRUE_STATE, marker="o", label="True state")
    ax.plot(meter, CORRUPTED_STATE, marker="x", label="Corrupted state")
    ax.set_xticks(meter)
    ax.set_xlabel("State-vector index")
    ax.set_ylabel("Voltage (p.u.)")
    ax.set_title("Figure 4.11 source values redrawn as a vector comparison")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figure_4_11_state_vector_redraw.png", dpi=180)
    plt.close(fig)


def _plot_figure_4_18(output: Path) -> None:
    meter = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(meter, METER_SAMPLES["clean"], marker="o", label="Clean")
    ax.plot(meter, METER_SAMPLES["noisy"], marker="s", label="Noisy")
    failed = np.asarray(METER_SAMPLES["label"], dtype=bool)
    ax.scatter(meter[failed], np.asarray(METER_SAMPLES["noisy"])[failed], color="red", zorder=3, label="Table label: OOD")
    ax.set_xticks(meter)
    ax.set_xlabel("Smart meter")
    ax.set_ylabel("Voltage sample (p.u.)")
    ax.set_title("Table 4.3 meter samples — not original time-series trace")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figure_4_18_table_4_3_meter_samples.png", dpi=180)
    plt.close(fig)


def _plot_figure_4_19(output: Path) -> None:
    sigma = np.array([0.005, 0.01, 0.02])
    label = np.array([0, 0, 1])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["tab:green" if value == 0 else "tab:red" for value in label]
    ax.scatter(sigma, label, c=colors, s=90)
    for x, y, text in zip(sigma, label, ("Acceptable / InD", "Acceptable / InD", "Unacceptable / OOD"), strict=True):
        ax.annotate(text, (x, y), xytext=(5, 8), textcoords="offset points", fontsize=8)
    ax.axvline(0.01, color="gray", linestyle="--", label="Reported acceptance boundary")
    ax.set(xticks=sigma, yticks=[0, 1], yticklabels=["InD", "OOD"], xlabel="Noise standard deviation σ")
    ax.set_title("Table 4.2 noise-class summary")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "figure_4_19_table_4_2_noise_classes.png", dpi=180)
    plt.close(fig)


def _plot_figure_4_21(output: Path) -> None:
    models = list(MONITORING_ACCURACY)
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - width / 2, [MONITORING_ACCURACY[m][0] for m in models], width, label="InD identification")
    ax.bar(x + width / 2, [MONITORING_ACCURACY[m][1] for m in models], width, label="OOD identification")
    ax.set_xticks(x, models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Table 4.4 monitoring accuracy summary, not per-meter probabilities")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figure_4_21_table_4_4_accuracy.png", dpi=180)
    plt.close(fig)


def reproduce() -> Path:
    chapter1_output = reproduce_chapter1()
    chapter2_output = reproduce_chapter2(days=30)
    output = ROOT / "artifacts" / "requested_figure_replots"
    output.mkdir(parents=True, exist_ok=True)

    _plot_figure_2_5(output)
    _plot_figure_2_6(output)
    _plot_figure_2_15(output)
    _plot_figure_2_20(output)
    _plot_figure_3_10(output)
    _plot_figure_4_11(output)
    _plot_figure_4_18(output)
    _plot_figure_4_19(output)
    _plot_figure_4_21(output)

    report = pd.DataFrame(
        [
            {
                "chapter": chapter,
                "figure": f"Figure {number}",
                "title": title,
                "status": status,
                "basis_or_blocker": reason,
                "generated_file": generated_file,
            }
            for chapter, number, title, status, reason, generated_file in FIGURES
        ]
    )
    report.to_csv(output / "requested_figure_status.csv", index=False)
    for filename in report["generated_file"]:
        if filename:
            target = (output / filename).resolve()
            if not target.is_file():
                raise FileNotFoundError(f"Expected generated figure is missing: {target}")
    coverage = report["status"].value_counts().to_dict()
    (output / "requested_figure_coverage.json").write_text(json.dumps(coverage, indent=2))
    summary = {
        "requested_figure_count": len(FIGURES),
        "generated_table_or_schematic_outputs": int(report["generated_file"].ne("").sum()),
        "coverage": coverage,
        "limitations": [
            "The original training traces, model checkpoints, and several experiment input datasets are absent.",
            "Table summaries and conceptual redraws are labeled as such and are not represented as exact experiment curves.",
            "Chapter 2 Figures 2.18–2.19 use the documented best-effort hourly QSTS approximation.",
        ],
        "chapter1_output": str(chapter1_output),
        "chapter2_output": str(chapter2_output),
    }
    (output / "requested_figure_summary.json").write_text(json.dumps(summary, indent=2))
    return output
