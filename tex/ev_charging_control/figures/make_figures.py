from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures"
POLICY_ORDER = ["zero_action", "random_action", "max_rate", "urgency_rule", "a2c"]
POLICY_LABELS = ["Zero", "Uniform random", "Max-rate", "Urgency rule", "A2C"]
COLORS = ["#7E8991", "#8A6FB0", "#3977A8", "#E39A3B", "#4A9A82"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.titlesize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_workflow() -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.2, 3.4))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    boxes = {
        "profiles": (0.25, 2.15, 2.0, 0.85, "Public hourly profiles\n3 load series + PV"),
        "scenarios": (0.25, 0.4, 2.0, 0.85, "Synthetic EV cohort\n10 EVs per scenario"),
        "environment": (3.0, 1.3, 2.0, 0.95, "Analytical proxy\nenvironment"),
        "policy": (5.75, 1.3, 1.55, 0.95, "Policy\nA2C / baselines"),
        "filter": (7.95, 1.3, 1.55, 0.95, "Heuristic\naction filter"),
        "dispatch": (10.0, 1.3, 1.0, 0.95, "EV power\ndispatch"),
        "metrics": (
            7.95,
            0.25,
            3.05,
            0.72,
            "10 A2C seeds x 30 shared scenarios\nservice, return, proxy checks",
        ),
    }

    for key, (x, y, width, height, label) in boxes.items():
        face = "#EAF1F6" if key in {"profiles", "scenarios"} else "#F5F7F8"
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.08,rounding_size=0.08",
            linewidth=1.0,
            edgecolor="#3E5363",
            facecolor=face,
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=8)

    def arrow(start: tuple[float, float], end: tuple[float, float], **kwargs: object) -> None:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.0,
                color="#526675",
                **kwargs,
            )
        )

    arrow((2.3, 2.45), (2.95, 2.0), connectionstyle="arc3,rad=-0.05")
    arrow((2.3, 0.82), (2.95, 1.55), connectionstyle="arc3,rad=0.05")
    arrow((5.05, 1.78), (5.7, 1.78))
    arrow((7.35, 1.78), (7.9, 1.78))
    arrow((9.55, 1.78), (9.95, 1.78))
    arrow((10.45, 1.25), (9.9, 1.02), connectionstyle="arc3,rad=-0.05")
    arrow((10.45, 2.32), (4.0, 2.32), connectionstyle="arc3,rad=0.25")
    ax.text(7.2, 3.03, "dispatch updates the next observation", ha="center", va="center", fontsize=7, color="#526675")

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "study_workflow.pdf", bbox_inches="tight")
    plt.close(fig)


def make_profiles() -> None:
    rows = read_rows(DATA / "input_profiles_24h.csv")
    hours = np.array([int(row["hour"]) for row in rows])
    load_columns = ["load1_kw", "load2_kw", "load3_kw"]
    labels = ["Load shape 1", "Load shape 2", "Load shape 3"]
    colors = ["#3977A8", "#E39A3B", "#4A9A82"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharex=True)
    for column, label, color in zip(load_columns, labels, colors):
        values = np.array([float(row[column]) for row in rows])
        axes[0].plot(hours, values / values.max(), label=label, color=color, linewidth=1.8)
    pv = np.array([float(row["pv_kw"]) for row in rows])
    axes[1].plot(hours, pv / max(pv.max(), 1e-12), color="#C66B4E", linewidth=2.0)
    axes[0].set_title("Hourly load-shape inputs")
    axes[1].set_title("Hourly PV input")
    axes[0].set_ylabel("Normalized profile")
    axes[0].legend(frameon=False, loc="best")
    axes[1].set_ylabel("Normalized PV output")
    for axis in axes:
        axis.set_xlabel("Hour of day")
        axis.set_xlim(0, 23)
        axis.set_ylim(0, 1.08)
        axis.set_xticks(np.arange(0, 24, 4))
        axis.grid(axis="y", color="#D9DEE2", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "daily_profiles.pdf", bbox_inches="tight")
    plt.close(fig)


def make_policy_results() -> None:
    rows = {row["policy"]: row for row in read_rows(DATA / "policy_summary.csv")}
    rows = {key: rows[key] for key in POLICY_ORDER}
    satisfaction = [100 * float(row["mean_satisfaction"]) for row in rows.values()]
    satisfaction_low = [100 * float(row["interval_low_satisfaction"]) for row in rows.values()]
    satisfaction_high = [100 * float(row["interval_high_satisfaction"]) for row in rows.values()]
    returns = [float(row["mean_return"]) for row in rows.values()]
    return_low = [float(row["interval_low_return"]) for row in rows.values()]
    return_high = [float(row["interval_high_return"]) for row in rows.values()]
    peak = [float(row["mean_peak"]) for row in rows.values()]
    peak_low = [float(row["interval_low_peak"]) for row in rows.values()]
    peak_high = [float(row["interval_high_peak"]) for row in rows.values()]
    x = np.arange(len(POLICY_ORDER))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.7))
    axes[0, 0].bar(
        x,
        satisfaction,
        yerr=np.array([np.array(satisfaction) - satisfaction_low, np.array(satisfaction_high) - satisfaction]),
        capsize=3,
        color=COLORS,
        width=0.7,
        error_kw={"elinewidth": 1.0, "ecolor": "#34444F"},
    )
    axes[0, 0].set_title("Charging satisfaction")
    axes[0, 0].set_ylabel("Mean delivered fraction (%)")
    axes[0, 0].set_ylim(0, 108)
    for index in range(len(satisfaction)):
        upper = satisfaction_high[index]
        axes[0, 0].text(index, upper + 1.1, f"{satisfaction[index]:.2f}", ha="center", va="bottom", fontsize=7)

    axes[0, 1].bar(
        x,
        returns,
        yerr=np.array([np.array(returns) - return_low, np.array(return_high) - returns]),
        capsize=3,
        color=COLORS,
        width=0.7,
        error_kw={"elinewidth": 1.0, "ecolor": "#34444F"},
    )
    axes[0, 1].axhline(0, color="#59656D", linewidth=0.8)
    axes[0, 1].set_title("Episode return")
    axes[0, 1].set_ylabel("Mean return (points)")
    axes[0, 1].set_ylim(-23, 33)
    for index, value in enumerate(returns):
        y = return_high[index] + 1.0 if value >= 0 else return_low[index] - 1.0
        axes[0, 1].text(index, y, f"{value:.2f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=7)

    axes[1, 0].bar(
        x,
        peak,
        yerr=np.array([np.array(peak) - peak_low, np.array(peak_high) - peak]),
        capsize=3,
        color=COLORS,
        width=0.7,
        error_kw={"elinewidth": 1.0, "ecolor": "#34444F"},
    )
    axes[1, 0].set_title("Peak charging power")
    axes[1, 0].set_ylabel("Mean episode peak (kW)")
    axes[1, 0].set_ylim(0, 50)
    for index, value in enumerate(peak):
        axes[1, 0].text(index, peak_high[index] + 0.8, f"{value:.2f}", ha="center", va="bottom", fontsize=7)

    actions = np.array(
        [float(row["normalized_requested_action"]) for row in read_rows(DATA / "a2c_action_samples.csv")]
    )
    axes[1, 1].hist(actions, bins=np.linspace(0.0, 1.0, 21), color=COLORS[-1], edgecolor="white")
    axes[1, 1].axvline(np.mean(actions), color="#34444F", linestyle="--", linewidth=1.0, label=f"Mean {np.mean(actions):.3f}")
    axes[1, 1].set_title("A2C requests across 10 seeds")
    axes[1, 1].set_xlabel("Normalized requested power")
    axes[1, 1].set_ylabel("Connected decision slots")
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].legend(frameon=False, loc="upper right")

    for axis in axes.flat[:3]:
        axis.set_xticks(x, POLICY_LABELS, rotation=15, ha="right")
        axis.grid(axis="y", color="#D9DEE2", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1, 1].grid(axis="y", color="#D9DEE2", linewidth=0.7)
    axes[1, 1].set_axisbelow(True)
    axes[1, 1].spines[["top", "right"]].set_visible(False)
    axes[1, 1].set_xticks(np.linspace(0, 1, 6))
    fig.tight_layout(w_pad=1.5, h_pad=1.4)
    fig.savefig(OUT / "policy_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def make_learning_curve() -> None:
    rows = read_rows(DATA / "training_curve_summary.csv")
    episodes = np.array([int(row["episode"]) for row in rows])
    means = np.array([float(row["mean_episode_return"]) for row in rows])
    low = np.array([float(row["interval_low_training_seed"]) for row in rows])
    high = np.array([float(row["interval_high_training_seed"]) for row in rows])

    fig, axis = plt.subplots(figsize=(7.1, 3.0))
    axis.plot(episodes, means, color=COLORS[-1], linewidth=1.6, label="Mean across 10 seeds")
    axis.fill_between(episodes, low, high, color=COLORS[-1], alpha=0.2, linewidth=0)
    axis.axhline(0, color="#59656D", linewidth=0.8)
    axis.set_xlabel("Training episode")
    axis.set_ylabel("Episode return (reward points)")
    axis.set_xlim(1, int(episodes[-1]))
    axis.grid(axis="y", color="#D9DEE2", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "training_learning_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    set_style()
    make_workflow()
    make_profiles()
    make_policy_results()
    make_learning_curve()


if __name__ == "__main__":
    main()
