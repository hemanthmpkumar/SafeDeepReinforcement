from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from safe_grid_rl.chapter1_public_dqn import PublicSinglePVEnv

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


class RewardTraceCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, float | int]] = []
        self.cumulative_reward = 0.0
        self.episode = 0

    def _on_step(self) -> bool:
        reward = float(np.asarray(self.locals["rewards"]).reshape(-1)[0])
        done = bool(np.asarray(self.locals["dones"]).reshape(-1)[0])
        info = self.locals["infos"][0]
        self.cumulative_reward += reward
        self.rows.append(
            {
                "timesteps": int(self.num_timesteps),
                "step_reward": reward,
                "cumulative_reward": self.cumulative_reward,
                "episode": self.episode,
                "bus_voltage_pu": float(info["bus_voltage_pu"]),
                "active_power_kw": float(info["active_power_kw"]),
                "reactive_power_kvar": float(info["reactive_power_kvar"]),
            }
        )
        if done:
            self.episode += 1
            self.cumulative_reward = 0.0
        return True


def plot_run(
    trace: pd.DataFrame,
    output: Path,
    feeder: str,
    learning_rate: float,
    interval_seconds: int,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(trace["timesteps"], trace["cumulative_reward"], linewidth=1.0)
    ax.set(
        title=f"{feeder} public-feeder DQN cumulative reward (lr={learning_rate:g})",
        xlabel="OpenDSS environment step",
        ylabel="Cumulative reward within episode",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "cumulative_reward.png", dpi=160)
    plt.close(fig)

    time_hours = trace["timesteps"].to_numpy() * (interval_seconds / 3600.0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(time_hours, trace["active_power_kw"], label="Active power (kW)", linewidth=1.0)
    ax.plot(time_hours, trace["reactive_power_kvar"], label="Reactive power (kVAR)", linewidth=1.0)
    ax.set(
        title=f"{feeder} public-feeder PV output under DQN (lr={learning_rate:g})",
        xlabel=f"Simulated time (hours at {interval_seconds}-second steps)",
        ylabel="Power",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "pv_power_trace.png", dpi=160)
    plt.close(fig)


def plot_learning_rate_comparison(
    traces: dict[float, pd.DataFrame],
    output: Path,
    feeder: str,
    *,
    thesis_horizon: bool,
) -> None:
    figure_number = "1.10" if feeder == "ieee13" else "1.11"
    fig, ax = plt.subplots(figsize=(9, 5))
    for learning_rate, trace in traces.items():
        ax.plot(
            trace["timesteps"],
            trace["cumulative_reward"],
            label=f"{learning_rate:g}",
            linewidth=1.0,
        )
    if thesis_horizon:
        title = f"Figure {figure_number} {feeder} public-data DQN"
        filename = f"Figure_{figure_number.replace('.', '_')}.png"
    else:
        title = f"{feeder} DQN diagnostic runs (reduced training budget)"
        filename = "diagnostic_learning_rate_comparison.png"
    ax.set(title=title, xlabel="Time step", ylabel="Cumulative total reward")
    ax.grid(alpha=0.25)
    ax.legend(title="Learning rate")
    fig.tight_layout()
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)


def train_run(
    feeder: str,
    learning_rate: float,
    timesteps: int,
    output: Path,
    seed: int,
    interval_seconds: int,
) -> pd.DataFrame:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = Monitor(
        PublicSinglePVEnv(
            feeder,
            interval_seconds=interval_seconds,
            seed=seed,
        )
    )
    callback = RewardTraceCallback()
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        gamma=0.98,
        policy_kwargs={"net_arch": [64, 64]},
        buffer_size=100_000,
        learning_starts=240,
        batch_size=64,
        train_freq=240,
        target_update_interval=5_760,
        seed=seed,
        verbose=0,
    )
    try:
        model.learn(total_timesteps=timesteps, callback=callback)
        model.save(output / "dqn_model")
        if not callback.rows:
            raise RuntimeError("DQN training completed without recording any environment steps")
        trace = pd.DataFrame(callback.rows)
        trace.to_csv(output / "step_rewards.csv", index=False)
        plot_run(trace, output, feeder, learning_rate, interval_seconds)
        return trace
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a DQN on the public IEEE feeder/PV profiles for Chapter 1."
    )
    parser.add_argument("--feeder", choices=("ieee13", "ieee34"), required=True)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[0.00001, 0.00075, 0.0001, 0.005])
    parser.add_argument("--timesteps", type=int, default=518400)
    parser.add_argument("--interval-seconds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "public_data_experiments" / "chapter1_dqn",
    )
    args = parser.parse_args()
    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    args.output = args.output.resolve()

    traces = {}
    for learning_rate in args.learning_rates:
        label = f"{learning_rate:g}"
        destination = args.output / args.feeder / f"lr_{label}"
        traces[learning_rate] = train_run(
            args.feeder,
            learning_rate,
            args.timesteps,
            destination,
            args.seed,
            args.interval_seconds,
        )
        print(f"Completed {args.feeder} DQN at lr={label}: {destination}")

    feeder_output = args.output / args.feeder
    expected_rates = {0.00001, 0.00075, 0.0001, 0.005}
    complete_thesis_run = (
        args.timesteps == 518400
        and set(args.learning_rates) == expected_rates
        and args.interval_seconds == 15
    )
    plot_learning_rate_comparison(
        traces,
        feeder_output,
        args.feeder,
        thesis_horizon=complete_thesis_run,
    )
    (feeder_output / "run_settings.json").write_text(
        json.dumps(
            {
                "feeder": args.feeder,
                "learning_rates": list(args.learning_rates),
                "timesteps_per_learning_rate": args.timesteps,
                "interval_seconds": args.interval_seconds,
                "thesis_horizon_and_rate_set": complete_thesis_run,
                "seed": args.seed,
                "gamma": 0.98,
                "network": [64, 64],
                "data_source": "DSS-Gymnasium public IEEE feeder and 2006 profile files",
                "status": "public-data method reimplementation; not original thesis data/traces",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
