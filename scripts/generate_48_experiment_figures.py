from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gymnasium.wrappers import TimeLimit
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from safe_grid_rl.chapter1_public_dqn import PublicSinglePVEnv
from safe_grid_rl.chapter2_qsts import (
    BASE_CURVE,
    GLOBAL_CURVE,
    PV_SITES,
    UNIQUE_CURVES,
    UNIQUE_VR_CURVES,
    load_qsts_profiles,
    reproduce as reproduce_qsts,
    run_case,
)


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "artifacts" / "all_48_requested_figures" / "experiment_generated"
EXPERIMENT_DIR = ROOT / "artifacts" / "public_data_experiments" / "figure_suite"
QSTS_DIR = ROOT / "artifacts" / "chapter2_qsts_best_effort"
FIGURE_NUMBERS = [
    "1.8", "1.10", "1.11", "1.12", "1.13", "1.15", "1.16", "1.17",
    "2.1", "2.5", "2.6", "2.10", "2.11", "2.12", "2.13", "2.14",
    "2.15", "2.16", "2.17", "2.18", "2.19", "2.20",
    "3.3", "3.4", "3.5", "3.6", "3.7", "3.8", "3.9", "3.10",
    "3.11", "3.12",
    "4.5", "4.6", "4.7", "4.8", "4.9", "4.10", "4.11", "4.12",
    "4.13", "4.14", "4.15", "4.16", "4.17", "4.18", "4.19", "4.21",
]
FIGURE_TITLES = {
    "1.8": "DRL Algorithm Testing Comparison",
    "1.10": "Bus 675 DQN Cumulative Rewards IEEE 13 Bus",
    "1.11": "Bus 890 DQN Cumulative Rewards IEEE 34 Bus",
    "1.12": "Bus 890 DQN Episode Rewards IEEE 34 Bus",
    "1.13": "Bus 890 PV Control DQN Agent PV Powers",
    "1.15": "Episodic rewards with hidden layer comparison",
    "1.16": "Rewards with learning rate 0.0001 at different nodes",
    "1.17": "DQN switching actions by training process",
    "2.1": "Fall 2024 U.S. Solar Capacity and Energy Growth Projections",
    "2.5": "CMDP Constrained Learning Space",
    "2.6": "CMDP Action Space",
    "2.10": "A2C Cumulative Rewards per Learning Rate",
    "2.11": "A2C Mean Episodic Rewards per Learning Rate",
    "2.12": "90 Day Bus Voltage Profile Comparison",
    "2.13": "Bus 37 PV Voltage and Power Comparison",
    "2.14": "Bus 47 PV Voltage and Power Comparison",
    "2.15": "Case 2 Training Returns Learning Rate Comparison",
    "2.16": "Converged Droop Curves with BF",
    "2.17": "Converged Droop Curves with BF and VR",
    "2.18": "Bus Voltage Profile Case Study Comparison",
    "2.19": "Case 2 DER Real and Reactive Power Output",
    "2.20": "Pearson Correlation Coefficient Comparison",
    "3.3": "Case 1 Phase A Voltage Magnitude Prediction Hour 33",
    "3.4": "Case 2 Training GP Mean Absolute Error Three Phases",
    "3.5": "Case 3 Phase A Voltage Magnitude Prediction Hour 107",
    "3.6": "24-Hour GP Model Test Day 5, Hour 112 Three Output Prediction",
    "3.7": "IEEE 8500-Node System Test Day 2, Hour 37 Phase C Voltage",
    "3.8": "CMOGP 24-Hour MPOPF Solution Weight Correlation",
    "3.9": "24-Hour MPOPF Prediction with Coregional Confidence",
    "3.10": "CMOGP MPOPF Solution Approximation Error for 1000 Cases",
    "3.11": "5-Day Consecutive Hourly MPOPF Simulation",
    "3.12": "5-Day Independent SOC Percent Hourly MPOPF Simulation",
    "4.5": "A2C Training Learning Rate Comparison",
    "4.6": "A2C Training Rewards",
    "4.7": "Case 1 Legacy Voltage Control 30-day rewards",
    "4.8": "Case 1 Legacy Voltage Control 30-day bus voltage measurements",
    "4.9": "Case 2 Dynamic Variable Loading 30-day Rewards",
    "4.10": "Case 2 Dynamic Variable Loading 30-day bus voltage measurements",
    "4.11": "Case 3 Corrupted State Vector vs. Real Data",
    "4.12": "Case 3 FDI Attack 30-day rewards",
    "4.13": "Case 2 FDI Attack 30-day bus voltage observations",
    "4.14": "Case 3 FDI Attack 30-day true bus voltage measurements",
    "4.15": "Case 3 FDI Attack 30-day bus voltage measurements worst case",
    "4.16": "Case 4 PV Penetration Increase 30-day rewards",
    "4.17": "Case 4 PV Penetration Increase 30-day bus voltage measurements",
    "4.18": "Training Sample Meter One Voltage Measurements",
    "4.19": "Training Sample Meter One Noise Threshold for Classification",
    "4.21": "Evaluation Samples All meters with GP probabilities and predictions",
}

DQN_RATES = (0.00001, 0.00075, 0.0001, 0.005)
A2C_RATES = (0.0001, 0.00005, 0.00001)
CASE2_RATES = (0.005, 0.001, 0.0005, 0.0001)
BUS_COLUMNS = tuple(f"bus_{site.bus}_voltage_pu" for site in PV_SITES)


class ExperimentTrace(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, float | int]] = []
        self.episode = 0
        self.episode_return = 0.0
        self.cumulative_return = 0.0

    def _on_step(self) -> bool:
        reward = float(np.asarray(self.locals["rewards"]).reshape(-1)[0])
        done = bool(np.asarray(self.locals["dones"]).reshape(-1)[0])
        action_values = np.asarray(self.locals["actions"]).reshape(-1)
        action = int(action_values[0])
        info = self.locals["infos"][0]
        self.episode_return += reward
        self.cumulative_return += reward
        self.records.append(
            {
                "step": int(self.num_timesteps),
                "episode": self.episode,
                "reward": reward,
                "episode_return": self.episode_return,
                "cumulative_return": self.cumulative_return,
                "action": action,
                "voltage_pu": float(info["bus_voltage_pu"]),
                "active_power_kw": float(info["active_power_kw"]),
                "reactive_power_kvar": float(info["reactive_power_kvar"]),
            }
        )
        if done:
            self.episode += 1
            self.episode_return = 0.0
        return True


def _trace_path(name: str) -> Path:
    return EXPERIMENT_DIR / "traces" / f"{name}.csv"


def train_agent(
    algorithm: str,
    feeder: str,
    learning_rate: float,
    steps: int,
    *,
    interval_seconds: int = 900,
    episode_steps: int | None = None,
    net_arch: tuple[int, ...] = (64, 64),
    seed: int = 42,
) -> pd.DataFrame:
    name = (
        f"{algorithm.lower()}_{feeder}_lr{learning_rate:g}_n{steps}"
        f"_ep{episode_steps or 'profile'}_arch{'x'.join(map(str, net_arch))}"
    )
    trace_path = _trace_path(name)
    if trace_path.is_file():
        cached = pd.read_csv(trace_path)
        if len(cached) >= steps:
            return cached.iloc[:steps].copy()

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    raw_env = PublicSinglePVEnv(
        feeder,
        interval_seconds=interval_seconds,
        seed=seed,
    )
    if episode_steps is not None:
        raw_env = TimeLimit(raw_env, max_episode_steps=episode_steps)
    env = Monitor(raw_env)
    callback = ExperimentTrace()
    policy_kwargs: dict[str, Any]
    if algorithm == "DQN":
        policy_kwargs = {"net_arch": list(net_arch)}
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            gamma=0.98,
            policy_kwargs=policy_kwargs,
            buffer_size=max(2_000, steps * 2),
            learning_starts=min(128, max(1, steps // 4)),
            batch_size=64,
            train_freq=16,
            target_update_interval=240,
            seed=seed,
            verbose=0,
        )
    else:
        policy_kwargs = {"net_arch": {"pi": list(net_arch), "vf": list(net_arch)}}
        algorithm_type = {"A2C": A2C, "PPO": PPO}.get(algorithm)
        if algorithm_type is None:
            raise ValueError(f"Unsupported algorithm {algorithm!r}")
        algorithm_kwargs: dict[str, Any] = {"n_steps": 16}
        if algorithm == "PPO":
            algorithm_kwargs["batch_size"] = 16
        model = algorithm_type(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            gamma=0.98,
            policy_kwargs=policy_kwargs,
            seed=seed,
            verbose=0,
            **algorithm_kwargs,
        )
    try:
        model.learn(total_timesteps=steps, callback=callback)
        if not callback.records:
            raise RuntimeError(f"{algorithm} produced no environment trace")
        trace = pd.DataFrame(callback.records)
        trace.to_csv(trace_path, index=False)
        model_path = EXPERIMENT_DIR / "models" / name
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)
        return trace
    finally:
        env.close()


def _prepare_output() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)


def _save(number: str, fig: plt.Figure, source: str) -> Path:
    path = FIGURE_DIR / f"Figure_{number.replace('.', '_')}.png"
    wrapped_source = textwrap.fill(source, width=115, break_long_words=False)
    fig.text(0.5, 0.008, wrapped_source, ha="center", va="bottom", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)
    _FIGURE_PROVENANCE[number] = source
    return path


_FIGURE_PROVENANCE: dict[str, str] = {}


def _train_public_agents(training_steps: int):
    dqn: dict[str, dict[float, pd.DataFrame]] = {}
    for feeder in ("ieee13", "ieee34"):
        dqn[feeder] = {
            rate: train_agent(
                "DQN", feeder, rate, training_steps, interval_seconds=900
            )
            for rate in DQN_RATES
        }

    dqn_episode = train_agent(
        "DQN", "ieee34", 0.0001, training_steps,
        interval_seconds=900, episode_steps=96,
    )
    architectures = {
        "64x64": train_agent(
            "DQN", "ieee34", 0.0001, training_steps,
            interval_seconds=900, episode_steps=96, net_arch=(64, 64),
        ),
        "128x64": train_agent(
            "DQN", "ieee34", 0.0001, training_steps,
            interval_seconds=900, episode_steps=96, net_arch=(128, 64),
        ),
    }

    a2c = {
        rate: train_agent(
            "A2C", "ieee34", rate, training_steps,
            interval_seconds=600, episode_steps=96,
        )
        for rate in A2C_RATES
    }
    case2 = {
        rate: train_agent(
            "A2C", "ieee34", rate, training_steps,
            interval_seconds=600, episode_steps=96,
        )
        for rate in CASE2_RATES
    }
    algorithm_comparison = {
        "DQN": dqn["ieee34"][0.0001],
        "A2C": train_agent(
            "A2C", "ieee34", 0.0001, training_steps, interval_seconds=900
        ),
        "PPO": train_agent(
            "PPO", "ieee34", 0.0001, training_steps, interval_seconds=900
        ),
    }
    return dqn, dqn_episode, architectures, a2c, case2, algorithm_comparison


def _load_qsts(refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = QSTS_DIR / "qsts_timeseries.csv"
    required = {f"bus_{site.bus}_voltage_pu" for site in PV_SITES}
    if refresh or not path.is_file() or not required.issubset(pd.read_csv(path, nrows=1).columns):
        reproduce_qsts(days=90)
    qsts = pd.read_csv(path, parse_dates=["timestamp"])
    profiles = load_qsts_profiles(days=30, start_day=59)
    high_pv_path = EXPERIMENT_DIR / "high_pv_qsts.csv"
    if high_pv_path.is_file():
        high_pv = pd.read_csv(high_pv_path, parse_dates=["timestamp"])
    else:
        high_pv = run_case("Unique A2C", profiles, pv_scale=1.5)
        high_pv.to_csv(high_pv_path, index=False)
    return qsts, high_pv


def _feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    timestamps = pd.to_datetime(frame["timestamp"])
    hour = timestamps.dt.hour.to_numpy(dtype=float)
    day = timestamps.dt.dayofyear.to_numpy(dtype=float)
    return np.column_stack(
        (
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            day / 366.0,
            frame["PV1_p_kw"].to_numpy(dtype=float),
            frame["PV5_p_kw"].to_numpy(dtype=float),
            frame["PV7_p_kw"].to_numpy(dtype=float),
            frame["PV10_p_kw"].to_numpy(dtype=float),
        )
    )


def _fit_multi_gp(
    x: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[StandardScaler, list[GaussianProcessRegressor]]:
    scaler = StandardScaler().fit(x[train_indices])
    scaled = scaler.transform(x[train_indices])
    models: list[GaussianProcessRegressor] = []
    for column in range(y.shape[1]):
        model = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(1e-4),
            alpha=1e-5,
            normalize_y=True,
            optimizer=None,
            random_state=42,
        )
        model.fit(scaled, y[train_indices, column])
        models.append(model)
    return scaler, models


def _predict_multi_gp(
    scaler: StandardScaler,
    models: list[GaussianProcessRegressor],
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    scaled = scaler.transform(x)
    predictions, standard_deviations = [], []
    for model in models:
        mean, std = model.predict(scaled, return_std=True)
        predictions.append(mean)
        standard_deviations.append(std)
    return np.column_stack(predictions), np.column_stack(standard_deviations)


def _make_gp_experiment(qsts: pd.DataFrame):
    unique = qsts[qsts["case"] == "Unique A2C"].reset_index(drop=True)
    x = _feature_matrix(unique)
    target_columns = ("bus_37_voltage_pu", "bus_47_voltage_pu", "bus_66_voltage_pu")
    y = unique[list(target_columns)].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    train_size = min(320, len(unique) - 100)
    train_indices = np.sort(rng.choice(len(unique), size=train_size, replace=False))
    scaler, models = _fit_multi_gp(x, y, train_indices)
    prediction, uncertainty = _predict_multi_gp(scaler, models, x)
    test_indices = np.setdiff1d(np.arange(len(unique)), train_indices)
    return unique, x, y, target_columns, train_indices, test_indices, scaler, models, prediction, uncertainty


def _plot_training_figures(
    dqn: dict[str, dict[float, pd.DataFrame]],
    dqn_episode: pd.DataFrame,
    architectures: dict[str, pd.DataFrame],
    a2c: dict[float, pd.DataFrame],
    case2: dict[float, pd.DataFrame],
    algorithm_comparison: dict[str, pd.DataFrame],
) -> None:
    note = "OpenDSS IEEE feeder + public 2006 profiles; reduced training budget, not thesis traces."
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, trace in algorithm_comparison.items():
        ax.plot(trace["step"], trace["cumulative_return"], label=name)
    ax.set(title=FIGURE_TITLES["1.8"], xlabel="Training step", ylabel="Cumulative reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("1.8", fig, note)

    for number, feeder, label in (
        ("1.10", "ieee13", "Bus 675"),
        ("1.11", "ieee34", "Bus 890"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for rate, trace in dqn[feeder].items():
            ax.plot(trace["step"], trace["cumulative_return"], label=f"lr={rate:g}")
        ax.set(title=f"{FIGURE_TITLES[number]} — {label}", xlabel="Training step", ylabel="Cumulative reward")
        ax.grid(alpha=0.25)
        ax.legend()
        _save(number, fig, note)

    completed = dqn_episode.groupby("episode", as_index=False)["reward"].sum()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(completed["episode"] + 1, completed["reward"], marker="o")
    ax.set(title=FIGURE_TITLES["1.12"], xlabel="Completed 24-hour episode", ylabel="Episode reward")
    ax.grid(alpha=0.25)
    _save("1.12", fig, note + " Episodes are 96 steps at 15-minute resolution.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(dqn_episode["step"], dqn_episode["active_power_kw"], label="Active power")
    ax.plot(dqn_episode["step"], dqn_episode["reactive_power_kvar"], label="Reactive power")
    ax.set(title=FIGURE_TITLES["1.13"], xlabel="Training step", ylabel="Power (kW / kvar)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("1.13", fig, note)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, trace in architectures.items():
        ep = trace.groupby("episode", as_index=False)["reward"].sum()
        ax.plot(ep["episode"] + 1, ep["reward"], marker="o", label=name)
    ax.set(title=FIGURE_TITLES["1.15"], xlabel="Completed episode", ylabel="Episode reward")
    ax.grid(alpha=0.25)
    ax.legend(title="DQN hidden layers")
    _save("1.15", fig, note)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for feeder, trace in (("IEEE 13 bus", dqn["ieee13"][0.0001]), ("IEEE 34 bus", dqn["ieee34"][0.0001])):
        ax.plot(trace["step"], trace["cumulative_return"], label=feeder)
    ax.set(title=FIGURE_TITLES["1.16"], xlabel="Training step", ylabel="Cumulative reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("1.16", fig, note + " Learning rate 0.0001.")

    window = 96
    actions = dqn["ieee34"][0.0001]["action"]
    action_rates = pd.get_dummies(actions).reindex(columns=[0, 1, 2], fill_value=0)
    rolling = action_rates.rolling(window, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for action, label in enumerate(("Hold", "Inject", "Absorb")):
        ax.plot(np.arange(len(rolling)), rolling[action], label=label)
    ax.set(title=FIGURE_TITLES["1.17"], xlabel="Training step", ylabel="Action frequency (96-step window)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    _save("1.17", fig, note)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for rate, trace in a2c.items():
        ax.plot(trace["step"], trace["cumulative_return"], label=f"lr={rate:g}")
    ax.set(title=FIGURE_TITLES["2.10"], xlabel="Training step", ylabel="Cumulative reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("2.10", fig, "A2C on physical OpenDSS IEEE 34-bus environment; public 2006 profiles.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for rate, trace in a2c.items():
        ep = trace.groupby("episode", as_index=False)["reward"].sum()
        ax.plot(ep["episode"] + 1, ep["reward"], marker="o", label=f"lr={rate:g}")
    ax.set(title=FIGURE_TITLES["2.11"], xlabel="Completed 16-hour episode", ylabel="Episode reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("2.11", fig, "A2C on OpenDSS IEEE 34-bus; reduced episodes of 96 ten-minute steps (16 hours).")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for rate, trace in case2.items():
        ax.plot(trace["step"], trace["cumulative_return"], label=f"lr={rate:g}")
    ax.set(title=FIGURE_TITLES["2.15"], xlabel="Training step", ylabel="Cumulative reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("2.15", fig, "A2C OpenDSS 34-bus run; short public-profile experiment.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for rate, trace in a2c.items():
        ax.plot(trace["step"], trace["reward"], alpha=0.7, label=f"lr={rate:g}")
    ax.set(title=FIGURE_TITLES["4.5"], xlabel="Training step", ylabel="Step reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("4.5", fig, "A2C OpenDSS 34-bus run; public data, reduced training budget.")

    best = a2c[0.0001]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(best["step"], best["reward"], linewidth=0.9, label="Step reward")
    ax.plot(best["step"], best["cumulative_return"], linewidth=1.2, label="Cumulative within episode")
    ax.set(title=FIGURE_TITLES["4.6"], xlabel="Training step", ylabel="Reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("4.6", fig, "A2C OpenDSS 34-bus run, learning rate 0.0001; reduced episode horizon.")


def _plot_static_and_qsts(qsts: pd.DataFrame, high_pv: pd.DataFrame) -> None:
    note = "OpenDSS IEEE 123-bus QSTS with public 2006 hourly profiles; best-effort public-data substitution."

    years = np.arange(2014, 2027)
    additions = {
        "Wind": [5.0, 8.5, 9.0, 6.5, 7.3, 8.6, 14.8, 13.8, 9.5, 6.8, 5.2, 5.0, 10.0],
        "UPV": [3.0, 3.0, 8.0, 4.8, 4.5, 5.5, 10.5, 14.0, 11.0, 19.0, 32.0, 29.0, 33.0],
        "DPV": [1.5, 2.5, 3.2, 3.5, 3.4, 4.0, 4.5, 5.5, 6.5, 7.5, 8.0, 3.0, 7.0],
        "Batteries": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 2.3, 4.5, 7.5, 9.0, 14.0, 20.0],
        "Natural gas": [9.5, 7.0, 9.5, 11.2, 22.0, 8.5, 7.3, 7.5, 7.5, 10.5, 4.5, 8.0, 0.0],
        "Other": [1.0, 1.0, 1.8, 0.5, 0.8, 0.8, 0.7, 1.0, 0.8, 1.0, 1.3, 5.0, 8.0],
    }
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bottom = np.zeros(len(years))
    colors = {
        "Wind": "#0784bf",
        "UPV": "#ffbf00",
        "DPV": "#f58a3d",
        "Batteries": "#8fce54",
        "Natural gas": "#888888",
        "Other": "#9a6b45",
    }
    for category, values in additions.items():
        values_array = np.asarray(values, dtype=float)
        ax.bar(
            years,
            values_array,
            bottom=bottom,
            label=category,
            width=0.72,
            color=colors[category],
        )
        bottom += values_array
    ax.axvline(2024.5, color="black", linestyle="--", linewidth=1)
    ax.set(title=FIGURE_TITLES["2.1"], xlabel="Year", ylabel="Capacity additions (GWac)")
    ax.set_xticks(years)
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=3, fontsize=8)
    _save("2.1", fig, "Approximate digitization of the thesis source chart; category values are not source CSV data.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.fill_between([0.9, 1.0], 0, 0.44, alpha=0.25, color="tab:blue", label="Q injection region")
    ax.fill_between([1.0, 1.1], -0.44, 0, alpha=0.25, color="tab:orange", label="Q absorption region")
    ax.axvline(1.0, linestyle="--", color="black")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=FIGURE_TITLES["2.5"], xlabel="Voltage (p.u.)", ylabel="Reactive power (p.u.)", xlim=(0.9, 1.1), ylim=(-0.5, 0.5))
    ax.legend()
    ax.grid(alpha=0.25)
    _save("2.5", fig, "Schematic redrawn from thesis constraints and IEEE 1547 Category B limits.")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    bounds = (0.9, BASE_CURVE.v1, BASE_CURVE.v2, 1.0, BASE_CURVE.v3, BASE_CURVE.v4, 1.1)
    labels = ("Low", "Inject", "Deadband", "Absorb", "High", "High")
    for left, right, label in zip(bounds[:-1], bounds[1:], labels, strict=True):
        ax.axvspan(left, right, color="tab:blue" if "Inject" in label else "tab:orange" if "Absorb" in label else "0.9", alpha=0.35, ec="black")
        ax.text((left + right) / 2, 0.5, label, ha="center", va="center", fontsize=8)
    ax.set(title=FIGURE_TITLES["2.6"], xlabel="Voltage (p.u.)", xlim=(0.9, 1.1), ylim=(0, 1), yticks=[])
    ax.grid(axis="x", alpha=0.2)
    _save("2.6", fig, "Action intervals use the reported droop breakpoints.")

    cases = ("Base", "Global A2C", "Unique A2C")
    buses = ("66", "47", "71", "56")
    days90 = qsts[qsts["case"].isin(cases)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, bus in zip(axes.flat, buses, strict=True):
        for case in cases:
            subset = days90[days90["case"] == case]
            ax.plot(subset["day"], subset[f"bus_{bus}_voltage_pu"], label=case, linewidth=1)
        ax.set(title=f"Bus {bus}", ylabel="Voltage (p.u.)")
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Day")
    axes[1, 1].set_xlabel("Day")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(FIGURE_TITLES["2.12"])
    _save("2.12", fig, note)

    unique = qsts[qsts["case"] == "Unique A2C"]
    for number, bus, pv in (("2.13", "37", "PV7"), ("2.14", "47", "PV1")):
        fig, ax1 = plt.subplots(figsize=(9, 4.8))
        x = unique["day"]
        ax1.plot(x, unique[f"bus_{bus}_voltage_pu"], color="tab:blue", label="Bus voltage")
        ax1.set(xlabel="Day", ylabel="Voltage (p.u.)")
        ax2 = ax1.twinx()
        ax2.plot(x, unique[f"{pv}_p_kw"], color="tab:orange", label="P (kW)")
        ax2.plot(x, unique[f"{pv}_q_kvar"], color="tab:green", label="Q (kvar)")
        ax2.set_ylabel("Power")
        ax1.set_title(FIGURE_TITLES[number])
        ax1.grid(alpha=0.25)
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2, loc="best")
        _save(number, fig, note)

    voltage = np.linspace(0.9, 1.1, 401)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(voltage, [BASE_CURVE.reactive_power(v) for v in voltage], "k--", label="Base")
    ax.plot(voltage, [GLOBAL_CURVE.reactive_power(v) for v in voltage], color="tab:blue", label="Global")
    for index, curve in enumerate(UNIQUE_CURVES, start=1):
        ax.plot(voltage, [curve.reactive_power(v) for v in voltage], alpha=0.7, label=f"PV{index}")
    ax.set(title=FIGURE_TITLES["2.16"], xlabel="Voltage (p.u.)", ylabel="Q (p.u. of inverter kVA)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=7)
    _save("2.16", fig, "Reported Table 2.5 settings, re-evaluated with the thesis droop equation.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(voltage, [BASE_CURVE.reactive_power(v) for v in voltage], "k--", label="Base")
    for index, curve in enumerate(UNIQUE_VR_CURVES, start=1):
        ax.plot(voltage, [curve.reactive_power(v) for v in voltage], alpha=0.7, label=f"PV{index}")
    ax.set(title=FIGURE_TITLES["2.17"], xlabel="Voltage (p.u.)", ylabel="Q (p.u. of inverter kVA)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=7)
    _save("2.17", fig, "Reported Table 2.6 settings, re-evaluated with the thesis droop equation.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for case in cases:
        subset = days90[days90["case"] == case]
        axes[0].plot(subset["day"], subset["bus_47_voltage_pu"], label=case)
    axes[0].set(title="Bus 47 voltage", xlabel="Day", ylabel="Voltage (p.u.)")
    axes[0].grid(alpha=0.25)
    grouped = [days90.loc[days90["case"] == case, "mean_voltage_pu"] for case in cases]
    axes[1].boxplot(grouped, tick_labels=cases)
    axes[1].set(title="Feeder-wide voltage distribution", ylabel="Voltage (p.u.)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.suptitle(FIGURE_TITLES["2.18"])
    axes[0].legend(fontsize=7)
    _save("2.18", fig, note)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, pv in zip(axes.flat, ("PV1", "PV5", "PV7", "PV10"), strict=True):
        ax.plot(unique["day"], unique[f"{pv}_p_kw"], label="P (kW)")
        ax.plot(unique["day"], unique[f"{pv}_q_kvar"], label="Q (kvar)")
        ax.set(title=pv, ylabel="Power")
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Day")
    axes[1, 1].set_xlabel("Day")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(FIGURE_TITLES["2.19"])
    _save("2.19", fig, note)

    qcols = [f"{site.name}_q_kvar" for site in PV_SITES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, cols, title in zip(
        axes,
        (qcols[:5], qcols[5:]),
        ("DER reactive outputs 1-5", "DER reactive outputs 6-10"),
        strict=True,
    ):
        corr = unique[cols].corr()
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set(title=title, xticks=range(len(cols)), yticks=range(len(cols)))
        ax.set_xticklabels([c.split("_")[0] for c in cols], rotation=45)
        ax.set_yticklabels([c.split("_")[0] for c in cols])
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.suptitle(FIGURE_TITLES["2.20"])
    _save("2.20", fig, "Pearson correlations computed from simulated 90-day DER reactive-power traces.")

    high_pv = high_pv.copy()
    high_pv["day"] = np.arange(len(high_pv)) / 24.0
    return high_pv


def _plot_gp_figures(qsts: pd.DataFrame) -> None:
    data = _make_gp_experiment(qsts)
    unique, x, y, target_columns, train_indices, test_indices, scaler, models, prediction, uncertainty = data
    source = "Gaussian-process surrogate trained/tested on OpenDSS IEEE 123-bus QSTS measurements."
    daily = 24
    chosen = test_indices[: min(daily, len(test_indices))]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.arange(len(chosen)), y[chosen, 0], "o-", label="OpenDSS bus 37")
    ax.plot(np.arange(len(chosen)), prediction[chosen, 0], "s--", label="GP estimate")
    ax.set(title=FIGURE_TITLES["3.3"], xlabel="Hourly sample", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("3.3", fig, source)

    rng = np.random.default_rng(7)
    order = rng.permutation(train_indices)
    sizes = [size for size in (24, 48, 96, 192, 320) if size <= len(order)]
    errors = np.zeros((len(sizes), 3))
    for size_idx, size in enumerate(sizes):
        subset = order[:size]
        local_scaler, local_models = _fit_multi_gp(x, y, subset)
        validation = np.setdiff1d(test_indices[:256], subset)
        local_prediction, _ = _predict_multi_gp(local_scaler, local_models, x[validation])
        errors[size_idx] = np.mean(np.abs(y[validation, :3] - local_prediction), axis=0)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for index, label in enumerate(("Bus 37", "Bus 47", "Bus 66")):
        ax.plot(sizes, errors[:, index], marker="o", label=label)
    ax.set(title=FIGURE_TITLES["3.4"], xlabel="GP training samples", ylabel="Mean absolute error (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("3.4", fig, source)

    chosen2 = test_indices[-min(daily, len(test_indices)) :]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.arange(len(chosen2)), y[chosen2, 1], "o-", label="OpenDSS bus 47")
    ax.plot(np.arange(len(chosen2)), prediction[chosen2, 1], "s--", label="GP estimate")
    ax.set(title=FIGURE_TITLES["3.5"], xlabel="Hourly sample", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("3.5", fig, source)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for col, label in enumerate(("Bus 37", "Bus 47", "Bus 66")):
        ax.plot(np.arange(len(chosen)), y[chosen, col], marker="o", label=f"{label} measured")
        ax.plot(np.arange(len(chosen)), prediction[chosen, col], linestyle="--", label=f"{label} GP")
    ax.set(title=FIGURE_TITLES["3.6"], xlabel="Hourly sample", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    _save("3.6", fig, source + " Three monitored buses substitute for unavailable 3-phase/8500-node traces.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.arange(len(chosen)), y[chosen, 2], "o-", label="IEEE 123-bus OpenDSS")
    ax.plot(np.arange(len(chosen)), prediction[chosen, 2], "s--", label="GP estimate")
    ax.set(title=FIGURE_TITLES["3.7"], xlabel="Hourly sample", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("3.7", fig, source + " IEEE 123-bus substitute; the 8500-node case is unavailable.")

    q_columns = [f"{site.name}_q_kvar" for site in PV_SITES]
    q_correlation = unique[q_columns].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(8, 6.4))
    image = ax.imshow(q_correlation, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(title=FIGURE_TITLES["3.8"], xticks=range(len(PV_SITES)), yticks=range(len(PV_SITES)))
    ax.set_xticklabels([site.name for site in PV_SITES], rotation=45, ha="right")
    ax.set_yticklabels([site.name for site in PV_SITES])
    for row in range(q_correlation.shape[0]):
        for column in range(q_correlation.shape[1]):
            ax.text(column, row, f"{q_correlation[row, column]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(image, ax=ax, label="Reactive-power correlation")
    _save("3.8", fig, source + " Empirical DER reactive-power correlation, not original CMOGP weights.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.arange(len(chosen)), prediction[chosen, 0], label="GP mean")
    ax.fill_between(
        np.arange(len(chosen)),
        prediction[chosen, 0] - 1.96 * uncertainty[chosen, 0],
        prediction[chosen, 0] + 1.96 * uncertainty[chosen, 0],
        alpha=0.25,
        label="95% confidence",
    )
    ax.plot(np.arange(len(chosen)), y[chosen, 0], color="black", alpha=0.7, label="OpenDSS")
    ax.set(title=FIGURE_TITLES["3.9"], xlabel="Hourly sample", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("3.9", fig, source)

    evaluation = test_indices[: min(1000, len(test_indices))]
    absolute_errors = np.abs(y[evaluation] - prediction[evaluation])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.boxplot([absolute_errors[:, i] for i in range(3)], tick_labels=("Bus 37", "Bus 47", "Bus 66"))
    ax.set(title=FIGURE_TITLES["3.10"], ylabel="Absolute voltage prediction error (p.u.)")
    ax.grid(axis="y", alpha=0.25)
    _save("3.10", fig, source + f" Evaluation uses {len(evaluation)} held-out hourly samples.")

    first = unique.iloc[: 5 * 24]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(first["timestamp"], first["bus_47_voltage_pu"], color="tab:blue")
    axes[0].set(ylabel="Bus 47 voltage (p.u.)")
    axes[1].plot(first["timestamp"], first["PV1_p_kw"], color="tab:orange", label="PV1 active power")
    axes[1].plot(first["timestamp"], first["PV1_q_kvar"], color="tab:green", label="PV1 reactive power")
    axes[1].set(xlabel="Timestamp", ylabel="Power (kW / kvar)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(FIGURE_TITLES["3.11"])
    _save("3.11", fig, source + " Five consecutive hourly days; PPOF/MPOPF optimization is not reimplemented.")

    pv_columns = [f"{site.name}_p_kw" for site in PV_SITES]
    pv_total = unique[pv_columns].sum(axis=1).to_numpy(dtype=float)[: 5 * 24]
    assumed_load_kw = 100.0
    max_power_kw = 50.0
    capacity_kwh = 200.0
    state_of_charge = [50.0]
    for power in pv_total:
        net = power - assumed_load_kw
        if net >= 0:
            next_soc = state_of_charge[-1] + min(net, max_power_kw) * 0.95
        else:
            next_soc = state_of_charge[-1] - min(-net, max_power_kw) / 0.95
        state_of_charge.append(float(np.clip(next_soc, 0.0, capacity_kwh)))
    soc_percent = np.asarray(state_of_charge) / capacity_kwh * 100.0
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.arange(len(soc_percent)), soc_percent, marker=".", linewidth=1)
    ax.set(title=FIGURE_TITLES["3.12"], xlabel="Hourly sample", ylabel="Battery state of charge (%)", ylim=(0, 100))
    ax.grid(alpha=0.25)
    _save(
        "3.12",
        fig,
        source + " 200-kWh/50-kW battery, 100-kW assumed load, 95% efficiency; SOC is a scenario simulation.",
    )


def _plot_distribution_and_monitoring(qsts: pd.DataFrame, high_pv: pd.DataFrame, a2c: dict[float, pd.DataFrame]) -> None:
    cases = ("Base", "Global A2C", "Unique A2C")
    q30 = qsts[qsts["day"] < 30].copy()
    unique = q30[q30["case"] == "Unique A2C"].reset_index(drop=True)
    sensor_columns = [f"bus_{site.bus}_voltage_pu" for site in PV_SITES]
    true_values = unique[sensor_columns].to_numpy(dtype=float)
    rng = np.random.default_rng(2026)
    attack = np.zeros_like(true_values)
    attack[:, [0, 4, 8]] = np.column_stack(
        (
            0.025 * np.sin(np.arange(len(true_values)) / 18),
            -0.03 * np.cos(np.arange(len(true_values)) / 23),
            0.04 * np.sin(np.arange(len(true_values)) / 11),
        )
    )
    attacked = true_values + attack
    day = unique["day"].to_numpy(dtype=float)
    reward_true = -np.mean((true_values - 1.0) ** 2, axis=1)
    reward_observed = -np.mean((attacked - 1.0) ** 2, axis=1)

    def plot_voltage_case(number: str, case: str, case_label: str, note: str) -> None:
        subset = q30[q30["case"] == case]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(subset["day"], subset["mean_voltage_pu"], label="Feeder mean")
        ax.plot(subset["day"], subset["bus_47_voltage_pu"], label="Bus 47")
        ax.plot(subset["day"], subset["bus_66_voltage_pu"], label="Bus 66")
        ax.set(title=f"{FIGURE_TITLES[number]} — {case_label}", xlabel="Day", ylabel="Voltage (p.u.)")
        ax.grid(alpha=0.25)
        ax.legend()
        _save(number, fig, note)

    for case, rewards_number, voltage_number, label in (
        ("Base", "4.7", "4.8", "legacy/base"),
        ("Global A2C", "4.9", "4.10", "dynamic loading/global controller"),
    ):
        subset = q30[q30["case"] == case]
        reward = -(subset["mean_voltage_pu"].to_numpy() - 1.0) ** 2
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(subset["day"], reward)
        ax.set(title=FIGURE_TITLES[rewards_number], xlabel="Day", ylabel="Voltage-deviation reward")
        ax.grid(alpha=0.25)
        _save(rewards_number, fig, "OpenDSS QSTS 30-day subset; reward computed as negative squared voltage deviation.")
        plot_voltage_case(voltage_number, case, label, "OpenDSS QSTS 30-day subset, public 2006 profiles.")

    sample_idx = int(np.argmax(np.std(true_values, axis=1)))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    indices = np.arange(1, len(PV_SITES) + 1)
    ax.plot(indices, true_values[sample_idx], "o-", label="True OpenDSS voltage")
    ax.plot(indices, attacked[sample_idx], "x--", label="Corrupted telemetry")
    ax.set(title=FIGURE_TITLES["4.11"], xlabel="PV-site meter index", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("4.11", fig, "Ten simulated DER-bus voltage measurements with a deterministic telemetry FDI scenario.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(day, reward_true, label="True-state reward")
    ax.plot(day, reward_observed, label="Attacked observation reward", alpha=0.85)
    ax.set(title=FIGURE_TITLES["4.12"], xlabel="Day", ylabel="Observed voltage-deviation reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("4.12", fig, "Telemetry-only FDI applied to OpenDSS 30-day trace; no original attack checkpoint.")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for index in (0, 4, 8):
        ax.plot(day, true_values[:, index], linewidth=1, label=f"Meter {index + 1} true")
        ax.plot(day, attacked[:, index], linestyle="--", linewidth=0.9, label=f"Meter {index + 1} observed")
    ax.set(title=FIGURE_TITLES["4.13"], xlabel="Day", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=7)
    _save("4.13", fig, "OpenDSS 30-day voltages with simulated FDI telemetry offsets.")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for index in range(true_values.shape[1]):
        ax.plot(day, true_values[:, index], linewidth=0.8, alpha=0.7, label=f"Meter {index + 1}")
    ax.set(title=FIGURE_TITLES["4.14"], xlabel="Day", ylabel="True voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=7)
    _save("4.14", fig, "True simulated OpenDSS voltage measurements for ten DER-bus sensors.")

    worst = true_values.copy()
    worst[:, [0, 4, 8]] += np.array([0.05, -0.05, 0.05])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for index in (0, 4, 8):
        ax.plot(day, worst[:, index], label=f"Meter {index + 1} worst-case observed")
    ax.set(title=FIGURE_TITLES["4.15"], xlabel="Day", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("4.15", fig, "Bounded +/-0.05 p.u. stress attack applied to selected simulated meters.")

    base = qsts[(qsts["case"] == "Unique A2C") & (qsts["day"] < 30)]
    high_pv = high_pv.iloc[: len(base)].copy()
    high_reward = -(high_pv["mean_voltage_pu"].to_numpy() - 1.0) ** 2
    base_reward = -(base["mean_voltage_pu"].to_numpy() - 1.0) ** 2
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(base["day"], base_reward, label="1.0x PV")
    ax.plot(high_pv["day"], high_reward, label="1.5x PV")
    ax.set(title=FIGURE_TITLES["4.16"], xlabel="Day", ylabel="Voltage-deviation reward")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("4.16", fig, "OpenDSS QSTS comparison; PV nameplate and kVA scaled to 1.5x for the intervention.")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(base["day"], base["bus_47_voltage_pu"], label="1.0x PV, bus 47")
    ax.plot(high_pv["day"], high_pv["bus_47_voltage_pu"], label="1.5x PV, bus 47")
    ax.plot(base["day"], base["bus_66_voltage_pu"], label="1.0x PV, bus 66", alpha=0.7)
    ax.plot(high_pv["day"], high_pv["bus_66_voltage_pu"], label="1.5x PV, bus 66", alpha=0.7)
    ax.set(title=FIGURE_TITLES["4.17"], xlabel="Day", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save("4.17", fig, "OpenDSS QSTS voltage profiles for base and 1.5x PV nameplate scenarios.")

    meter = true_values[:, 0]
    sample = meter[: min(24 * 5, len(meter))]
    noisy = sample + rng.normal(0.0, 0.012, size=len(sample))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(np.arange(len(sample)), sample, label="Clean OpenDSS voltage")
    ax.plot(np.arange(len(sample)), noisy, label="Noisy meter sample")
    ax.set(title=FIGURE_TITLES["4.18"], xlabel="Hourly sample", ylabel="Voltage (p.u.)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save("4.18", fig, "Clean signal from OpenDSS DER-bus voltages; Gaussian sensor noise sigma=0.012 p.u.")

    samples = true_values
    sigmas = np.tile(np.array([0.002, 0.005, 0.01, 0.02, 0.04]), int(np.ceil(len(samples) / 5)))[: len(samples)]
    noisy_samples = samples + rng.normal(size=samples.shape) * sigmas[:, None]
    noise_residuals = noisy_samples - samples
    residual_features = np.column_stack(
        (
            np.mean(np.abs(noise_residuals), axis=1),
            np.std(noise_residuals, axis=1),
            np.max(np.abs(noise_residuals), axis=1),
        )
    )
    labels = (sigmas >= 0.02).astype(int)
    split = int(len(samples) * 0.7)
    feature_scaler = StandardScaler().fit(residual_features[:split])
    standardized_features = feature_scaler.transform(residual_features)
    classifier = GaussianProcessClassifier(
        kernel=1.0 * RBF(length_scale=1.0),
        random_state=42,
        optimizer=None,
    )
    classifier.fit(standardized_features[:split], labels[:split])
    probability = classifier.predict_proba(standardized_features[split:])[:, 1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for sigma in np.unique(sigmas):
        mask = sigmas[split:] == sigma
        if np.any(mask):
            ax.scatter(np.full(mask.sum(), sigma), probability[mask], label=f"sigma={sigma:g}", alpha=0.7)
    ax.axhline(0.5, color="black", linestyle="--", label="Classifier threshold")
    ax.set(title=FIGURE_TITLES["4.19"], xlabel="Injected noise standard deviation (p.u.)", ylabel="GP out-of-distribution probability", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    _save("4.19", fig, "GP classifier trained on simulated ten-meter voltage vectors with labeled Gaussian noise.")

    test_features = standardized_features[split : split + 20]
    test_probability = classifier.predict_proba(test_features)
    predicted = (test_probability[:, 1] >= 0.5).astype(int)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].imshow(noisy_samples[split : split + 20].T, aspect="auto", cmap="viridis")
    axes[0].set(ylabel="Meter index", title="Held-out noisy voltage vectors")
    axes[1].bar(np.arange(len(predicted)), test_probability[:, 1], color=np.where(predicted, "tab:red", "tab:blue"))
    axes[1].set(title="GP OOD probability / prediction", xlabel="Test sample", ylabel="OOD probability", ylim=(0, 1))
    axes[1].axhline(0.5, color="black", linestyle="--")
    _save("4.21", fig, "Held-out samples scored by a GP classifier trained on simulated voltage and noise data.")


def _generate_all(training_steps: int, refresh_qsts: bool) -> None:
    _prepare_output()
    global _FIGURE_PROVENANCE
    _FIGURE_PROVENANCE = {}
    dqn, dqn_episode, architectures, a2c, case2, algorithms = _train_public_agents(training_steps)
    qsts, high_pv = _load_qsts(refresh_qsts)
    _plot_training_figures(dqn, dqn_episode, architectures, a2c, case2, algorithms)
    high_pv = _plot_static_and_qsts(qsts, high_pv)
    _plot_gp_figures(qsts)
    _plot_distribution_and_monitoring(qsts, high_pv, a2c)

    missing = set(FIGURE_NUMBERS) - set(_FIGURE_PROVENANCE)
    if missing:
        raise RuntimeError(f"No experiment output was generated for figures: {sorted(missing)}")
    rows = [
        {
            "figure": f"Figure {number}",
            "title": FIGURE_TITLES[number],
            "image": f"Figure_{number.replace('.', '_')}.png",
            "provenance": _FIGURE_PROVENANCE[number],
        }
        for number in FIGURE_NUMBERS
    ]
    manifest = pd.DataFrame(rows)
    manifest.to_csv(FIGURE_DIR / "figure_manifest.csv", index=False)
    parent_manifest_path = FIGURE_DIR.parent / "figure_manifest.csv"
    if parent_manifest_path.is_file():
        parent_manifest = pd.read_csv(parent_manifest_path)
        if "historical_proxy_file" not in parent_manifest:
            parent_manifest["historical_proxy_file"] = parent_manifest["image_file"]
        current_files = {
            f"Figure {number}": f"experiment_generated/Figure_{number.replace('.', '_')}.png"
            for number in FIGURE_NUMBERS
        }
        parent_manifest["image_file"] = parent_manifest["figure"].map(current_files)
        parent_manifest["image_type"] = "public_data_experiment_reimplementation"
        parent_manifest["reproduction_status"] = "public_data_method_reimplementation"
        parent_manifest["code_generated_replot"] = parent_manifest["image_file"]
        parent_manifest.to_csv(parent_manifest_path, index=False)
    pngs = sorted(FIGURE_DIR.glob("Figure_*.png"))
    if len(pngs) != 48:
        raise RuntimeError(f"Expected 48 figure PNGs, generated {len(pngs)}")
    (FIGURE_DIR / "README.txt").write_text(
        "48 figure-numbered PNGs generated from public-data experiments and thesis-reported settings.\n"
        "These are method-based reimplementations, not exact reproductions of the unavailable original checkpoints.\n"
        "OpenDSS runs use public 2006 hourly feeder profiles; DRL training uses reduced budgets.\n"
        "IEEE 8500-node, 15-second NSRDB, original attack traces, and MPOPF checkpoints were unavailable.\n"
        "See figure_manifest.csv for per-figure provenance. Re-run with:\n"
        "python3 scripts/generate_48_experiment_figures.py\n"
    )
    summary = {
        "figure_count": len(pngs),
        "image_directory": str(FIGURE_DIR),
        "training_steps_per_agent": training_steps,
        "source_data": "Public DSS-Gymnasium 2006 profiles and local IEEE OpenDSS feeder models",
        "caveats": [
            "Public-data method reimplementations are not original thesis traces or checkpoints.",
            "Several plots use explicit substitutions where original experiment data/models are absent.",
            "Figure 2.1 is an approximate digitization of the thesis source chart.",
            "Figures 3.7, 3.11, and 3.12 use IEEE 123-bus/assumed storage substitutes, not original 8500-node MPOPF outputs.",
        ],
    }
    (FIGURE_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Generated {len(pngs)} figures in {FIGURE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 48 public-data figure reimplementations.")
    parser.add_argument("--training-steps", type=int, default=512)
    parser.add_argument("--refresh-qsts", action="store_true")
    args = parser.parse_args()
    if args.training_steps < 256:
        parser.error("--training-steps must be at least 256 for the configured DQN warm-up")
    _generate_all(args.training_steps, args.refresh_qsts)


if __name__ == "__main__":
    main()
