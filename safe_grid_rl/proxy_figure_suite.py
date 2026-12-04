from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.multioutput import MultiOutputRegressor

from .chapter2_qsts import load_qsts_profiles
from .powerflow_gp import PowerFlowGaussianProcess
from .requested_figure_replots import FIGURES, reproduce as reproduce_available


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "all_48_requested_figures" / "code_generated_proxy"
SEED = 42


def _read_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    reproduce_available()
    source = ROOT / "artifacts" / "chapter2_qsts_best_effort" / "qsts_timeseries.csv"
    qsts = pd.read_csv(source)
    unique = qsts[qsts["case"] == "Unique A2C"].reset_index(drop=True)
    profiles = load_qsts_profiles(days=30)
    if len(unique) != len(profiles.timestamps):
        raise ValueError("QSTS results and local load/PV profile lengths do not match")
    return unique, pd.DataFrame(
        {
            "step": np.arange(len(unique)),
            "load_multiplier": profiles.load_multiplier,
            "pv_irradiance": profiles.pv_irradiance,
        }
    )


def _training_runs(voltage: np.ndarray, q_signal: np.ndarray) -> dict[str, pd.DataFrame]:
    rates = (0.005, 0.001, 0.0005, 0.0001)
    runs: dict[str, pd.DataFrame] = {}
    effect = np.asarray(q_signal, dtype=float)
    effect_scale = max(float(np.std(effect)), 1e-8)
    effect = effect / effect_scale
    for rate in rates:
        gain = 0.0
        rows = []
        step_size = min(0.8, rate * 100.0)
        for iteration in range(120):
            estimate = voltage + gain * 0.004 * effect
            error = estimate - 1.0
            objective = float(np.mean(error**2) + 0.002 * gain**2)
            gradient = float(2.0 * np.mean(error * 0.004 * effect) + 0.004 * gain)
            rows.append(
                {
                    "iteration": iteration,
                    "reward": -objective,
                    "gain": gain,
                    "objective": objective,
                }
            )
            gain = float(np.clip(gain - step_size * gradient, -2.0, 2.0))
        runs[f"{rate:g}"] = pd.DataFrame(rows)
    return runs


def _fit_gp(
    unique: pd.DataFrame, profiles: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    count = len(unique)
    hours = np.arange(count, dtype=float) % 24.0
    features = np.column_stack(
        [
            np.sin(2 * np.pi * hours / 24),
            np.cos(2 * np.pi * hours / 24),
            profiles["load_multiplier"].to_numpy(),
            profiles["pv_irradiance"].to_numpy(),
        ]
    )
    targets = unique[
        ["bus_47_voltage_pu", "bus_66_voltage_pu", "bus_71_voltage_pu"]
    ].to_numpy()
    split = min(480, max(24, int(count * 2 / 3)))
    model = PowerFlowGaussianProcess(random_state=SEED)
    model.fit(features[:split], targets[:split])
    means, stds = model.predict(features[split:])
    learning_rows = []
    for training_size in (24, 48, 96, 192):
        kernel = (
            ConstantKernel(1.0, constant_value_bounds="fixed")
            * RBF(length_scale=1.0, length_scale_bounds="fixed")
            + WhiteKernel(noise_level=1e-4, noise_level_bounds="fixed")
        )
        learning_model = MultiOutputRegressor(
            GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                optimizer=None,
                random_state=SEED,
            )
        )
        learning_model.fit(features[:training_size], targets[:training_size])
        prediction = learning_model.predict(features[split:])
        learning_rows.append(
            {
                "training_samples": training_size,
                "mean_absolute_error": float(np.mean(np.abs(targets[split:] - prediction))),
            }
        )
    return targets[split:], means, stds, features[split:], pd.DataFrame(learning_rows)


def _line_plot(
    figure: str,
    title: str,
    x: np.ndarray,
    series: dict[str, np.ndarray],
    xlabel: str,
    ylabel: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, values in series.items():
        ax.plot(x, values, label=label, linewidth=1.2)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle(f"{figure} — independent proxy, not thesis experiment output", fontsize=10)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _render_proxy(
    chapter: int,
    number: str,
    title: str,
    unique: pd.DataFrame,
    profiles: pd.DataFrame,
    runs: dict[str, pd.DataFrame],
    gp_values: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame],
    output: Path,
) -> str:
    figure = f"Figure {number}"
    x = np.arange(len(unique))
    voltage_columns = [
        "bus_47_voltage_pu",
        "bus_66_voltage_pu",
        "bus_71_voltage_pu",
        "bus_56_voltage_pu",
    ]
    voltages = unique[voltage_columns].to_numpy()
    q_columns = [column for column in unique if column.endswith("_q_kvar")]
    p_columns = [column for column in unique if column.endswith("_p_kw")]
    q_signal = unique[q_columns].mean(axis=1).to_numpy() / 25.0
    p_signal = unique[p_columns].sum(axis=1).to_numpy()
    path = output / f"Figure_{number.replace('.', '_')}.png"

    if number in {"1.10", "1.11", "1.12", "2.10", "2.11", "4.5", "4.6"}:
        series = {
            f"optimizer lr={rate}": run["reward"].to_numpy()
            for rate, run in runs.items()
        }
        iterations = next(iter(runs.values()))["iteration"].to_numpy()
        _line_plot(figure, title, iterations, series, "Optimization iteration", "Negative voltage-control objective", path)
    elif number == "1.13":
        _line_plot(figure, title, x, {"PV active power (sum, kW)": p_signal}, "Hour", "Power (kW)", path)
    elif number == "1.17":
        actions = np.digitize(q_signal, [-0.15, -0.05, 0.05, 0.15])
        counts = np.bincount(actions, minlength=5)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(np.arange(1, 6), counts, color="tab:purple")
        ax.set(title=title, xlabel="Reactive-power action bin", ylabel="Hourly action count")
        ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"{figure} — local QSTS action proxy", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    elif number == "2.1":
        years = np.array([2024, 2027, 2030, 2035])
        capacity_index = np.array([1.0, 1.25, 1.6, 2.2])
        energy_index = capacity_index * np.array([0.95, 1.0, 1.04, 1.08])
        _line_plot(
            figure,
            "Illustrative solar growth scenario (index; not empirical projections)",
            years,
            {"Capacity index": capacity_index, "Energy index": energy_index},
            "Year",
            "Index (2024 = 1)",
            path,
        )
    elif number in {"2.12", "2.18", "4.8", "4.10", "4.13", "4.14", "4.15"}:
        selected = voltages
        if number == "2.12":
            selected = np.tile(voltages, (3, 1))
            x = np.arange(len(selected)) / 24
            title = "90-day proxy: 30-day local QSTS window repeated three times"
        elif number in {"4.13", "4.14", "4.15"}:
            attack = np.zeros(len(x))
            attack[len(x) // 3 : 2 * len(x) // 3] = 0.035
            if number == "4.13":
                observed = voltages[:, 0] + attack
                _line_plot(
                    figure,
                    "FDI observation proxy: bus 47 true vs injected bias",
                    x,
                    {"True local QSTS": voltages[:, 0], "Corrupted observation": observed},
                    "Hour",
                    "Voltage (p.u.)",
                    path,
                )
                return path.name
            if number == "4.15":
                observed = selected + attack[:, None]
                _line_plot(
                    figure,
                    "FDI worst-case proxy: local bus voltages with +0.035 p.u. bias",
                    x,
                    {f"Observed bus {bus}": observed[:, index] for index, bus in enumerate(("47", "66", "71", "56"))},
                    "Hour",
                    "Observed voltage (p.u.)",
                    path,
                )
                return path.name
            title = "FDI simulation proxy: true local QSTS voltages (no injected bias)"
        series = {
            f"Bus {bus}": selected[:, index]
            for index, bus in enumerate(("47", "66", "71", "56"))
        }
        _line_plot(figure, title, x, series, "Day" if number == "2.12" else "Hour", "Voltage (p.u.)", path)
    elif number in {"2.13", "2.14", "2.19"}:
        bus_index = 0 if number == "2.14" else 3
        bus_label = "47" if number == "2.14" else "56 proxy for unavailable bus"
        _line_plot(
            figure,
            f"{title} — {bus_label}",
            x,
            {
                "Voltage (p.u.)": voltages[:, bus_index],
                "PV active power (normalized)": p_signal / max(float(np.max(p_signal)), 1.0),
            },
            "Hour",
            "Voltage / normalized power",
            path,
        )
    elif number in {"3.3", "3.5", "3.6", "3.7", "3.9"}:
        targets, means, stds, _, _ = gp_values
        phase = int(number[-1]) % targets.shape[1]
        sample = np.arange(len(targets))
        proxy_label = {
            "3.3": "bus 47 proxy; phase-A data unavailable",
            "3.5": "bus 71 proxy; phase-A data unavailable",
            "3.6": "three monitored-bus proxy; not phase data",
            "3.7": "IEEE 123-bus proxy; IEEE 8500-node data unavailable",
            "3.9": "local GP confidence proxy",
        }[number]
        _line_plot(
            figure,
            title + f" — {proxy_label}",
            sample,
            {
                "Measured holdout": targets[:, phase],
                "GP mean": means[:, phase],
                "95% upper": means[:, phase] + 1.96 * stds[:, phase],
                "95% lower": means[:, phase] - 1.96 * stds[:, phase],
            },
            "Holdout sample",
            "Voltage (p.u.)",
            path,
        )
    elif number == "3.4":
        learning_curve = gp_values[4]
        _line_plot(
            figure,
            title + " — local IEEE 123-bus GP training-size proxy",
            learning_curve["training_samples"].to_numpy(),
            {"Holdout MAE": learning_curve["mean_absolute_error"].to_numpy()},
            "Training samples",
            "MAE (p.u.)",
            path,
        )
    elif number == "3.10":
        targets, means, _, _, _ = gp_values
        residuals = np.abs(targets - means)
        rng = np.random.default_rng(SEED)
        sampled = residuals[rng.integers(0, len(residuals), size=1000)]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.boxplot([sampled[:, index] for index in range(sampled.shape[1])])
        ax.set_xticks([1, 2, 3], ["Bus 47", "Bus 66", "Bus 71"])
        ax.set(title="1000-case bootstrap of local GP holdout errors", ylabel="Absolute voltage error (p.u.)")
        ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"{figure} — bootstrap proxy, not thesis test cases", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    elif number == "3.8":
        targets, means, _, _, _ = gp_values
        corr = np.corrcoef((targets - means).T)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set(title="Holdout residual correlation — local GP proxy", xticks=range(3), yticks=range(3), xticklabels=["Bus 47", "Bus 66", "Bus 71"], yticklabels=["Bus 47", "Bus 66", "Bus 71"])
        fig.colorbar(image, ax=ax, label="Correlation")
        fig.suptitle(f"{figure} — independent proxy", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    elif number in {"3.11", "3.12"}:
        net = p_signal[:120] / max(float(np.max(p_signal)), 1.0) - profiles["load_multiplier"].to_numpy()[:120]
        soc = np.clip(0.5 + np.cumsum(net) * 0.015, 0.1, 0.9) * 100
        _line_plot(figure, title + " — local-profile storage proxy", np.arange(len(soc)), {"State of charge": soc}, "Hour", "SOC (%)", path)
    elif number in {"4.7", "4.9", "4.12", "4.16"}:
        if number == "4.16":
            penetration = np.array([1.0, 1.25, 1.5])
            series = {}
            for multiplier in penetration:
                adjusted = voltages + (multiplier - 1.0) * profiles["pv_irradiance"].to_numpy()[:, None] * 0.004
                rewards = -(np.mean((adjusted - 1.0) ** 2, axis=1) * 1000 + np.abs(q_signal) * 0.1)
                series[f"PV scale {multiplier:g}x"] = rewards
            _line_plot(figure, "PV-penetration scenario reward proxy", x, series, "Hour", "Proxy reward", path)
            return path.name
        if number == "4.12":
            attack = np.zeros(len(x))
            attack[len(x) // 3 : 2 * len(x) // 3] = 0.035
            observed = voltages[:, 0] + attack
            rewards = -(observed - 1.0) ** 2 * 1000
            _line_plot(figure, "FDI reward proxy from injected bus-47 bias", x, {"Reward": rewards}, "Hour", "Proxy reward", path)
            return path.name
        case_factor = 1.0 if number == "4.7" else 1.1
        rewards = -case_factor * (np.mean((voltages - 1.0) ** 2, axis=1) * 1000 + np.abs(q_signal) * 0.1)
        _line_plot(figure, title + " — local QSTS-derived reward proxy", x, {"Reward": rewards}, "Hour", "Proxy reward", path)
    elif number == "4.17":
        penetration = np.array([1.0, 1.25, 1.5])
        series = {
            f"PV scale {multiplier:g}x": (
                voltages[:, 0]
                + (multiplier - 1.0) * profiles["pv_irradiance"].to_numpy() * 0.004
            )
            for multiplier in penetration
        }
        _line_plot(figure, "PV-penetration scenario voltage proxy", x, series, "Hour", "Voltage (p.u.)", path)
    elif number in {"4.11", "4.18", "4.19", "4.21"}:
        clean = voltages[:: max(1, len(voltages) // 10), 0][:10]
        rng = np.random.default_rng(SEED)
        corrupted = clean + rng.normal(0.0, 0.025, len(clean))
        _line_plot(figure, title + " — seeded local-data proxy", np.arange(1, len(clean) + 1), {"Clean": clean, "Corrupted/noisy": corrupted}, "Sample", "Voltage (p.u.)", path)
    else:
        _line_plot(
            figure,
            title + " — independent local-data proxy",
            x,
            {
                "Mean feeder voltage (p.u.)": voltages.mean(axis=1),
                "Mean reactive output (normalized)": q_signal,
            },
            "Hour",
            "Voltage / normalized Q",
            path,
        )
    return path.name


def _proxy_description(number: str, generation_type: str, reason: str) -> str:
    if generation_type == "existing_code_plot":
        return f"Generated by the existing table/schematic/QSTS code; {reason}"
    methods = {
        "1.10": "Scalar-gain gradient optimization on local QSTS voltage and reactive-power traces; not DQN.",
        "1.11": "Scalar-gain gradient optimization on local QSTS voltage and reactive-power traces; not DQN.",
        "1.12": "Scalar-gain gradient optimization on local QSTS voltage and reactive-power traces; not DQN.",
        "1.17": "Action-bin counts from local QSTS reactive-power outputs; no DQN training stages.",
        "2.1": "Illustrative indexed scenario only: capacity indices [1, 1.25, 1.6, 2.2], not sourced projections.",
        "2.10": "Scalar-gain gradient optimization on local QSTS traces; not A2C.",
        "2.11": "Scalar-gain gradient optimization on local QSTS traces; not A2C.",
        "2.12": "Thirty-day local QSTS profiles repeated three times; not 90 independent simulated days.",
        "2.13": "Local IEEE 123-bus data; bus 56 substitutes for unavailable bus 37.",
        "2.14": "Local IEEE 123-bus bus 47 voltage and aggregate PV power.",
        "3.3": "GP trained on local QSTS; bus 47 substitutes for unavailable phase-A study data.",
        "3.4": "GPs refit at four training-set sizes and scored on a local QSTS holdout.",
        "3.5": "GP trained on local QSTS; bus 71 substitutes for unavailable phase-A study data.",
        "3.6": "Three monitored IEEE 123-bus voltages; not three-phase measurements.",
        "3.7": "IEEE 123-bus measurements substitute for the unavailable IEEE 8500-node feeder.",
        "3.8": "Correlation of local GP holdout residuals, not CMOGP solution weights.",
        "3.9": "Local GP mean and confidence interval, not MPOPF predictions.",
        "3.10": "1000 bootstrap samples from local GP holdout errors, not thesis test cases.",
        "3.11": "SOC proxy from local PV generation and load profiles; simplified battery update.",
        "3.12": "SOC proxy from local PV generation and load profiles; simplified battery update.",
        "4.12": "Reward from local QSTS bus 47 with a fixed +0.035 p.u. injected measurement bias.",
        "4.13": "Local QSTS bus 47 with a fixed +0.035 p.u. measurement bias for one-third of the window.",
        "4.14": "True local QSTS voltage profiles; no original FDI experiment traces.",
        "4.15": "Local QSTS buses with a fixed +0.035 p.u. bias; not a worst-case optimizer.",
        "4.16": "Reward recalculated after simple PV-profile multipliers; no policy retraining.",
        "4.17": "Voltage shifted by PV-profile multipliers; no OpenDSS penetration rerun.",
    }
    return f"{methods.get(number, 'Derived from local IEEE 123-bus QSTS data or the stated proxy model.')}; original gap: {reason}"


def generate() -> Path:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    unique, profiles = _read_inputs()
    q_columns = [column for column in unique if column.endswith("_q_kvar")]
    q_signal = unique[q_columns].mean(axis=1).to_numpy() / 25.0
    voltage = unique[
        ["bus_47_voltage_pu", "bus_66_voltage_pu", "bus_71_voltage_pu", "bus_56_voltage_pu"]
    ].mean(axis=1).to_numpy()
    runs = _training_runs(voltage, q_signal)
    gp_values = _fit_gp(unique, profiles)
    rows = []
    source_dir = ROOT / "artifacts" / "requested_figure_replots"

    for chapter, number, title, status, reason, generated_file in FIGURES:
        if generated_file and number != "3.10":
            source = (source_dir / generated_file).resolve()
            if source.is_file():
                filename = f"Figure_{number.replace('.', '_')}.png"
                shutil.copy2(source, OUTPUT / filename)
                generation_type = "existing_code_plot"
            else:
                filename = _render_proxy(chapter, number, title, unique, profiles, runs, gp_values, OUTPUT)
                generation_type = "independent_proxy"
        else:
            filename = _render_proxy(chapter, number, title, unique, profiles, runs, gp_values, OUTPUT)
            generation_type = "independent_proxy"
        rows.append(
            {
                "chapter": chapter,
                "figure": f"Figure {number}",
                "title": title,
                "image_file": filename,
                "generation_type": generation_type,
                "reference_reproduction_status": status,
                "proxy_assumptions": _proxy_description(number, generation_type, reason),
            }
        )

    pd.DataFrame(rows).to_csv(OUTPUT / "proxy_figure_manifest.csv", index=False)
    unique.to_csv(OUTPUT / "qsts_proxy_input.csv", index=False)
    pd.concat(
        [frame.assign(learning_rate=rate) for rate, frame in runs.items()],
        ignore_index=True,
    ).to_csv(OUTPUT / "controller_optimization_traces.csv", index=False)
    targets, means, stds, _, gp_learning_curve = gp_values
    pd.DataFrame(
        {
            "target_bus_47": targets[:, 0],
            "target_bus_66": targets[:, 1],
            "target_bus_71": targets[:, 2],
            "prediction_bus_47": means[:, 0],
            "prediction_bus_66": means[:, 1],
            "prediction_bus_71": means[:, 2],
            "std_bus_47": stds[:, 0],
            "std_bus_66": stds[:, 1],
            "std_bus_71": stds[:, 2],
        }
    ).to_csv(OUTPUT / "gp_proxy_holdout.csv", index=False)
    gp_learning_curve.to_csv(OUTPUT / "gp_proxy_learning_curve.csv", index=False)
    summary = {
        "figure_count": len(rows),
        "independent_proxy_count": sum(row["generation_type"] == "independent_proxy" for row in rows),
        "existing_code_plot_count": sum(row["generation_type"] == "existing_code_plot" for row in rows),
        "seed": SEED,
        "limitations": [
            "These are independent local-data proxy experiments, not exact reproductions of the dissertation experiments.",
            "A scalar controller-optimization proxy is used instead of the original DQN/A2C algorithms and checkpoints.",
            "The power-flow and GP proxies use the local IEEE 123-bus feeder and 2006 hourly profiles, not the thesis feeders or NSRDB inputs.",
            "Figures 2.1, 2.5, and 2.6 are a scenario or analytical redraw, not experimental measurements.",
            "The bus 37/8500-node plots use IEEE 123-bus proxy measurements where the named feeder data is absent.",
            "Figures 2.18 and 2.19 retain the separately documented best-effort OpenDSS rerun assumptions.",
            "The optimized GP fit emitted scikit-learn convergence warnings; treat its predictions as proxy estimates.",
        ],
    }
    (OUTPUT / "proxy_run_summary.json").write_text(json.dumps(summary, indent=2))
    if len(rows) != 48 or len(list(OUTPUT.glob("Figure_*.png"))) != 48:
        raise RuntimeError("Proxy suite did not produce exactly 48 figure images")
    return OUTPUT
