from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from opendssdirect import dss

from safe_grid_rl.droop import DroopCurve


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "feeder" / "123Bus" / "IEEE123Master.dss"

PVS = [
    ("PV1", "37", 1),
    ("PV2", "47", 3),
    ("PV3", "66", 1),
    ("PV4", "71", 1),
    ("PV5", "82", 3),
    ("PV6", "83", 3),
    ("PV7", "65", 3),
    ("PV8", "96", 1),
    ("PV9", "49", 3),
    ("PV10", "61", 3),
]

PDF_UNIQUE = [
    (0.962, 0.983, 1.002, 1.026),
    (0.964, 0.984, 1.018, 1.038),
    (0.975, 0.997, 1.003, 1.029),
    (0.955, 0.981, 1.017, 1.040),
    (0.975, 0.996, 1.011, 1.032),
    (0.961, 0.981, 1.020, 1.040),
    (0.977, 0.998, 1.008, 1.035),
    (0.971, 0.993, 1.020, 1.047),
    (0.953, 0.986, 1.009, 1.040),
    (0.964, 0.985, 1.017, 1.044),
]

BASE = (0.92, 0.98, 1.02, 1.08)

PDF_TABLE_2_7 = {
    "Base": {"loss_pu": 0.4274, "regulation_pct": 97.68, "mean_voltage_pu": 0.977},
    "Global": {"loss_pu": 0.4537, "regulation_pct": 97.4, "mean_voltage_pu": 0.975},
    "Unique": {"loss_pu": 0.3654, "regulation_pct": 98.23, "mean_voltage_pu": 0.983},
    "Unique + VR": {"loss_pu": 0.3709, "regulation_pct": 99.58, "mean_voltage_pu": 0.996},
}


def reset_circuit(load_multiplier: float = 1.25):
    dss.Command("ClearAll")
    dss.Command(f"Redirect '{MASTER}'")
    dss.Command("Set ControlMode=OFF")
    dss.Command(f"Set LoadMult={load_multiplier}")

    for name, bus, phases in PVS:
        kv = 2.4 if phases == 1 else 4.16
        kvar = 66.0 if phases == 1 else 198.0
        dss.Command(
            f"New PVSystem.{name} phases={phases} bus1={bus} "
            f"kV={kv} kVA={kvar / 0.44} Pmpp={kvar / 0.44} "
            f"conn=wye %cutin=0.05 %cutout=0.05 "
            f"kvarMax={kvar} kvarMaxAbs={kvar}"
        )
    dss.Command("Solve")


def bus_voltage(bus: str) -> float:
    dss.Circuit.SetActiveBus(bus)
    values = dss.Bus.PuVoltage()
    if not values:
        return 1.0
    magnitudes = np.sqrt(np.asarray(values[0::2]) ** 2 + np.asarray(values[1::2]) ** 2)
    return float(np.mean(magnitudes))


def all_bus_voltages() -> np.ndarray:
    voltages = dss.Circuit.AllBusMagPu()
    return np.asarray(voltages, dtype=float)


def losses_kw() -> float:
    losses = dss.Circuit.Losses()
    return float(losses[0]) / 1000.0


def apply_droops(curves: list[DroopCurve]):
    for (name, bus, _), curve in zip(PVS, curves):
        voltage = bus_voltage(bus)
        q_pu = curve.reactive_power(voltage)
        s_kva = 66.0 / 0.44
        kvar = float(q_pu * s_kva)
        dss.PVsystems.Name(name)
        dss.PVsystems.kvar(kvar)


def evaluate(curves: list[DroopCurve], samples: int = 30):
    rng = np.random.default_rng(42)
    voltage_samples = []
    loss_samples = []
    violations = 0

    for _ in range(samples):
        load_multiplier = float(rng.uniform(1.05, 1.25))
        reset_circuit(load_multiplier)
        apply_droops(curves)
        dss.Command("Solve")

        voltages = all_bus_voltages()
        finite = voltages[np.isfinite(voltages) & (voltages > 0.5)]
        voltage_samples.append(float(np.mean(finite)))
        violations += int(np.count_nonzero(finite < 0.95) + np.count_nonzero(finite > 1.05))
        loss_samples.append(losses_kw())

    return {
        "mean_voltage_pu": float(np.mean(voltage_samples)),
        "mean_loss_kw": float(np.mean(loss_samples)),
        "voltage_violation_observations": violations,
        "baseline_curves_compliant": all(c.validate() for c in curves),
        "voltage_samples_pu": voltage_samples,
        "loss_samples_kw": loss_samples,
    }


def generate_plots(base: dict, unique: dict, loss_reduction_pct: float):
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(
        [base["voltage_samples_pu"], unique["voltage_samples_pu"]],
        tick_labels=["Base droop", "Unique droop"],
        showmeans=True,
    )
    ax.axhline(0.977, color="tab:blue", linestyle="--", label="PDF base mean: 0.977")
    ax.axhline(0.983, color="tab:orange", linestyle=":", label="PDF unique mean: 0.983")
    ax.set_ylabel("Mean feeder voltage (p.u.)")
    ax.set_title("IEEE 123-bus voltage: 30 randomized static-load samples")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "voltage_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(
        [base["loss_samples_kw"], unique["loss_samples_kw"]],
        tick_labels=["Base droop", "Unique droop"],
        showmeans=True,
    )
    ax.set_ylabel("Active losses (kW)")
    ax.set_title("OpenDSS losses across 30 randomized static-load samples")
    ax.text(
        0.02,
        0.02,
        "PDF reports losses in p.u.; not plotted here because its base is not established.",
        transform=ax.transAxes,
        fontsize=8,
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "loss_samples.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["PDF table", "PDF narrative", "Code randomized samples"]
    values = [14.51, 10.0, loss_reduction_pct]
    bars = ax.bar(labels, values, color=["tab:blue", "tab:gray", "tab:orange"])
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_ylabel("Loss reduction (%)")
    ax.set_title("Loss-reduction comparison (reported percentages)")
    ax.set_ylim(0, max(values) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "loss_reduction_comparison.png", dpi=160)
    plt.close(fig)

    cases = list(PDF_TABLE_2_7)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    metrics = [
        ("loss_pu", "Total active losses (p.u.)", ".4f"),
        ("mean_voltage_pu", "Average bus voltage (p.u.)", ".3f"),
        ("regulation_pct", "Voltage regulation (%)", ".2f"),
    ]
    for ax, (key, label, value_format) in zip(axes, metrics):
        values = [PDF_TABLE_2_7[case][key] for case in cases]
        bars = ax.bar(cases, values, color=["#4c78a8", "#f58518", "#54a24b", "#e45756"])
        ax.bar_label(bars, fmt=f"%{value_format}", padding=3, fontsize=8)
        ax.set_title(label)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.25)
    figure.suptitle("Thesis Table 2.7 — reported 30-day evaluation results")
    figure.text(
        0.5,
        0.01,
        "Replotted from the PDF table; these are reported values, not this script's simulation output.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.92))
    figure.savefig(output / "thesis_table_2_7.png", dpi=160)
    plt.close(figure)


def main():
    base_curves = [DroopCurve(*BASE, 0.44) for _ in PVS]
    unique_curves = [DroopCurve(*curve, 0.44) for curve in PDF_UNIQUE]

    base = evaluate(base_curves)
    unique = evaluate(unique_curves)
    loss_reduction_pct = (
        (base["mean_loss_kw"] - unique["mean_loss_kw"]) / base["mean_loss_kw"] * 100
    )
    generate_plots(base, unique, loss_reduction_pct)

    result = {
        "backend": "OpenDSSDirect",
        "feeder": "IEEE 123-bus",
        "pdf_metrics": {
            "table_2_7": PDF_TABLE_2_7,
            "unique_loss_reduction_pct_from_table": 14.51,
            "unique_loss_reduction_pct_from_narrative": 10.0,
            "unique_zero_infractions": True,
        },
        "code_metrics": {
            "base": {key: value for key, value in base.items() if not key.endswith("_samples_pu") and not key.endswith("_samples_kw")},
            "unique": {key: value for key, value in unique.items() if not key.endswith("_samples_pu") and not key.endswith("_samples_kw")},
            "unique_loss_reduction_pct": float(loss_reduction_pct),
        },
    }
    rendered = json.dumps(result, indent=2)
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "thesis_comparison.json").write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
