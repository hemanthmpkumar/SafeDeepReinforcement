from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from opendssdirect import dss

from .droop import DroopCurve


ROOT = Path(__file__).resolve().parents[1]
FEEDER = ROOT / "feeder" / "123Bus"
MASTER = FEEDER / "IEEE123Master.dss"
EXTRACTION_INDEX = ROOT / "WSU_Dissertation_TeX" / "extraction_index.csv"

PV_RATING_KW = 20.4
PV_POWER_FACTOR_AT_RATING = 0.88
PV_KVA = PV_RATING_KW / PV_POWER_FACTOR_AT_RATING
PV_Q_LIMIT_KVAR = PV_KVA * 0.44


@dataclass(frozen=True)
class PVSite:
    name: str
    bus: str
    bus1: str
    phases: int
    kv: float


# Four site identities are stated in the Figure 2.19 caption/text. The other
# six buses are inferred from the unlabeled DER markers in Figure 2.9.
PV_SITES = (
    PVSite("PV1", "47", "47", 3, 4.16),
    PVSite("PV2", "29", "29", 3, 4.16),
    PVSite("PV3", "51", "51", 3, 4.16),
    PVSite("PV4", "46", "46.1", 1, 2.4),
    PVSite("PV5", "66", "66.3", 1, 2.4),
    PVSite("PV6", "20", "20.1", 1, 2.4),
    PVSite("PV7", "37", "37.1", 1, 2.4),
    PVSite("PV8", "56", "56.2", 1, 2.4),
    PVSite("PV9", "60", "60", 3, 4.16),
    PVSite("PV10", "71", "71.1", 1, 2.4),
)

BASE_CURVE = DroopCurve(0.92, 0.98, 1.02, 1.08, 0.44)
GLOBAL_CURVE = DroopCurve(0.974, 0.996, 1.010, 1.031, 0.44)
UNIQUE_CURVES = (
    DroopCurve(0.962, 0.983, 1.002, 1.026, 0.44),
    DroopCurve(0.964, 0.984, 1.018, 1.038, 0.44),
    DroopCurve(0.975, 0.997, 1.003, 1.029, 0.44),
    DroopCurve(0.955, 0.981, 1.017, 1.040, 0.44),
    DroopCurve(0.975, 0.996, 1.011, 1.032, 0.44),
    DroopCurve(0.961, 0.981, 1.020, 1.040, 0.44),
    DroopCurve(0.977, 0.998, 1.008, 1.035, 0.44),
    DroopCurve(0.971, 0.993, 1.020, 1.047, 0.44),
    DroopCurve(0.953, 0.986, 1.009, 1.040, 0.44),
    DroopCurve(0.964, 0.985, 1.017, 1.044, 0.44),
)
UNIQUE_VR_CURVES = (
    DroopCurve(0.964, 0.984, 1.020, 1.042, 0.44),
    DroopCurve(0.964, 0.984, 1.009, 1.030, 0.44),
    DroopCurve(0.973, 0.993, 1.020, 1.045, 0.44),
    DroopCurve(0.961, 0.986, 1.000, 1.021, 0.44),
    DroopCurve(0.965, 0.985, 1.019, 1.044, 0.44),
    DroopCurve(0.973, 0.995, 1.010, 1.031, 0.44),
    DroopCurve(0.965, 0.986, 1.012, 1.035, 0.44),
    DroopCurve(0.963, 0.983, 1.017, 1.041, 0.44),
    DroopCurve(0.953, 0.982, 1.017, 1.037, 0.44),
    DroopCurve(0.967, 0.987, 1.017, 1.040, 0.44),
)

THESIS_TABLE_2_7 = {
    "Base": {"loss_pu": 0.4274, "voltage_regulation_pct": 97.68, "mean_voltage_pu": 0.977},
    "Global A2C": {
        "loss_pu": 0.4537,
        "voltage_regulation_pct": 97.40,
        "mean_voltage_pu": 0.975,
    },
    "Unique A2C": {
        "loss_pu": 0.3654,
        "voltage_regulation_pct": 98.23,
        "mean_voltage_pu": 0.983,
    },
    "Unique A2C + VR": {
        "loss_pu": 0.3709,
        "voltage_regulation_pct": 99.58,
        "mean_voltage_pu": 0.996,
    },
}

FIGURE_STATUS = {
    "1_8": ("table_summary_only", "Table 1.14 metrics are replotted; original reward curves are absent."),
    "1_10": ("blocked", "Original DQN episode traces and training setup are absent."),
    "1_11": ("blocked", "Original DQN episode traces and training setup are absent."),
    "1_12": ("blocked", "Original DQN episode traces and training setup are absent."),
    "1_13": ("blocked", "Original PV-control traces and checkpoint are absent."),
    "1_15": ("table_summary_only", "Table 1.18 TAE values are replotted; original reward curves are absent."),
    "1_16": ("table_summary_only", "Table 1.18 TAE values are replotted; original reward curves are absent."),
    "2_3": ("table_or_standard", "Recreated from the IEEE 1547 Category B curve definition."),
    "2_10": ("blocked", "Original A2C training returns and checkpoints are absent."),
    "2_11": ("blocked", "Original A2C training returns and checkpoints are absent."),
    "2_12": ("blocked", "Original 90-day Q-setpoint trace is absent."),
    "2_13": ("blocked", "Original Trial 1 PV output trace is absent."),
    "2_14": ("blocked", "Original Trial 1 PV output trace is absent."),
    "2_15": ("blocked", "Original 90-day droop-training returns are absent."),
    "2_16": ("table_or_standard", "Recreated from the exact Table 2.5 droop settings."),
    "2_17": ("table_or_standard", "Recreated from the exact Table 2.6 droop settings."),
    "2_18": ("best_effort_rerun", "Hourly OpenDSS rerun; local feeder/profile and PV placement assumptions apply."),
    "2_19": ("best_effort_rerun", "Hourly OpenDSS rerun; local feeder/profile and PV placement assumptions apply."),
    "2_20": ("blocked", "Original correlation input traces and preprocessing are absent."),
    "3_3": ("blocked", "Original GP training/testing samples and checkpoints are absent."),
    "3_4": ("blocked", "Original GP training history is absent."),
    "3_5": ("blocked", "Original case-study data and checkpoints are absent."),
    "3_6": ("blocked", "Original IEEE 8500-node feeder and test data are absent."),
    "3_7": ("blocked", "Original IEEE 8500-node feeder and test data are absent."),
    "3_8": ("blocked", "Original MPOPF/CMOGP training outputs are absent."),
    "3_9": ("blocked", "Original MPOPF/CMOGP prediction traces are absent."),
    "3_10": ("blocked", "Original CMOGP evaluation samples are absent."),
    "3_11": ("blocked", "Original five-day MPOPF simulation traces are absent."),
    "3_12": ("blocked", "Original five-day MPOPF simulation traces are absent."),
    "4_5": ("blocked", "Original A2C training returns and checkpoints are absent."),
    "4_6": ("blocked", "Original A2C training returns and checkpoints are absent."),
    "4_7": ("blocked", "Original 30-day case-study reward traces are absent."),
    "4_8": ("blocked", "Original 30-day case-study voltage traces are absent."),
    "4_9": ("blocked", "Original 30-day case-study reward traces are absent."),
    "4_10": ("blocked", "Original 30-day case-study voltage traces are absent."),
    "4_12": ("blocked", "Original FDI-case reward traces are absent."),
    "4_13": ("blocked", "Original observed-voltage traces are absent."),
    "4_14": ("blocked", "Original true-voltage traces are absent."),
    "4_15": ("blocked", "Original worst-case voltage traces are absent."),
    "4_16": ("blocked", "Original PV-penetration reward traces are absent."),
    "4_17": ("blocked", "Original PV-penetration voltage traces are absent."),
    "4_18": ("blocked", "Original meter training samples are absent."),
    "4_19": ("blocked", "Original meter noise-threshold samples are absent."),
    "4_21": ("blocked", "Original monitoring evaluation samples and checkpoint are absent."),
    "5_1": ("reference_only", "Illustrative source image, not a quantitative experiment."),
}


@dataclass(frozen=True)
class QSTSProfiles:
    timestamps: pd.DatetimeIndex
    load_multiplier: np.ndarray
    pv_irradiance: np.ndarray


def load_qsts_profiles(
    days: int = 30,
    start_day: int = 59,
    load_scale: float = 1.25,
) -> QSTSProfiles:
    if days <= 0:
        raise ValueError("days must be positive")
    if start_day < 0:
        raise ValueError("start_day must be non-negative")
    if load_scale <= 0:
        raise ValueError("load_scale must be positive")

    profile_paths = (
        FEEDER / "LoadShape1.CSV",
        FEEDER / "LoadShape2.CSV",
        FEEDER / "LoadShape3.CSV",
    )
    load_profiles = [pd.read_csv(path)["Load(kW)"].to_numpy(dtype=float) for path in profile_paths]
    pv_data = pd.read_csv(FEEDER / "pv_profile_60min.csv")
    timestamps_all = pd.to_datetime(pv_data["LocalTime"], format="%m/%d/%Y %H:%M")
    pv_power = pv_data["Power(kW)"].to_numpy(dtype=float)

    count = days * 24
    start = start_day * 24
    end = start + count
    if any(len(values) < end for values in load_profiles) or len(pv_power) < end:
        raise ValueError("Requested QSTS date range exceeds available 8760-hour profiles")

    load_multiplier = (
        np.mean([values[start:end] for values in load_profiles], axis=0) * load_scale
    )
    pv_irradiance = np.clip(pv_power[start:end] / PV_RATING_KW, 0.0, 1.0)
    return QSTSProfiles(
        timestamps=pd.DatetimeIndex(timestamps_all.iloc[start:end]),
        load_multiplier=load_multiplier,
        pv_irradiance=pv_irradiance,
    )


def _solve() -> None:
    dss.Solution.Solve()
    if not dss.Solution.Converged():
        raise RuntimeError("OpenDSS failed to converge during the Chapter 2 QSTS run")


def _bus_voltage_pu(bus: str) -> float:
    dss.Circuit.SetActiveBus(bus)
    values = np.asarray(dss.Bus.PuVoltage(), dtype=float)
    if values.size < 2:
        raise RuntimeError(f"OpenDSS returned no phase voltage for bus {bus}")
    magnitudes = np.hypot(values[0::2], values[1::2])
    return float(np.mean(magnitudes))


def _curves_for_case(case: str) -> tuple[DroopCurve, ...]:
    if case == "Base":
        return (BASE_CURVE,) * len(PV_SITES)
    if case == "Global A2C":
        return (GLOBAL_CURVE,) * len(PV_SITES)
    if case == "Unique A2C":
        return UNIQUE_CURVES
    raise ValueError(f"Unsupported Chapter 2 case: {case}")


def _compile_case(pv_scale: float) -> None:
    dss.Command("ClearAll")
    dss.Command(f"Redirect '{MASTER}'")
    dss.Command("Set ControlMode=OFF")
    dss.Command("Set Mode=Snapshot")
    pv_kva = PV_KVA * pv_scale
    pv_rating_kw = PV_RATING_KW * pv_scale
    pv_q_limit_kvar = PV_Q_LIMIT_KVAR * pv_scale

    for site in PV_SITES:
        dss.Command(
            f"New PVSystem.{site.name} phases={site.phases} bus1={site.bus1} "
            f"kV={site.kv} kVA={pv_kva:.6f} Pmpp={pv_rating_kw:.6f} "
            f"conn=wye %cutin=0.05 %cutout=0.05 "
            f"kvarMax={pv_q_limit_kvar:.6f} kvarMaxAbs={pv_q_limit_kvar:.6f}"
        )
    _solve()


def _set_pv_profiles(irradiance: float) -> None:
    for site in PV_SITES:
        dss.PVsystems.Name(site.name)
        dss.PVsystems.Irradiance(float(irradiance))
        dss.PVsystems.kvar(0.0)


def _dispatch_curves(curves: tuple[DroopCurve, ...], pv_scale: float) -> None:
    pv_kva = PV_KVA * pv_scale
    for site, curve in zip(PV_SITES, curves, strict=True):
        voltage = _bus_voltage_pu(site.bus)
        q_kvar = curve.reactive_power(voltage) * pv_kva
        dss.PVsystems.Name(site.name)
        dss.PVsystems.kvar(float(q_kvar))


def _read_pv_output() -> dict[str, tuple[float, float]]:
    output: dict[str, tuple[float, float]] = {}
    for site in PV_SITES:
        dss.PVsystems.Name(site.name)
        output[site.name] = (float(dss.PVsystems.kW()), float(dss.PVsystems.kvar()))
    return output


def run_case(
    case: str,
    profiles: QSTSProfiles,
    *,
    pv_scale: float = 1.0,
) -> pd.DataFrame:
    if pv_scale <= 0:
        raise ValueError("pv_scale must be positive")
    curves = _curves_for_case(case)
    if any(not curve.validate() for curve in curves):
        raise ValueError(f"{case} contains a non-compliant QV curve")

    _compile_case(pv_scale)
    rows: list[dict[str, object]] = []
    monitored_buses = tuple(dict.fromkeys(site.bus for site in PV_SITES))

    for step, timestamp in enumerate(profiles.timestamps):
        dss.Solution.LoadMult(float(profiles.load_multiplier[step]))
        _set_pv_profiles(float(profiles.pv_irradiance[step]))
        _solve()

        for _ in range(3):
            _dispatch_curves(curves, pv_scale)
            _solve()

        all_voltages = np.asarray(dss.Circuit.AllBusMagPu(), dtype=float)
        valid_voltages = all_voltages[np.isfinite(all_voltages) & (all_voltages > 0.5)]
        if valid_voltages.size == 0:
            raise RuntimeError(f"OpenDSS returned no valid bus voltages at {timestamp}")

        row: dict[str, object] = {
            "case": case,
            "pv_scale": pv_scale,
            "step": step,
            "timestamp": timestamp.isoformat(),
            "day": step / 24.0,
            "mean_voltage_pu": float(np.mean(valid_voltages)),
            "voltage_regulation_pct": float(
                np.mean((valid_voltages >= 0.95) & (valid_voltages <= 1.05)) * 100.0
            ),
            "losses_kw": float(dss.Circuit.Losses()[0]) / 1000.0,
        }
        for bus in monitored_buses:
            row[f"bus_{bus}_voltage_pu"] = _bus_voltage_pu(bus)
        for name, (power_kw, reactive_kvar) in _read_pv_output().items():
            row[f"{name}_p_kw"] = power_kw
            row[f"{name}_q_kvar"] = reactive_kvar
        rows.append(row)

    return pd.DataFrame(rows)


def _plot_standard_curve(output: Path) -> None:
    voltage = np.linspace(0.90, 1.10, 401)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(voltage, [BASE_CURVE.reactive_power(v) for v in voltage], color="tab:blue")
    ax.set_title("IEEE 1547-2018 Category B QV droop")
    ax.set_xlabel("Voltage (p.u.)")
    ax.set_ylabel("Reactive power (p.u. of inverter kVA)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figure_2_3_standard_droop.png", dpi=180)
    plt.close(fig)


def _plot_droop_curves(output: Path) -> None:
    voltage = np.linspace(0.90, 1.10, 401)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(voltage, [BASE_CURVE.reactive_power(v) for v in voltage], "k--", label="Base")
    ax.plot(voltage, [GLOBAL_CURVE.reactive_power(v) for v in voltage], "b-", label="Global A2C")
    for index, curve in enumerate(UNIQUE_CURVES, start=1):
        ax.plot(voltage, [curve.reactive_power(v) for v in voltage], alpha=0.7, label=f"PV{index}")
    ax.set_title("Converged droop curves with barrier filter — Table 2.5")
    ax.set_xlabel("Voltage (p.u.)")
    ax.set_ylabel("Reactive power (p.u. of inverter kVA)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "figure_2_16_table_2_5_replot.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(voltage, [BASE_CURVE.reactive_power(v) for v in voltage], "k--", label="Base")
    for index, curve in enumerate(UNIQUE_VR_CURVES, start=1):
        ax.plot(voltage, [curve.reactive_power(v) for v in voltage], alpha=0.7, label=f"PV{index}")
    ax.set_title("Converged droop curves with barrier filter and voltage regulator — Table 2.6")
    ax.set_xlabel("Voltage (p.u.)")
    ax.set_ylabel("Reactive power (p.u. of inverter kVA)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "figure_2_17_table_2_6_replot.png", dpi=180)
    plt.close(fig)


def _plot_voltage_profiles(results: pd.DataFrame, output: Path) -> None:
    cases = ("Base", "Global A2C", "Unique A2C")
    buses = ("66", "47", "71", "56")
    colors = {"Base": "tab:blue", "Global A2C": "darkred", "Unique A2C": "forestgreen"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, bus in zip(axes.flat, buses, strict=True):
        for case in cases:
            subset = results[results["case"] == case]
            ax.plot(
                subset["day"],
                subset[f"bus_{bus}_voltage_pu"],
                color=colors[case],
                label=case,
                linewidth=1.5,
            )
        ax.set_title(f"Bus {bus}")
        ax.set_ylabel("Voltage (p.u.)")
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Day")
    axes[1, 1].set_xlabel("Day")
    axes[0, 0].legend()
    fig.suptitle("Chapter 2 QSTS rerun — hourly local-profile approximation")
    fig.tight_layout()
    fig.savefig(output / "figure_2_18_best_effort.png", dpi=180)
    plt.close(fig)


def _plot_der_power(results: pd.DataFrame, output: Path) -> None:
    unique = results[results["case"] == "Unique A2C"]
    pv_buses = (("PV5", "66"), ("PV1", "47"), ("PV10", "71"), ("PV8", "56"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, (name, bus) in zip(axes.flat, pv_buses, strict=True):
        ax.plot(unique["day"], unique[f"{name}_p_kw"] / PV_KVA, color="teal", label="P (p.u.)")
        ax.plot(
            unique["day"],
            unique[f"{name}_q_kvar"] / PV_KVA,
            color="darkgoldenrod",
            label="Q (p.u.)",
        )
        ax.set_title(f"Bus {bus} — {name}")
        ax.set_ylabel("Power (p.u. of inverter kVA)")
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Day")
    axes[1, 1].set_xlabel("Day")
    axes[0, 0].legend()
    fig.suptitle("Chapter 2 DER output rerun — hourly local-profile approximation")
    fig.tight_layout()
    fig.savefig(output / "figure_2_19_best_effort.png", dpi=180)
    plt.close(fig)


def write_figure_status(output: Path) -> pd.DataFrame:
    index = pd.read_csv(EXTRACTION_INDEX, dtype={"number": "string"})
    figures = index[(index["kind"] == "figure") & index["image_path"].str.startswith("assets/graphs/")]
    rows = []
    for _, figure in figures.iterrows():
        number = str(figure["number"]).strip()
        key = number.replace(".", "_")
        status, basis = FIGURE_STATUS.get(key, ("blocked", "No original plot data is available."))
        generated_file = {
            "1_8": "../chapter1_table_summaries/table_1_14_algorithm_metrics.png",
            "1_15": "../chapter1_table_summaries/table_1_18_tae_summary.png",
            "1_16": "../chapter1_table_summaries/table_1_18_tae_summary.png",
            "2_3": "figure_2_3_standard_droop.png",
            "2_16": "figure_2_16_table_2_5_replot.png",
            "2_17": "figure_2_17_table_2_6_replot.png",
            "2_18": "figure_2_18_best_effort.png",
            "2_19": "figure_2_19_best_effort.png",
        }.get(key, "")
        rows.append(
            {
                "figure": f"Figure {number}",
                "caption": " ".join(str(figure["title"]).split()),
                "status": status,
                "basis_or_blocker": basis,
                "generated_file": generated_file,
            }
        )
    report = pd.DataFrame(rows)
    report.to_csv(output / "figure_reproduction_status.csv", index=False)
    return report


def _summarize(results: pd.DataFrame) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for case, values in results.groupby("case"):
        metrics[case] = {
            "mean_voltage_pu": float(values["mean_voltage_pu"].mean()),
            "voltage_regulation_pct": float(values["voltage_regulation_pct"].mean()),
            "mean_losses_kw": float(values["losses_kw"].mean()),
            "total_losses_kwh": float(values["losses_kw"].sum()),
        }
    base_loss = metrics["Base"]["mean_losses_kw"]
    unique_loss = metrics["Unique A2C"]["mean_losses_kw"]
    metrics["Comparison"] = {
        "unique_loss_reduction_pct_vs_base": float(
            (base_loss - unique_loss) / base_loss * 100.0
        )
    }
    return metrics


def _compare_to_thesis(
    metrics: dict[str, dict[str, float]],
) -> dict[str, dict[str, float] | float]:
    comparison: dict[str, dict[str, float] | float] = {}
    for case in ("Base", "Global A2C", "Unique A2C"):
        rerun = metrics[case]
        reference = THESIS_TABLE_2_7[case]
        comparison[case] = {
            "mean_voltage_delta_pu": float(
                rerun["mean_voltage_pu"] - reference["mean_voltage_pu"]
            ),
            "voltage_regulation_delta_percentage_points": float(
                rerun["voltage_regulation_pct"] - reference["voltage_regulation_pct"]
            ),
        }
    reference_loss_reduction = (
        (THESIS_TABLE_2_7["Base"]["loss_pu"] - THESIS_TABLE_2_7["Unique A2C"]["loss_pu"])
        / THESIS_TABLE_2_7["Base"]["loss_pu"]
        * 100.0
    )
    comparison["unique_loss_reduction_delta_percentage_points"] = float(
        metrics["Comparison"]["unique_loss_reduction_pct_vs_base"] - reference_loss_reduction
    )
    return comparison


def reproduce(days: int = 30) -> Path:
    output = ROOT / "artifacts" / "chapter2_qsts_best_effort"
    output.mkdir(parents=True, exist_ok=True)

    profiles = load_qsts_profiles(days=days)
    results = pd.concat(
        [run_case(case, profiles) for case in ("Base", "Global A2C", "Unique A2C")],
        ignore_index=True,
    )
    results.to_csv(output / "qsts_timeseries.csv", index=False)

    metrics = _summarize(results)
    report = {
        "reproduction_status": "best_effort_not_exact",
        "feeder": "IEEE 123-bus",
        "time_step_hours": 1,
        "days": days,
        "profile_period": (
            profiles.timestamps[0].isoformat(),
            profiles.timestamps[-1].isoformat(),
        ),
        "profile_sources": [
            "feeder/123Bus/LoadShape1.CSV",
            "feeder/123Bus/LoadShape2.CSV",
            "feeder/123Bus/LoadShape3.CSV",
            "feeder/123Bus/pv_profile_60min.csv",
        ],
        "assumptions": [
            "These local 2006 hourly profiles are not the thesis NSRDB/QSTS inputs.",
            "The original 15-second traces, checkpoints, and full DER-to-bus map are unavailable.",
            "Four PV identities and buses are caption-confirmed; the remaining six placements are inferred from Figure 2.9.",
            "All ten PV systems use the available profile scaled to 20.4 kW and a 0.88 power-factor rating.",
            "The averaged hourly load profiles are scaled by 1.25 and applied as one feeder-wide multiplier; thesis load-type allocation is unavailable.",
            "The reported voltage-regulation metric is the fraction of phase-voltage observations within 0.95–1.05 p.u.",
            "Losses are reported in kW and kWh; the thesis per-unit base is not established.",
        ],
        "load_scale": 1.25,
        "thesis_table_2_7_reference_only": THESIS_TABLE_2_7,
        "rerun_metrics": metrics,
        "difference_from_thesis_table_2_7": _compare_to_thesis(metrics),
        "droop_curve_assumptions": {
            "per_unit_q_limit": 0.44,
            "pv_kva_derived": PV_KVA,
            "pv_q_limit_kvar": PV_Q_LIMIT_KVAR,
        },
    }
    (output / "qsts_metrics.json").write_text(json.dumps(report, indent=2))

    _plot_droop_curves(output)
    _plot_standard_curve(output)
    _plot_voltage_profiles(results, output)
    _plot_der_power(results, output)
    figure_status = write_figure_status(output)

    summary = figure_status["status"].value_counts().to_dict()
    (output / "figure_coverage_summary.json").write_text(json.dumps(summary, indent=2))
    return output
