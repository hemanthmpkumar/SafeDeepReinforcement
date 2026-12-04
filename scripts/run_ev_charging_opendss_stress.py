from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from safe_grid_rl.ev_charging_opendss import OpenDSSChargingEnvironment


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class StressCase:
    name: str
    ev_count: int
    arrival_pattern: str
    load_multiplier: float
    transformer_limit_pu: float = 1.0


CASES = (
    StressCase("normal_uniform_10ev", 10, "uniform", 1.0),
    StressCase("normal_clustered_10ev", 10, "evening_cluster", 1.0),
    StressCase("clustered_20ev", 20, "evening_cluster", 1.0),
    StressCase("clustered_30ev", 30, "evening_cluster", 1.0),
    StressCase("clustered_40ev", 40, "evening_cluster", 1.0),
    StressCase("clustered_20ev_tight_headroom", 20, "evening_cluster", 1.1, 0.9),
)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_episode(
    case: StressCase,
    scenario_seed: int,
    *,
    filter_enabled: bool,
    pv_nameplate_kw: float,
) -> dict[str, Any]:
    env = OpenDSSChargingEnvironment(
        ev_count=case.ev_count,
        seed=scenario_seed,
        load_multiplier=case.load_multiplier,
        pv_nameplate_kw=pv_nameplate_kw,
        arrival_pattern=case.arrival_pattern,
        filter_enabled=filter_enabled,
        transformer_limit_pu=case.transformer_limit_pu,
    )
    env.reset(seed=scenario_seed)
    episode_return = 0.0
    filter_activations = 0
    safe_requested_steps = 0
    baseline_unsafe_steps = 0
    baseline_violation_steps = 0
    post_filter_violations = 0
    post_constraint_unsafe = 0
    unsafe_with_safe_baseline = 0
    unsafe_with_unsafe_baseline = 0
    safe_baseline_unsafe_request = 0
    baseline_violation_score = 0.0
    post_filter_violation_score = 0.0
    maximum_transformer_loading = 0.0
    minimum_voltage = float("inf")
    maximum_voltage = float("-inf")
    import_energy = 0.0
    export_energy = 0.0
    reactive_energy = 0.0
    for hour in range(env.episode_steps):
        action = np.zeros(2 * case.ev_count, dtype=np.float32)
        if case.arrival_pattern == "evening_cluster":
            action[: case.ev_count] = 1.0 if hour >= 16 else 0.0
        else:
            action[: case.ev_count] = env.connected.astype(np.float32)
        _, reward, _, _, info = env.step(action)
        episode_return += reward
        filter_activations += int(info["filter_activated"])
        safe_requested_steps += int(info["requested_constraint_safe"])
        baseline_unsafe_steps += 1 - int(info["baseline_constraint_safe"])
        baseline_violation_steps += int(
            info["baseline_voltage_violation_count"] > 0
            or info["baseline_transformer_excess_pu"] > 1e-8
        )
        post_filter_violations += int(
            info["voltage_violation_count"] > 0 or info["transformer_violation"] > 0
        )
        baseline_safe = bool(info["baseline_constraint_safe"])
        request_safe = bool(info["requested_constraint_safe"])
        post_safe = bool(info["filter_constraint_safe"])
        post_constraint_unsafe += int(not post_safe)
        unsafe_with_safe_baseline += int(baseline_safe and not post_safe)
        unsafe_with_unsafe_baseline += int(not baseline_safe and not post_safe)
        safe_baseline_unsafe_request += int(baseline_safe and not request_safe)
        baseline_violation_score += float(
            info["baseline_constraint_violation_score"]
        )
        post_filter_violation_score += float(info["constraint_violation_score"])
        maximum_transformer_loading = max(
            maximum_transformer_loading,
            float(info["transformer_loading_pu"]),
        )
        minimum_voltage = min(minimum_voltage, float(info["minimum_voltage_pu"]))
        maximum_voltage = max(maximum_voltage, float(info["maximum_voltage_pu"]))
        import_energy += float(info["import_energy_kwh"])
        export_energy += float(info["export_energy_kwh"])
        reactive_energy += float(info["reactive_energy_kvarh"])

    session_satisfaction = env._satisfaction()
    result = {
        "case": case.name,
        "scenario_seed": scenario_seed,
        "profile_day_index": env.profile_day_index,
        "ev_count": case.ev_count,
        "arrival_pattern": case.arrival_pattern,
        "load_multiplier": case.load_multiplier,
        "transformer_limit_pu": case.transformer_limit_pu,
        "pv_nameplate_kw": pv_nameplate_kw,
        "filter_enabled": filter_enabled,
        "filter_activation_steps": filter_activations,
        "requested_unsafe_steps": env.episode_steps - safe_requested_steps,
        "baseline_unsafe_steps": baseline_unsafe_steps,
        "baseline_violation_steps": baseline_violation_steps,
        "post_filter_violation_steps": post_filter_violations,
        "post_constraint_unsafe_steps": post_constraint_unsafe,
        "unsafe_with_safe_baseline_steps": unsafe_with_safe_baseline,
        "unsafe_with_unsafe_baseline_steps": unsafe_with_unsafe_baseline,
        "safe_baseline_unsafe_request_steps": safe_baseline_unsafe_request,
        "baseline_violation_score": baseline_violation_score,
        "post_filter_violation_score": post_filter_violation_score,
        "filter_violation_score_delta": (
            post_filter_violation_score - baseline_violation_score
        ),
        "requested_safe_steps": safe_requested_steps,
        "max_transformer_loading_pu": maximum_transformer_loading,
        "minimum_voltage_pu": minimum_voltage,
        "maximum_voltage_pu": maximum_voltage,
        "mean_charging_satisfaction": float(np.mean(session_satisfaction)),
        "q10_session_satisfaction": float(np.quantile(session_satisfaction, 0.1)),
        "episode_return": episode_return,
        "import_energy_kwh": import_energy,
        "export_energy_kwh": export_energy,
        "reactive_energy_kvarh": reactive_energy,
        "import_cost_usd": env.total_import_cost_usd,
        "export_revenue_usd": env.total_export_revenue_usd,
    }
    env.close()
    return result


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["case"]), bool(row["filter_enabled"])), []).append(row)
    results = []
    for (case_name, enabled), values in sorted(grouped.items()):
        results.append(
            {
                "case": case_name,
                "filter_enabled": enabled,
                "scenario_count": len(values),
                "episodes_with_filter_activation": sum(
                    int(int(row["filter_activation_steps"]) > 0) for row in values
                ),
                "mean_filter_activation_steps": float(
                    np.mean([row["filter_activation_steps"] for row in values])
                ),
                "mean_requested_unsafe_steps": float(
                    np.mean([row["requested_unsafe_steps"] for row in values])
                ),
                "mean_baseline_unsafe_steps": float(
                    np.mean([row["baseline_unsafe_steps"] for row in values])
                ),
                "mean_baseline_violation_steps": float(
                    np.mean([row["baseline_violation_steps"] for row in values])
                ),
                "mean_post_filter_violation_steps": float(
                    np.mean([row["post_filter_violation_steps"] for row in values])
                ),
                "mean_filter_violation_score_delta": float(
                    np.mean([row["filter_violation_score_delta"] for row in values])
                ),
                "mean_satisfaction": float(
                    np.mean([row["mean_charging_satisfaction"] for row in values])
                ),
                "mean_import_cost_usd": float(
                    np.mean([row["import_cost_usd"] for row in values])
                ),
                "mean_export_revenue_usd": float(
                    np.mean([row["export_revenue_usd"] for row in values])
                ),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare filtered and unfiltered EV dispatch under IEEE 123-bus stress cases."
    )
    parser.add_argument("--scenario-seeds", type=int, nargs="+", default=list(range(1042, 1052)))
    parser.add_argument("--pv-nameplate-kw", type=float, default=20.4)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/ev_charging/opendss_stress",
    )
    args = parser.parse_args()
    if not args.scenario_seeds or len(set(args.scenario_seeds)) != len(args.scenario_seeds):
        parser.error("Scenario seeds must be non-empty and unique.")
    if args.pv_nameplate_kw < 0:
        parser.error("--pv-nameplate-kw must be non-negative.")

    episode_rows = []
    for case in CASES:
        for scenario_seed in args.scenario_seeds:
            for filter_enabled in (False, True):
                episode_rows.append(
                    evaluate_episode(
                        case,
                        scenario_seed,
                        filter_enabled=filter_enabled,
                        pv_nameplate_kw=args.pv_nameplate_kw,
                    )
                )

    output = args.output.resolve()
    write_rows(output / "stress_episode_metrics.csv", episode_rows)
    summary_rows = summarize(episode_rows)
    write_rows(output / "stress_summary.csv", summary_rows)
    metadata = {
        "feeder": "IEEE 123-bus, local feeder/123Bus/IEEE123Master.dss",
        "power_flow_engine": "OpenDSSDirect",
        "case_definitions": [asdict(case) for case in CASES],
        "scenario_seeds": args.scenario_seeds,
        "pv_nameplate_kw": args.pv_nameplate_kw,
        "policy": "maximum requested active power, zero requested reactive power",
        "comparison": "same scenarios with action filter enabled and disabled",
        "action_layout": "first N active-power fractions, followed by N reactive-power fractions",
        "constraints": {
            "voltage_limits_pu": [0.95, 1.05],
            "transformer_rating_kva": 5000,
            "transformer_limit_by_case_pu": "stored in each case definition",
            "filter_iterations": 14,
        },
        "files": ["stress_episode_metrics.csv", "stress_summary.csv"],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"OpenDSS stress results written to {output}")


if __name__ == "__main__":
    main()
