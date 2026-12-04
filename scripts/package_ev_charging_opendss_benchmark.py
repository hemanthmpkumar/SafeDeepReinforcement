from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_ev_charging_opendss_paper import copy_inputs_and_results, validate_run_metadata


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tex" / "ev_charging_opendss" / "benchmark_local.zip"


def main() -> None:
    copy_inputs_and_results()
    validate_run_metadata()
    paths = [
        ROOT / "pyproject.toml",
        *sorted((ROOT / "safe_grid_rl").glob("*.py")),
        ROOT / "safe_grid_rl" / "tests" / "test_ev_charging_opendss.py",
        *[
            ROOT / "scripts" / name
            for name in (
                "run_ev_charging_opendss_stress.py",
                "run_ev_charging_opendss_ablations.py",
                "evaluate_ev_charging_opendss_reward.py",
                "run_ev_charging_opendss_ppo_comparison.py",
                "run_ev_charging_opendss_extended_ablations.py",
                "run_ev_charging_opendss_thermal.py",
                "run_ev_charging_opendss_lagrangian.py",
                "package_ev_charging_opendss_paper.py",
                "package_ev_charging_opendss_benchmark.py",
            )
        ],
        *[
            ROOT / "feeder" / "123Bus" / name
            for name in (
                "IEEE123Master.dss", "IEEELineCodes.DSS", "IEEE123Regulators.DSS",
                "IEEE123Loads.DSS", "LoadShape1.CSV", "LoadShape2.CSV",
                "LoadShape3.CSV", "pv_profile_60min.csv",
            )
        ],
        ROOT / "tex" / "ev_charging_opendss" / "README.md",
        ROOT / "tex" / "ev_charging_opendss" / "draft.tex",
        ROOT / "tex" / "ev_charging_opendss" / "draft.pdf",
        ROOT / "tex" / "ev_charging_opendss" / "references.bib",
        *sorted((ROOT / "tex" / "ev_charging_opendss" / "figures").glob("*.pdf")),
        *sorted((ROOT / "tex" / "ev_charging_opendss" / "data").glob("*")),
    ]
    for experiment in ("opendss_stress", "opendss_ablations", "opendss_reward_evaluation", "opendss_ppo_comparison", "opendss_extended_ablations", "opendss_thermal", "opendss_lagrangian"):
        directory = ROOT / "artifacts" / "ev_charging" / experiment
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing completed experiment: {directory}")
        paths.extend(sorted(path for path in directory.rglob("*") if path.is_file()))
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError("Benchmark input list includes a missing file")
    manifest = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    if len(manifest) != len(paths):
        raise ValueError("Benchmark input list contains duplicate paths")
    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT))
        archive.writestr("benchmark_sha256.json", json.dumps(manifest, indent=2) + "\n")
    print(f"Local benchmark archive written to {OUTPUT} ({len(paths)} files)")


if __name__ == "__main__":
    main()
