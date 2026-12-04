from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "tex/ev_charging_control"
OUTPUT = PAPER / "failure_benchmark_local.zip"


def main() -> None:
    paths = [
        ROOT / "pyproject.toml",
        *sorted((ROOT / "safe_grid_rl").glob("*.py")),
        ROOT / "safe_grid_rl/tests/test_ev_charging.py",
        ROOT / "safe_grid_rl/tests/test_ev_charging_reward_diagnostics.py",
        ROOT / "safe_grid_rl/tests/test_ev_sac_entropy.py",
        ROOT / "safe_grid_rl/tests/test_ev_sac_audit.py",
        *[
            ROOT / "scripts" / name
            for name in (
                "run_ev_charging_seed_sweep.py",
                "run_ev_charging_failure_benchmark.py",
                "run_ev_charging_reward_diagnostics.py",
                "run_ev_charging_entropy_mask.py",
                "run_ev_charging_sac_audit.py",
                "package_ev_charging_failure_paper.py",
                "package_ev_charging_reward_diagnostics.py",
                "package_ev_charging_sac_mechanism.py",
                "package_ev_charging_failure_benchmark.py",
            )
        ],
        *[
            ROOT / "feeder/123Bus" / name
            for name in ("LoadShape1.CSV", "LoadShape2.CSV", "LoadShape3.CSV", "pv_profile_60min.csv")
        ],
        *[PAPER / name for name in ("README.md", "draft.tex", "draft.pdf", "references.bib")],
        *sorted((PAPER / "data").glob("*")),
        *sorted((PAPER / "figures").glob("*.pdf")),
        PAPER / "figures/make_figures.py",
    ]
    for name in ("multiseed_diagnostic", "failure_benchmark", "reward_diagnostics", "entropy_mask", "sac_audit"):
        directory = ROOT / "artifacts/ev_charging" / name
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing completed experiment: {directory}")
        paths.extend(sorted(path for path in directory.rglob("*") if path.is_file()))
    if any(not path.is_file() for path in paths):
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
