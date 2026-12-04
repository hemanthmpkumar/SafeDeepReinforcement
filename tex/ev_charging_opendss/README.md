# OpenDSS EV Charging Study

This folder contains a standalone manuscript and generated figures/tables for
the OpenDSS EV-charging study. Build the paper after preparing its result assets:

```bash
python ../../scripts/package_ev_charging_opendss_paper.py
pdflatex -interaction=nonstopmode draft.tex
bibtex draft
pdflatex -interaction=nonstopmode draft.tex
pdflatex -interaction=nonstopmode draft.tex
```

The `data/` folder contains the bundled load/PV profile files and generated
episode-level results. The experiment uses the local IEEE 123-bus feeder; EV
sessions and tariff schedules are synthetic assumptions. Re-running the
experiments requires the repository root, Python dependencies, and the optional
OpenDSSDirect package (`pip install -e ".[opendss]"`).

## Local benchmark

The local `benchmark_local.zip` stages the relevant source, feeder and profile
inputs, experiment outputs, checkpoints, manuscript files, and a SHA-256
manifest. It is not a public release. The provenance and redistribution terms
of the local 123-bus feeder and profile files, and a license for this project's
own code, must be resolved before distributing the archive. The MIT license
documented elsewhere for the separate DSS-Gymnasium 13/34-bus examples does
not establish rights for these 123-bus files.

Extract the archive into an empty directory. From its root, install the
project in a Python environment and run the focused tests:

```bash
python -m pip install -e ".[opendss,dev]"
python -m pytest -q safe_grid_rl/tests/test_ev_charging_opendss.py
```

The original A2C training run recorded Python 3.12.4, NumPy 2.4.6,
Gymnasium 1.4.0, PyTorch 2.13.0, Stable-Baselines3 2.9.2, and
OpenDSSDirect.py 0.9.4. Package requirements are ranges, not a fully locked
environment; numerical reproducibility across platforms and versions is not
guaranteed. The archive's `benchmark_sha256.json` maps included paths to
SHA-256 hashes. Only load checkpoint files from a trusted source.

To reproduce the expanded stress study and evaluate all existing ablation
checkpoints on 50 additional scenarios from the extracted root:

```bash
python scripts/run_ev_charging_opendss_stress.py --scenario-seeds $(seq 2000 2049)
python scripts/evaluate_ev_charging_opendss_reward.py
python scripts/run_ev_charging_opendss_ppo_comparison.py
python scripts/run_ev_charging_opendss_extended_ablations.py
python scripts/run_ev_charging_opendss_thermal.py
python scripts/run_ev_charging_opendss_lagrangian.py
```

The evaluation requires all 18 original ablation checkpoints. The comparison
reuses the three original baseline checkpoints plus two additional A2C and five
PPO checkpoints; it trains a model if its comparison checkpoint is absent.
It checks model seed, budget, action and observation shapes, and key
hyperparameters, and records hashes. Do not reuse cached checkpoints after
changing the environment, feeder, or training implementation. To retrain the
original six arms, run `python scripts/run_ev_charging_opendss_ablations.py`
first; that is substantially more expensive than evaluation. Training need
not be bit-identical across machines.

The extended ablation runner adds seeds 45 and 46 to each arm and evaluates
all five seeds on scenarios 2000--2049. It reuses the two baseline checkpoints
from the PPO comparison and trains the other missing checkpoints. New training
curves are saved per model; baseline curves for seeds 45--46 were not retained.

The benchmark defines three tasks:

1. Maximum-charge stress across six fleet/headroom cases, with and without the
   voltage/transformer filter.
2. Reward and configuration sensitivity for six A2C arms on the same 50
   synthetic scenarios, with five independent training seeds per arm.
3. Exploratory line-current sensitivity: greedy maximum charging at uniform
   hypothetical 600, 700 and 800 A thresholds, and three PPO variants at 700 A,
   with and without the filter. Legacy PPO was trained without line limits;
   disabling its filter is an evaluation intervention, not unconstrained PPO
   training.

The line-current thresholds are illustrative assumptions, not measured or
verified conductor or switch ampacities. They apply to every enabled line
element including switches. The optional score adds 100 times the sum of
positive per-line current/rating excesses to the original score, using the
maximum phase-current magnitude across both terminals. Default experiments do
not enable this hypothetical constraint. The benchmark reports no-EV baseline,
requested, and post-filter outcomes separately.

The line-aware PPO comparison trains a fixed-penalty and a Lagrangian variant
for 51,840 steps each using five seeds, the 700 A assumption, and no dispatch
filter during training. Both use the same PPO settings. The non-negative
per-step cost is post-dispatch constraint-score deterioration relative to the
no-EV baseline, and the episode cost is its sum. Fixed-penalty PPO uses weight
100. Lagrangian PPO starts at 100 and updates the multiplier after each episode
as `clip(lambda + 0.05 * episode_cost, 0, 1000)`, with a zero incremental-cost
target. The reward excludes the environment's original fixed penalty before
applying the selected multiplier. This is a bounded primal-dual heuristic,
not a hard safety or convergence guarantee, and minimizing deterioration
cannot eliminate violations already present in the no-EV feeder.

The line-aware training is computationally expensive. To train individual seeds
without running evaluation, use for example
`python scripts/run_ev_charging_opendss_lagrangian.py --train-only --training-seeds 42`.
Checkpoints and per-episode dual histories are cached with hashes of training
inputs and software versions; the runner refuses incompatible cached results.

Both training and evaluation use synthetic sessions. The comparison also tests
uniform-arrival sessions as a simulated distribution shift; it is not measured
data. The current-limit proxy is not a validated thermal model. Static
snapshot-mode regulators do not model realistic regulator timing. The filter is
heuristic and does not guarantee safety, even when a no-EV solve is safe.

After generating results, rebuild the paper as described above. Recreate the
local archive with `python scripts/package_ev_charging_opendss_benchmark.py`
from the root; it does not publish or upload files.
