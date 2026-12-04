# Safe Grid RL

An implementation of selected safe volt-VAR methods from the dissertation, with a best-effort
Chapter 2 IEEE 123-bus QSTS rerun and explicit tracking of which source figures can be reproduced.
It also includes a Gymnasium environment, IEEE 1547-2018 Category B droop constraints, a control
barrier projection filter, A2C training/evaluation, and a multi-output Gaussian Process surrogate.

## Public repository contents

The public repository omits the dissertation and extracted dissertation
figures, reference PDFs, feeder and profile inputs, local benchmark archives,
and experiment artifacts while their redistribution terms remain unresolved.
Some manuscript availability statements describe the full local package, not
this public repository. Scripts, tests, and figure regeneration that require
the omitted files cannot run until suitable inputs are obtained separately.
Publisher-specific IEEE Access template assets are also omitted; obtain the
official template separately before rebuilding those versions.

## Install

```bash
python3 -m pip install -e ".[dev]"
```

Optional OpenDSS support:

```bash
python3 -m pip install -e ".[opendss]"
```

Run the earlier randomized static-load OpenDSS proxy:

```bash
python3 scripts/validate_opendss.py
```

Run the best-effort Chapter 2 time-series reproduction:

```bash
python3 scripts/reproduce_chapter2.py
```

Replot Chapter 1 metrics available in the dissertation tables:

```bash
python3 scripts/reproduce_chapter1.py
```

Generate the requested Chapter 1–4 figure set and its coverage manifest:

```bash
python3 scripts/reproduce_requested_figures.py
```

Generate all 48 figure-numbered public-data experiment reimplementations:

```bash
python3 scripts/generate_48_experiment_figures.py
```

The 48 PNGs are written to `artifacts/all_48_requested_figures/experiment_generated/`.
The runner uses 512 training steps per agent by default, actual OpenDSS power-flow
simulations, public 2006 feeder profiles, GP prediction experiments, and a simulated
FDI/monitoring experiment. It writes the per-figure provenance to `figure_manifest.csv`.
These are method-based reimplementations, not exact reproductions of unavailable thesis
checkpoints and raw traces; the README in the output folder records the substitutions.

Run the Chapter 1 local-PV DQN experiment on the public IEEE 13- or 34-bus feeder:

```bash
python3 scripts/train_chapter1_public_dqn.py --feeder ieee34
```

The runner uses actual OpenDSS power-flow steps, Stable-Baselines3 DQN
(`[64, 64]`, `gamma=0.98`), and the public 2006 central-Texas PV/load profiles.
Its default is the thesis's 518,400-step, 90-day horizon per learning rate;
use `--timesteps` to explicitly request a shorter diagnostic run. Traces,
models, and per-run plots are written under
`artifacts/public_data_experiments/chapter1_dqn/`.

The public feeder files and PV-control example are from
[`dgloves/DSS-Gymnasium`](https://github.com/dgloves/DSS-Gymnasium), with its MIT
license and revision recorded in `third_party/DSS-Gymnasium/SOURCE.md`. This is a
related tutorial repository, not the dissertation's original experiment code.
Its profile data are hourly, so the 15-second inputs are linearly resampled; the
public-data rerun is method-based, not an exact reproduction of the thesis traces.

`scripts/reproduce_all_48_proxy_figures.py` is retained only as a historical
placeholder generator. Its output is not experiment-derived and must not be used
as a thesis reproduction. Use `scripts/generate_48_experiment_figures.py` for the
48-image public-data figure set; consult its per-image provenance before comparing
against the dissertation.

The QSTS script uses the available IEEE 123-bus feeder and local 2006 hourly load/PV profiles, with
the feeder-wide load profile scaled by 1.25. These are not the dissertation's NSRDB inputs; original
15-second traces, checkpoints, and the full DER-to-bus map are not present. Outputs are saved under
`artifacts/chapter2_qsts_best_effort/`. `figure_reproduction_status.csv` distinguishes table-based
replots and best-effort reruns from figures blocked by missing research outputs. Do not treat the
best-effort run as an exact reproduction of the dissertation results.

The default Gymnasium environment remains a thesis-derived synthetic feeder for control testing.

## Run

```bash
python3 scripts/demo_gp.py
python3 scripts/train.py --timesteps 50000 --learning-rate 0.001
pytest -q
```

The trained policy is saved to `artifacts/a2c_voltvar.zip` and evaluated on the same environment.

## EV charging coordination

Run the EV charging A2C experiment using the dissertation's Chapter 2 training
configuration (288 five-minute steps per day, 180 daily rollouts, 51,840 total
steps, `gamma=0.95`, a `[64, 32]` MLP, and learning rate `0.001`):

```bash
python3 scripts/run_ev_charging.py
```

The EV implementation uses local IEEE 123-bus load/PV profiles with an analytical
voltage and transformer proxy, a Gymnasium charging environment, a barrier filter,
and a Gaussian-process OOD monitor. It is not an OpenDSS EV co-simulation. The
trained policy, evaluation metrics, and run configuration are written to
`artifacts/ev_charging/thesis_config/`.

The separate OpenDSS EV study is implemented in
`safe_grid_rl/ev_charging_opendss.py`; it uses the local IEEE 123-bus master
circuit, hourly P/Q/V2G actions, assumed import/export tariffs, and a
power-flow-based heuristic filter. Install its optional dependency with
`pip install -e ".[opendss]"`. The paired constraint stress study and controlled
A2C ablations can be rerun with:

```bash
python3 scripts/run_ev_charging_opendss_stress.py
python3 scripts/run_ev_charging_opendss_ablations.py
python3 scripts/package_ev_charging_opendss_paper.py
```

These runs write metrics and model checkpoints beneath
`artifacts/ev_charging/opendss_stress/` and
`artifacts/ev_charging/opendss_ablations/`. The standalone manuscript and its
bundled result data are under `tex/ev_charging_opendss/`. EV sessions and
tariffs are synthetic/assumed; the OpenDSS filter is heuristic and is not a
formal safety guarantee.
