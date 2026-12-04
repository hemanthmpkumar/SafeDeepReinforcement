# BESS Frequency Regulation for Safe DRL

## Research idea
Evaluate safe DRL for dispatching multiple battery energy storage systems to follow
frequency regulation signals in a distribution network.

## Local starting materials
- IEEE 123-bus feeder
- Storage ramp and load profile files
- Existing MPOPF and CMOGP implementation concepts
- Existing OpenDSS validation workflows

## Primary experiments
1. Proportional regulation baseline
2. Reward-only DRL dispatch
3. CMDP with BESS SoC constraints
4. Barrier-filtered multi-BESS dispatch
5. CMOGP-assisted DRL with uncertainty-aware dispatch

## Key success measures
- Regulation signal tracking error
- Individual and aggregate SoC feasibility
- Voltage and thermal constraint violations
- Battery cycling cost
- Compute time
