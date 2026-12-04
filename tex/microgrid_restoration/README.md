# Microgrid Restoration for Safe DRL

## Research idea
Apply safe DRL to service restoration and microgrid formation after faults by selecting
switching actions that energize critical loads without violating radiality or device limits.

## Local starting materials
- IEEE 123-bus switches and topology
- Existing DQN switching and restoration formulations
- Power-flow feasibility methods
- PV and BESS model concepts

## Primary experiments
1. Rule-based restoration baseline
2. Reward-only DQN switching policy
3. CMDP switching policy
4. Power-flow-validated action policy
5. GP-assisted candidate sequence monitoring

## Key success measures
- Restored critical load
- Restoration time
- Number of switching operations
- Voltage and thermal violations
- Invalid or infeasible actions
