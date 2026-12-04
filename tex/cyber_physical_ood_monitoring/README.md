# Cyber-Physical OOD Monitoring for Safe DRL

## Research idea
Create a GP-based monitoring layer that detects corrupted state vectors, false-data
injection, sensor drift, and other out-of-distribution measurements before the DRL
policy selects a voltage-control action.

## Local starting materials
- Existing simulated FDI traces
- Existing GP OOD classifier scripts
- 30-day OpenDSS voltage measurements
- Barrier-filter and fallback-control implementations

## Primary experiments
1. Gaussian sensor-noise baseline
2. Bounded false-data injection
3. State-vector corruption
4. GP classifier detection
5. GP classifier with safe hold/fallback and operator review

## Key success measures
- FDI detection precision and recall
- Detection delay
- False alarm rate
- Voltage safety after intervention
- Time to operator or fallback activation
