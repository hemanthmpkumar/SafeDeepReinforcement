# Weather and PV Distributional Shift for Safe DRL

## Research idea
Test the robustness of volt-VAR policies under seasonal weather, PV variability,
and higher or different PV penetration patterns.

## Local starting materials
- PV and load profiles in `feeder/123Bus/`
- Existing 30-day QSTS methodology
- Existing GP OOD classifier experiment
- Existing barrier-filter and A2C implementation

## Primary experiments
1. Train under a single season or weather regime
2. Test under a new season
3. Increase PV capacity by 25%, 50%, and 100%
4. Add cloud ramps and sensor noise
5. Compare fallback and GP-monitored deployment

## Key success measures
- Voltage violation rate
- KL or information-gain shift metric
- GP OOD detection rate
- Policy reward degradation
- Operator/fallback activation rate
