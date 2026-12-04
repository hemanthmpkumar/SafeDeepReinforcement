from __future__ import annotations

from dataclasses import replace
from typing import Literal, get_args

import numpy as np

from .ev_charging import EVChargingEnvironment, EVChargingScenario


FailureRegime = Literal[
    "baseline",
    "dense_reward",
    "short_deadline",
    "long_deadline",
    "hidden_deadline",
    "tight_headroom",
    "arrival_shift",
]
REGIMES = get_args(FailureRegime)


class EVChargingFailureEnvironment(EVChargingEnvironment):
    """Analytical EV task with one controlled diagnostic intervention."""

    def __init__(self, *, regime: FailureRegime, seed: int | None = None) -> None:
        if regime not in REGIMES:
            raise ValueError(f"Unknown failure regime: {regime}")
        self.regime = regime
        super().__init__(
            ev_count=10, episode_steps=288, seed=seed, transformer_violation_tolerance_pu=1e-8,
        )
        if regime == "tight_headroom":
            self.filter.transformer_limit_pu = 0.8

    def _generate_scenarios(self) -> tuple[EVChargingScenario, ...]:
        scenarios = super()._generate_scenarios()
        if self.regime in ("short_deadline", "long_deadline"):
            factor = 0.5 if self.regime == "short_deadline" else 2.0
            return tuple(
                replace(
                    scenario,
                    departure_step=min(
                        self.episode_steps,
                        scenario.arrival_step
                        + max(1, int((scenario.departure_step - scenario.arrival_step) * factor)),
                    ),
                )
                for scenario in scenarios
            )
        if self.regime == "arrival_shift":
            shifted = []
            for scenario in scenarios:
                arrival = int(self.rng.integers(192, 229))
                duration = int(self.rng.integers(36, 96))
                shifted.append(replace(
                    scenario,
                    arrival_step=arrival,
                    departure_step=min(self.episode_steps, arrival + duration),
                ))
            return tuple(shifted)
        return scenarios

    def _observation(self) -> np.ndarray:
        observation = super()._observation()
        if self.regime == "hidden_deadline":
            observation[5::4] = 0.0
        return observation

    def step(self, action: np.ndarray):
        step = self.step_index
        if self.regime == "dense_reward":
            initial = np.asarray([scenario.initial_soc_kwh for scenario in self.scenarios])
            demand = np.asarray([scenario.demand_kwh for scenario in self.scenarios])
            before = np.clip((self.soc_kwh - initial) / demand, 0, 1)
        observation, reward, terminated, truncated, info = super().step(action)
        original_reward = reward
        if self.regime == "dense_reward":
            after = np.clip((self.soc_kwh - initial) / demand, 0, 1)
            departures = np.asarray([
                scenario.departure_step == step
                or (scenario.departure_step == step + 1 and step + 1 >= self.episode_steps)
                for scenario in self.scenarios
            ])
            reward += 5.0 * float(np.sum(after - before)) - 5.0 * float(np.sum(after[departures]))
        return observation, reward, terminated, truncated, {
            **info,
            "original_reward": original_reward,
        }
