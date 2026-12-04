from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .droop import BarrierFilter, DroopCurve


class VoltVAREnvironment(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        der_count: int = 10,
        episode_steps: int = 288,
        seed: int | None = None,
        unique_curves: bool = True,
    ):
        super().__init__()
        self.der_count = der_count
        self.episode_steps = episode_steps
        self.unique_curves = unique_curves
        self.rng = np.random.default_rng(seed)
        self.filter = BarrierFilter()

        self.action_dim = der_count * 4 if unique_curves else 4
        self.action_space = spaces.Box(
            low=0.82, high=1.18, shape=(self.action_dim,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(der_count * 6 + 2,),
            dtype=np.float32,
        )
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_index = 0
        self.loading = float(self.rng.uniform(0.75, 1.25))
        self.voltage = np.clip(
            1.03 - 0.09 * self.loading + self.rng.normal(0, 0.008, self.der_count),
            0.82,
            1.18,
        )
        self.curves = [
            DroopCurve(0.92, 0.98, 1.02, 1.08, 0.44)
            for _ in range(self.der_count)
        ]
        return self._observation(), {}

    def _observation(self):
        curve_values = np.array(
            [[c.v1, c.v2, c.v3, c.v4, c.q_limit] for c in self.curves],
            dtype=np.float32,
        ).ravel()
        return np.concatenate(
            [curve_values, self.voltage.astype(np.float32),
             np.array([self.loading, 0.0], dtype=np.float32)]
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.nan_to_num(action, nan=1.0)
        if self.action_dim == 4:
            action = np.tile(action, (self.der_count, 1))
        else:
            action = action.reshape(self.der_count, 4)

        barrier_penalty = 0.0
        distance_penalty = 0.0
        q_outputs = np.zeros(self.der_count, dtype=np.float32)
        for i in range(self.der_count):
            v1, v2, v3, v4 = np.sort(action[i])
            candidate = DroopCurve(float(v1), float(v2), float(v3), float(v4), 0.44)
            candidate, penalty = self.filter.project(candidate)
            barrier_penalty += penalty

            base_distance = abs(0.98 - 0.92) + abs(1.08 - 1.02)
            distance = abs(candidate.v2 - candidate.v1) + abs(candidate.v4 - candidate.v3)
            if distance > base_distance:
                distance_penalty += (distance - base_distance) ** 2

            q_outputs[i] = candidate.reactive_power(float(self.voltage[i]))
            self.curves[i] = candidate

        self.loading = float(np.clip(
            self.loading + self.rng.normal(0.0, 0.015),
            0.65,
            1.35,
        ))
        voltage_drop = 0.07 * (self.loading - 1.0)
        voltage_support = 0.035 * q_outputs
        self.voltage = np.clip(
            1.0 - voltage_drop - 0.03 * np.abs(q_outputs)
            + voltage_support
            + self.rng.normal(0, 0.006, self.der_count),
            0.82,
            1.18,
        )

        voltage_penalty = float(np.mean((self.voltage - 1.0) ** 2))
        loss_proxy = float(np.mean(np.abs(q_outputs)) + np.mean(np.abs(self.loading - 1.0)))
        reward = -(voltage_penalty + 0.1 * loss_proxy
                   + barrier_penalty / self.der_count
                   + distance_penalty / self.der_count)

        self.step_index += 1
        terminated = False
        truncated = self.step_index >= self.episode_steps
        info = {
            "mean_voltage": float(np.mean(self.voltage)),
            "voltage_penalty": voltage_penalty,
            "loss_proxy": loss_proxy,
            "barrier_penalty": barrier_penalty,
            "compliant": all(c.validate() for c in self.curves),
        }
        return self._observation(), float(reward), terminated, truncated, info
