from __future__ import annotations

import math

import gymnasium as gym

from .ev_charging_opendss import OpenDSSChargingEnvironment


class IncrementalConstraintPenalty(gym.Wrapper):
    """Replace the environment's fixed penalty with a fixed or adaptive multiplier."""

    def __init__(
        self,
        env: OpenDSSChargingEnvironment,
        *,
        initial_multiplier: float,
        dual_rate: float,
        cost_limit: float,
        maximum_multiplier: float,
    ) -> None:
        super().__init__(env)
        if not all(math.isfinite(value) for value in (initial_multiplier, dual_rate, cost_limit, maximum_multiplier)):
            raise ValueError("Multiplier, dual rate, and cost limit must be finite")
        if initial_multiplier < 0 or dual_rate < 0 or cost_limit < 0:
            raise ValueError("Multiplier, dual rate, and cost limit must be non-negative")
        if maximum_multiplier < initial_multiplier:
            raise ValueError("Maximum multiplier must be at least the initial multiplier")
        if env.reward_scale != 1.0:
            raise ValueError("IncrementalConstraintPenalty requires an environment reward scale of 1")
        self.multiplier = float(initial_multiplier)
        self.dual_rate = float(dual_rate)
        self.cost_limit = float(cost_limit)
        self.maximum_multiplier = float(maximum_multiplier)
        self.episode_cost = 0.0
        self.episode_number = 0
        self.history: list[dict[str, float | int]] = []

    def reset(self, **kwargs):
        self.episode_cost = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        cost = float(info["incremental_constraint_violation_score"])
        original_penalty = float(info["constraint_violation_penalty"])
        if not math.isfinite(cost) or cost < 0 or not math.isfinite(original_penalty):
            raise ValueError("Environment returned an invalid incremental constraint cost")
        if abs(original_penalty - 100.0 * cost) > 1e-8:
            raise ValueError("Environment penalty must equal 100 times the incremental constraint score")
        applied_multiplier = self.multiplier
        reward = float(reward) + original_penalty - applied_multiplier * cost
        self.episode_cost += cost
        info = {
            **info,
            "lagrangian_cost": cost,
            "lagrangian_multiplier": applied_multiplier,
            "lagrangian_reward": reward,
        }
        if terminated or truncated:
            self.episode_number += 1
            self.multiplier = min(
                self.maximum_multiplier,
                max(0.0, self.multiplier + self.dual_rate * (self.episode_cost - self.cost_limit)),
            )
            self.history.append({
                "episode": self.episode_number,
                "cost": self.episode_cost,
                "multiplier_used": applied_multiplier,
                "next_multiplier": self.multiplier,
            })
        return observation, reward, terminated, truncated, info
