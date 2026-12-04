from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel


ROOT = Path(__file__).resolve().parents[1]
FEEDER_DIR = ROOT / "feeder" / "123Bus"


@dataclass(frozen=True)
class EVChargingScenario:
    arrival_step: int
    departure_step: int
    demand_kwh: float
    initial_soc_kwh: float
    max_power_kw: float

    @property
    def capacity_kwh(self) -> float:
        return max(self.demand_kwh + self.initial_soc_kwh, 1.0)


class EVChargingBarrierFilter:
    def __init__(
        self,
        voltage_min: float = 0.95,
        voltage_max: float = 1.05,
        transformer_limit_pu: float = 1.0,
    ) -> None:
        self.voltage_min = voltage_min
        self.voltage_max = voltage_max
        self.transformer_limit_pu = transformer_limit_pu

    def project(
        self,
        action: np.ndarray,
        *,
        soc_kwh: np.ndarray,
        capacity_kwh: np.ndarray,
        max_power_kw: np.ndarray,
        connected: np.ndarray,
        base_loading_pu: float,
        pv_pu: float,
        transformer_rating_kw: float,
        interval_hours: float,
    ) -> tuple[np.ndarray, dict[str, float | int]]:
        if not np.isfinite(interval_hours) or interval_hours <= 0:
            raise ValueError("interval_hours must be finite and positive")

        commands = np.asarray(action, dtype=float).reshape(-1)
        safe = np.clip(commands, 0.0, 1.0)
        max_power = np.asarray(max_power_kw, dtype=float)
        soc = np.asarray(soc_kwh, dtype=float)
        capacity = np.asarray(capacity_kwh, dtype=float)
        connected = np.asarray(connected, dtype=float)

        power = safe * max_power * connected

        remaining_energy = np.maximum(capacity - soc, 0.0)
        power = np.minimum(power, remaining_energy / interval_hours)

        aggregate_limit_kw = max(
            0.0,
            (self.transformer_limit_pu - max(0.0, base_loading_pu - 0.35 * pv_pu))
            * transformer_rating_kw,
        )
        aggregate = float(np.sum(power))
        transformer_scaled = False
        if aggregate > aggregate_limit_kw:
            scale = aggregate_limit_kw / max(aggregate, 1e-6)
            power *= scale
            transformer_scaled = True

        voltage_estimate = self._estimate_voltage(
            base_loading_pu,
            pv_pu,
            float(np.sum(power)),
            transformer_rating_kw,
        )
        voltage_scaled = False
        if voltage_estimate < self.voltage_min:
            voltage_scaled = True
            base_voltage = self._estimate_voltage(
                base_loading_pu,
                pv_pu,
                0.0,
                transformer_rating_kw,
            )
            if base_voltage >= self.voltage_min:
                low, high = 0.0, 1.0
                for _ in range(24):
                    scale = (low + high) / 2.0
                    candidate_voltage = self._estimate_voltage(
                        base_loading_pu,
                        pv_pu,
                        float(np.sum(power)) * scale,
                        transformer_rating_kw,
                    )
                    if candidate_voltage >= self.voltage_min:
                        low = scale
                    else:
                        high = scale
                power *= low

        safe = np.divide(power, np.maximum(max_power, 1e-6), out=np.zeros_like(power), where=max_power > 0)
        return safe.astype(np.float32), {
            "transformer_scaled": int(transformer_scaled),
            "voltage_scaled": int(voltage_scaled),
            "dispatched_kw": float(np.sum(power)),
        }

    @staticmethod
    def _estimate_voltage(
        base_loading_pu: float,
        pv_pu: float,
        charging_kw: float,
        transformer_rating_kw: float = 500.0,
    ) -> float:
        voltage = 1.01 - 0.055 * (base_loading_pu - 1.0)
        voltage += 0.018 * pv_pu
        voltage -= charging_kw / transformer_rating_kw * 0.08
        return float(np.clip(voltage, 0.82, 1.18))


class EVChargingGPMonitor:
    def __init__(self, random_state: int = 42) -> None:
        kernel = 1.0 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        kernel += WhiteKernel(noise_level=1e-3)
        self.model = GaussianProcessClassifier(
            kernel=kernel,
            random_state=random_state,
            n_restarts_optimizer=1,
            max_iter_predict=100,
        )
        self.threshold = 0.90
        self.is_fitted = False

    def fit(
        self,
        in_distribution_states: np.ndarray,
        *,
        ood_fraction: float = 0.25,
        seed: int = 42,
    ) -> "EVChargingGPMonitor":
        clean = np.asarray(in_distribution_states, dtype=float)
        if clean.ndim != 2 or clean.shape[0] < 2:
            raise ValueError("in_distribution_states must be a two-dimensional array with at least two rows")

        rng = np.random.default_rng(seed)
        ood_count = max(2, int(clean.shape[0] * ood_fraction))
        indices = rng.integers(0, clean.shape[0], size=ood_count)
        ood = clean[indices].copy()
        ood += rng.normal(0.0, 0.12, size=ood.shape)

        x = np.vstack([clean, ood])
        y = np.concatenate(
            [
                np.zeros(clean.shape[0], dtype=int),
                np.ones(ood.shape[0], dtype=int),
            ]
        )
        self.model.fit(x, y)
        self.is_fitted = True
        return self

    def predict(self, state: np.ndarray) -> dict[str, float | bool]:
        if not self.is_fitted:
            raise RuntimeError("Fit the EV charging GP monitor before prediction")
        vector = np.asarray(state, dtype=float).reshape(1, -1)
        probabilities = self.model.predict_proba(vector)[0]
        in_distribution_probability = float(probabilities[0])
        is_ood = in_distribution_probability < self.threshold
        return {
            "in_distribution_probability": in_distribution_probability,
            "ood_probability": float(probabilities[-1]),
            "is_ood": bool(is_ood),
        }


class EVChargingEnvironment(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        ev_count: int = 10,
        episode_steps: int = 96,
        transformer_rating_kw: float = 500.0,
        seed: int | None = None,
        load_scale: float = 1.25,
        transformer_violation_tolerance_pu: float = 0.0,
    ) -> None:
        super().__init__()
        if ev_count < 1:
            raise ValueError("ev_count must be positive")
        if episode_steps < 1:
            raise ValueError("episode_steps must be positive")
        if transformer_rating_kw <= 0:
            raise ValueError("transformer_rating_kw must be positive")
        if not np.isfinite(transformer_violation_tolerance_pu) or transformer_violation_tolerance_pu < 0:
            raise ValueError("transformer_violation_tolerance_pu must be finite and non-negative")

        self.ev_count = ev_count
        self.episode_steps = episode_steps
        self.transformer_rating_kw = transformer_rating_kw
        self.load_scale = load_scale
        self.transformer_violation_tolerance_pu = transformer_violation_tolerance_pu
        self.rng = np.random.default_rng(seed)
        self.filter = EVChargingBarrierFilter()

        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(ev_count,),
            dtype=np.float32,
        )
        observation_dim = 3 + ev_count * 4
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_dim,),
            dtype=np.float32,
        )
        self._profile_load, self._profile_pv = self._load_profiles()
        self.reset(seed=seed)

    def _load_profiles(self) -> tuple[np.ndarray, np.ndarray]:
        load_profiles = []
        for index in range(1, 4):
            path = FEEDER_DIR / f"LoadShape{index}.CSV"
            if not path.exists():
                load_profiles = []
                break
            values = pd.read_csv(path)["Load(kW)"].to_numpy(dtype=float)
            load_profiles.append(values[:24])

        pv_path = FEEDER_DIR / "pv_profile_60min.csv"
        if not pv_path.exists():
            raise FileNotFoundError(f"Local IEEE 123-bus PV profile not found: {pv_path}")
        pv_values = pd.read_csv(pv_path)["Power(kW)"].to_numpy(dtype=float)

        if not load_profiles:
            raise FileNotFoundError(f"Local IEEE 123-bus load profiles not found in {FEEDER_DIR}")
        load_values = np.mean(load_profiles, axis=0)

        pv_values = pv_values[:24]
        if pv_values.size < 24:
            pv_values = np.resize(pv_values, 24)
        pv_peak = float(np.max(pv_values))
        pv_values = pv_values / pv_peak if pv_peak > 0 else pv_values

        if len(load_values) < 24:
            load_values = np.resize(load_values, 24)
        load_values = load_values * self.load_scale
        peak_loading_pu = min(0.95, 0.64 * self.load_scale)
        load_profile_pu = peak_loading_pu * load_values / max(float(np.max(load_values)), 1e-6)

        if self.episode_steps == 96:
            load_profile = np.repeat(load_profile_pu, 4)
            pv_profile = np.repeat(pv_values, 4)
        elif self.episode_steps == 288:
            load_profile = np.repeat(load_profile_pu, 12)
            pv_profile = np.repeat(pv_values, 12)
        else:
            load_profile = np.interp(
                np.linspace(0, 23, self.episode_steps),
                np.arange(24),
                load_profile_pu,
            )
            pv_profile = np.interp(
                np.linspace(0, 23, self.episode_steps),
                np.arange(24),
                pv_values,
            )
        return load_profile.astype(float), pv_profile.astype(float)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        _ = options
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_index = 0
        self.scenarios = self._generate_scenarios()
        self.connected = np.zeros(self.ev_count, dtype=float)
        self.soc_kwh = np.array(
            [scenario.initial_soc_kwh for scenario in self.scenarios],
            dtype=float,
        )
        self.capacity_kwh = np.array(
            [scenario.capacity_kwh for scenario in self.scenarios],
            dtype=float,
        )
        self.max_power_kw = np.array(
            [scenario.max_power_kw for scenario in self.scenarios],
            dtype=float,
        )
        self.completed_kwh = np.zeros(self.ev_count, dtype=float)
        self.episode_dispatch_kw = []
        self.total_charging_satisfaction = 0.0
        self.voltage_violation_count = 0
        self.transformer_violation_count = 0
        self.barrier_activation_count = 0

        return self._observation(), {"step": 0}

    def _generate_scenarios(self) -> tuple[EVChargingScenario, ...]:
        total_profile_steps = len(self._profile_load)
        scenarios = []
        for ev_index in range(self.ev_count):
            if ev_index < self.ev_count // 2:
                arrival = int(self.rng.integers(0, max(1, total_profile_steps // 3)))
            else:
                arrival = int(self.rng.integers(total_profile_steps // 2, max(total_profile_steps // 2 + 1, total_profile_steps)))
            departure = min(
                total_profile_steps,
                arrival + int(self.rng.integers(max(8, total_profile_steps // 8), max(9, total_profile_steps // 3))),
            )
            initial_soc = float(self.rng.uniform(0.05, 0.55))
            demand = float(self.rng.uniform(12.0, 32.0))
            capacity = demand / max(0.2, 1.0 - initial_soc)
            max_power = float(self.rng.choice([6.6, 11.0, 22.0]))
            initial_soc_kwh = initial_soc * capacity
            scenarios.append(
                EVChargingScenario(
                    arrival_step=arrival,
                    departure_step=departure,
                    demand_kwh=demand,
                    initial_soc_kwh=initial_soc_kwh,
                    max_power_kw=max_power,
                )
            )
        return tuple(scenarios)

    def _departure_remaining(self) -> np.ndarray:
        return np.array(
            [
                max(0.0, scenario.departure_step - self.step_index)
                for scenario in self.scenarios
            ],
            dtype=float,
        )

    def _observation(self) -> np.ndarray:
        profile_index = self.step_index % len(self._profile_load)
        for ev_index, scenario in enumerate(self.scenarios):
            self.connected[ev_index] = (
                1.0
                if scenario.arrival_step <= self.step_index < scenario.departure_step
                else 0.0
            )

        load = float(self._profile_load[profile_index])
        pv = float(self._profile_pv[profile_index])
        soc_fraction = np.divide(
            self.soc_kwh,
            np.maximum(self.capacity_kwh, 1e-6),
            out=np.zeros_like(self.soc_kwh),
            where=self.capacity_kwh > 0,
        )
        departure_remaining = self._departure_remaining()
        max_departure = max(1.0, float(len(self._profile_load)))
        voltage = self.filter._estimate_voltage(
            load,
            pv,
            0.0,
            self.transformer_rating_kw,
        )
        ev_features = np.column_stack(
            [
                self.connected,
                soc_fraction,
                departure_remaining / max_departure,
                self.max_power_kw / 22.0,
            ]
        ).ravel()
        global_features = np.array([load, pv, voltage], dtype=float)
        return np.concatenate([global_features, ev_features]).astype(np.float32)

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (self.ev_count,):
            raise ValueError(f"Action shape must be ({self.ev_count},)")
        if not np.all(np.isfinite(action)):
            raise ValueError("EV charging actions must be finite")

        profile_index = self.step_index % len(self._profile_load)
        base_loading_pu = float(self._profile_load[profile_index])
        pv_pu = float(self._profile_pv[profile_index])
        interval_hours = 24.0 / len(self._profile_load) if self._profile_load.size else 1.0
        safe_action, barrier_info = self.filter.project(
            action,
            soc_kwh=self.soc_kwh,
            capacity_kwh=self.capacity_kwh,
            max_power_kw=self.max_power_kw,
            connected=self.connected,
            base_loading_pu=base_loading_pu,
            pv_pu=pv_pu,
            transformer_rating_kw=self.transformer_rating_kw,
            interval_hours=interval_hours,
        )
        dispatched = safe_action * self.max_power_kw * self.connected
        for ev_index, power_kw in enumerate(dispatched):
            added_kwh = float(power_kw) * interval_hours
            self.soc_kwh[ev_index] = min(
                self.capacity_kwh[ev_index],
                self.soc_kwh[ev_index] + added_kwh,
            )

        dispatched_kw = float(np.sum(dispatched))
        self.episode_dispatch_kw.append(dispatched_kw)
        transformer_loading = (
            max(0.0, base_loading_pu - 0.35 * pv_pu)
            + dispatched_kw / self.transformer_rating_kw
        )

        voltage = self.filter._estimate_voltage(
            base_loading_pu,
            pv_pu,
            dispatched_kw,
            self.transformer_rating_kw,
        )
        voltage_violation = voltage < self.filter.voltage_min or voltage > self.filter.voltage_max
        transformer_violation = (
            transformer_loading
            > self.filter.transformer_limit_pu + self.transformer_violation_tolerance_pu
        )
        self.voltage_violation_count += int(voltage_violation)
        self.transformer_violation_count += int(transformer_violation)
        if barrier_info["transformer_scaled"] or barrier_info["voltage_scaled"]:
            self.barrier_activation_count += 1

        satisfaction = 0.0
        unmet = 0.0
        for ev_index, scenario in enumerate(self.scenarios):
            if (
                scenario.departure_step == self.step_index
                or (
                    scenario.departure_step == self.step_index + 1
                    and self.step_index + 1 >= len(self._profile_load)
                )
            ):
                fraction = np.clip(
                    (self.soc_kwh[ev_index] - scenario.initial_soc_kwh)
                    / max(scenario.demand_kwh, 1e-6),
                    0.0,
                    1.0,
                )
                satisfaction += fraction
                unmet += 1.0 - fraction
        peak_penalty = max(0.0, dispatched_kw / self.transformer_rating_kw - 0.8)
        reward = (
            -0.001 * dispatched_kw
            -5.0 * peak_penalty
            -10.0 * int(voltage_violation)
            -10.0 * int(transformer_violation)
            -2.0 * unmet
            +3.0 * satisfaction
        )

        self.step_index += 1
        terminated = False
        truncated = self.step_index >= self.episode_steps
        completed = float(np.mean(
            [
                np.clip(
                    (self.soc_kwh[i] - scenario.initial_soc_kwh)
                    / max(scenario.demand_kwh, 1e-6),
                    0.0,
                    1.0,
                )
                for i, scenario in enumerate(self.scenarios)
            ]
        ))
        info = {
            "mean_voltage_pu": float(voltage),
            "transformer_loading_pu": float(transformer_loading),
            "dispatched_kw": dispatched_kw,
            "voltage_violation": bool(voltage_violation),
            "transformer_violation": bool(transformer_violation),
            "barrier_activation": bool(
                barrier_info["transformer_scaled"] or barrier_info["voltage_scaled"]
            ),
            "charging_satisfaction": completed,
            "episode_charging_satisfaction": completed,
            "barrier_info": barrier_info,
        }
        return self._observation(), float(reward), terminated, truncated, info


def evaluate_ev_policy(
    env: EVChargingEnvironment,
    policy,
    *,
    episodes: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    returns = []
    voltage_violations = []
    transformer_violations = []
    satisfaction = []
    barrier_activation = []
    peak_dispatch = []

    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        total_return = 0.0
        episode_voltage = 0
        episode_transformer = 0
        episode_barrier = 0
        episode_peak = 0.0

        for _ in range(env.episode_steps):
            action = policy(observation, env)
            observation, reward, terminated, truncated, info = env.step(action)
            total_return += reward
            episode_voltage += int(info["voltage_violation"])
            episode_transformer += int(info["transformer_violation"])
            episode_barrier += int(info["barrier_activation"])
            episode_peak = max(episode_peak, float(info["dispatched_kw"]))
            if terminated or truncated:
                break

        returns.append(total_return)
        voltage_violations.append(episode_voltage)
        transformer_violations.append(episode_transformer)
        satisfaction.append(float(info["charging_satisfaction"]))
        barrier_activation.append(episode_barrier)
        peak_dispatch.append(episode_peak)

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_voltage_violations": float(np.mean(voltage_violations)),
        "mean_transformer_violations": float(np.mean(transformer_violations)),
        "mean_charging_satisfaction": float(np.mean(satisfaction)),
        "mean_barrier_activation_steps": float(np.mean(barrier_activation)),
        "peak_dispatch_kw": float(np.mean(peak_dispatch)),
    }


def uncontrolled_ev_policy(observation: np.ndarray, env: EVChargingEnvironment) -> np.ndarray:
    del observation
    return env.connected.copy()


def fair_ev_policy(observation: np.ndarray, env: EVChargingEnvironment) -> np.ndarray:
    del observation
    action = np.zeros(env.ev_count, dtype=np.float32)
    connected = env.connected > 0.5
    if np.any(connected):
        remaining = env.capacity_kwh - env.soc_kwh
        urgency = np.clip(
            remaining
            / np.maximum(env._departure_remaining() * (24.0 / env.episode_steps), 1.0),
            0.0,
            22.0,
        )
        for ev_index in np.flatnonzero(connected):
            action[ev_index] = np.clip(
                urgency[ev_index] / env.max_power_kw[ev_index],
                0.0,
                1.0,
            )
    return action
