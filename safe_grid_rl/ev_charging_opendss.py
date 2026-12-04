from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


ROOT = Path(__file__).resolve().parents[1]
FEEDER_DIR = ROOT / "feeder" / "123Bus"
MASTER_FILE = FEEDER_DIR / "IEEE123Master.dss"
EV_CONNECTIONS = (
    ("37", 1),
    ("71", 1),
    ("66", 3),
    ("96", 2),
    ("49", 1),
    ("49", 2),
    ("49", 3),
)
IMPORT_TARIFF_USD_PER_KWH = np.array(
    [0.11] * 6
    + [0.18] * 9
    + [0.32] * 5
    + [0.18] * 2
    + [0.13] * 2,
    dtype=float,
)


@dataclass(frozen=True)
class EVSession:
    arrival_hour: int
    departure_hour: int
    requested_energy_kwh: float
    initial_energy_kwh: float
    battery_capacity_kwh: float
    maximum_power_kw: float
    bus: str
    phase: int


class OpenDSSChargingEnvironment(gym.Env):
    """IEEE 123-bus EV environment; actions are block-ordered signed P then Q."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        ev_count: int = 10,
        seed: int | None = None,
        load_multiplier: float = 1.0,
        pv_nameplate_kw: float = 600.0,
        arrival_pattern: str = "uniform",
        reward_timing: str = "delayed",
        reward_scale: float = 1.0,
        tariff_cost_weight: float = 0.25,
        filter_enabled: bool = True,
        voltage_limits_pu: tuple[float, float] = (0.95, 1.05),
        transformer_limit_pu: float = 1.0,
        filter_iterations: int = 14,
        line_thermal_limit_amperes: float | None = None,
        import_tariff_usd_per_kwh: np.ndarray | None = None,
        export_tariff_usd_per_kwh: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        try:
            from opendssdirect import dss
        except ImportError as exc:
            raise RuntimeError(
                'Install the optional OpenDSS dependency with `pip install -e ".[opendss]"`.'
            ) from exc

        if ev_count < 1:
            raise ValueError("ev_count must be positive")
        if not np.isfinite(load_multiplier) or load_multiplier <= 0:
            raise ValueError("load_multiplier must be finite and positive")
        if not np.isfinite(pv_nameplate_kw) or pv_nameplate_kw < 0:
            raise ValueError("pv_nameplate_kw must be finite and non-negative")
        if arrival_pattern not in {"uniform", "evening_cluster"}:
            raise ValueError("arrival_pattern must be 'uniform' or 'evening_cluster'")
        if reward_timing not in {"delayed", "dense"}:
            raise ValueError("reward_timing must be 'delayed' or 'dense'")
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        if not np.isfinite(tariff_cost_weight) or tariff_cost_weight < 0:
            raise ValueError("tariff_cost_weight must be finite and non-negative")
        if voltage_limits_pu[0] >= voltage_limits_pu[1]:
            raise ValueError("voltage_limits_pu must be an increasing pair")
        if transformer_limit_pu <= 0:
            raise ValueError("transformer_limit_pu must be positive")
        if filter_iterations < 1:
            raise ValueError("filter_iterations must be positive")
        if line_thermal_limit_amperes is not None and (
            not np.isfinite(line_thermal_limit_amperes) or line_thermal_limit_amperes <= 0
        ):
            raise ValueError("line_thermal_limit_amperes must be finite and positive")
        if not MASTER_FILE.is_file():
            raise FileNotFoundError(f"IEEE 123-bus master file not found: {MASTER_FILE}")

        self._dss = dss
        self.ev_count = ev_count
        self.episode_steps = 24
        self.interval_hours = 1.0
        self.load_multiplier = float(load_multiplier)
        self.pv_nameplate_kw = float(pv_nameplate_kw)
        self.arrival_pattern = arrival_pattern
        self.reward_timing = reward_timing
        self.reward_scale = float(reward_scale)
        self.tariff_cost_weight = float(tariff_cost_weight)
        self.filter_enabled = filter_enabled
        self.voltage_min_pu, self.voltage_max_pu = voltage_limits_pu
        self.transformer_limit_pu = float(transformer_limit_pu)
        self.filter_iterations = filter_iterations
        self.line_thermal_limit_amperes = line_thermal_limit_amperes
        self.rng = np.random.default_rng(seed)
        self.import_tariff = self._validate_tariff(
            IMPORT_TARIFF_USD_PER_KWH
            if import_tariff_usd_per_kwh is None
            else import_tariff_usd_per_kwh,
            "import_tariff_usd_per_kwh",
        )
        self.export_tariff = self._validate_tariff(
            np.full(24, 0.05)
            if export_tariff_usd_per_kwh is None
            else export_tariff_usd_per_kwh,
            "export_tariff_usd_per_kwh",
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2 * ev_count,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(8 + 8 * ev_count,),
            dtype=np.float32,
        )
        self._annual_load_shape, self._annual_pv_shape = self._read_profiles()
        self.profile_day_count = self._annual_load_shape.size // self.episode_steps
        self.reset(seed=seed)

    @staticmethod
    def _validate_tariff(values: np.ndarray, name: str) -> np.ndarray:
        tariff = np.asarray(values, dtype=float)
        if tariff.shape != (24,) or not np.all(np.isfinite(tariff)):
            raise ValueError(f"{name} must contain 24 finite hourly prices")
        if np.any(tariff < 0):
            raise ValueError(f"{name} cannot contain negative prices")
        return tariff.copy()

    @staticmethod
    def _read_profiles() -> tuple[np.ndarray, np.ndarray]:
        load_profiles = []
        for index in range(1, 4):
            path = FEEDER_DIR / f"LoadShape{index}.CSV"
            if not path.is_file():
                raise FileNotFoundError(f"IEEE 123-bus load profile not found: {path}")
            load_profiles.append(pd.read_csv(path)["Load(kW)"].to_numpy(dtype=float))
        load_shape = np.mean(load_profiles, axis=0)
        usable_steps = (load_shape.size // 24) * 24
        load_shape = load_shape[:usable_steps]
        load_shape /= float(np.mean(load_shape))
        pv_path = FEEDER_DIR / "pv_profile_60min.csv"
        if not pv_path.is_file():
            raise FileNotFoundError(f"IEEE 123-bus PV profile not found: {pv_path}")
        pv_shape = pd.read_csv(pv_path)["Power(kW)"].to_numpy(dtype=float)[:usable_steps]
        peak = float(np.max(pv_shape))
        if usable_steps < 24 or pv_shape.size != usable_steps or peak <= 0:
            raise ValueError("The feeder profiles must provide complete hourly days and positive PV")
        return load_shape, pv_shape / peak

    def _reset_circuit(self) -> None:
        dss = self._dss
        dss.Command("ClearAll")
        dss.Command(f"Redirect '{MASTER_FILE}'")
        dss.Command("Set ControlMode=STATIC")
        dss.Command("Set Mode=Snapshot")
        dss.Command(
            "New Generator.EVStudyPV phases=3 bus1=83 conn=wye "
            "model=1 kV=4.16 kW=0 kvar=0 "
            f"kVA={max(self.pv_nameplate_kw, 1.0):.6f}"
        )
        for index, (bus, phase) in enumerate(self._session_connections):
            dss.Command(
                f"New Load.EVCharge{index} phases=1 bus1={bus}.{phase} "
                "conn=wye model=1 kV=2.4 kW=0 kvar=0"
            )
            dss.Command(
                f"New Generator.EVDischarge{index} phases=1 bus1={bus}.{phase} "
                "conn=wye model=1 kV=2.4 kW=0 kvar=0 "
                f"kVA={self.apparent_power_kva[index]:.6f}"
            )
        if dss.Error.Number() != 0:
            raise RuntimeError(f"OpenDSS reported setup error: {dss.Error.Description()}")

    def _generate_sessions(self) -> tuple[EVSession, ...]:
        sessions = []
        for index in range(self.ev_count):
            if self.arrival_pattern == "evening_cluster":
                arrival = int(self.rng.integers(16, 19))
            else:
                arrival = int(self.rng.integers(0, 17))
            duration = int(self.rng.integers(5, 10))
            departure = min(24, arrival + duration)
            initial_soc = float(self.rng.uniform(0.1, 0.6))
            requested_energy = float(self.rng.uniform(12.0, 32.0))
            battery_capacity = requested_energy / max(1.0 - initial_soc, 0.2)
            sessions.append(
                EVSession(
                    arrival_hour=arrival,
                    departure_hour=departure,
                    requested_energy_kwh=requested_energy,
                    initial_energy_kwh=initial_soc * battery_capacity,
                    battery_capacity_kwh=battery_capacity,
                    maximum_power_kw=float(self.rng.choice([6.6, 11.0, 22.0])),
                    bus=self._session_connections[index][0],
                    phase=self._session_connections[index][1],
                )
            )
        return tuple(sessions)

    @property
    def apparent_power_kva(self) -> np.ndarray:
        return self.maximum_power_kw / 0.9

    @property
    def maximum_power_kw(self) -> np.ndarray:
        return np.asarray(
            [session.maximum_power_kw for session in self.sessions],
            dtype=float,
        )

    @property
    def connected(self) -> np.ndarray:
        if self.step_index >= self.episode_steps:
            return np.zeros(self.ev_count, dtype=bool)
        return np.asarray(
            [
                session.arrival_hour <= self.step_index < session.departure_hour
                for session in self.sessions
            ],
            dtype=bool,
        )

    def _set_exogenous_inputs(self, hour: int) -> None:
        dss = self._dss
        dss.Command(
            f"Set LoadMult={self.load_multiplier * self._load_shape[hour]:.8f}"
        )
        dss.Generators.Name("EVStudyPV")
        dss.Generators.kW(self.pv_nameplate_kw * float(self._pv_shape[hour]))
        dss.Generators.kvar(0.0)

    def _set_ev_power(self, active_kw: np.ndarray, reactive_kvar: np.ndarray) -> None:
        dss = self._dss
        for index, (active, reactive) in enumerate(zip(active_kw, reactive_kvar)):
            dss.Loads.Name(f"EVCharge{index}")
            if active >= 0.0:
                dss.Loads.kW(float(active))
                dss.Loads.kvar(float(reactive))
                dss.Generators.Name(f"EVDischarge{index}")
                dss.Generators.kW(0.0)
                dss.Generators.kvar(0.0)
            else:
                dss.Loads.kW(0.0)
                dss.Loads.kvar(0.0)
                dss.Generators.Name(f"EVDischarge{index}")
                dss.Generators.kW(float(-active))
                dss.Generators.kvar(float(-reactive))

    def _solve_and_measure(self) -> dict[str, float | int | bool]:
        dss = self._dss
        dss.Command("Solve")
        if not dss.Solution.Converged():
            raise RuntimeError(f"OpenDSS power flow did not converge at hour {self.step_index}")
        if dss.Error.Number() != 0:
            raise RuntimeError(f"OpenDSS solve error: {dss.Error.Description()}")

        voltages = np.asarray(dss.Circuit.AllBusMagPu(), dtype=float)
        valid = voltages[np.isfinite(voltages) & (voltages > 0.5)]
        if valid.size == 0:
            raise RuntimeError("OpenDSS returned no energized bus-voltage measurements")

        if dss.Circuit.SetActiveElement("Transformer.reg1a") == 0:
            raise RuntimeError("Could not read the IEEE 123-bus source transformer")
        powers = np.asarray(dss.CktElement.Powers(), dtype=float)
        if powers.size < 6:
            raise RuntimeError("OpenDSS returned incomplete source-transformer powers")
        active_kw = float(np.sum(powers[[0, 2, 4]]))
        reactive_kvar = float(np.sum(powers[[1, 3, 5]]))
        transformer_loading = float(np.hypot(active_kw, reactive_kvar) / 5000.0)
        low_violations = int(np.count_nonzero(valid < self.voltage_min_pu))
        high_violations = int(np.count_nonzero(valid > self.voltage_max_pu))
        transformer_excess = max(transformer_loading - self.transformer_limit_pu, 0.0)
        line_excess = 0.0
        line_violations = 0
        max_line_current = 0.0
        max_line_index = -1
        if self.line_thermal_limit_amperes is not None:
            self._line_names = list(dss.Lines.AllNames())
            for index, name in enumerate(self._line_names):
                if dss.Circuit.SetActiveElement(f"Line.{name}") == 0:
                    raise RuntimeError(f"Could not read line {name}")
                if not dss.CktElement.Enabled():
                    continue
                conductors = dss.CktElement.NumConductors()
                phases = dss.CktElement.NumPhases()
                terminals = dss.CktElement.NumTerminals()
                currents_mag_angle = np.asarray(dss.CktElement.CurrentsMagAng(), dtype=float)
                if (
                    phases < 1 or conductors < phases or terminals < 1
                    or currents_mag_angle.size != 2 * conductors * terminals
                ):
                    raise RuntimeError(f"OpenDSS returned incomplete line currents for {name}")
                currents = currents_mag_angle[::2]
                phase_currents = np.concatenate([
                    currents[terminal * conductors:terminal * conductors + phases]
                    for terminal in range(terminals)
                ])
                if not np.all(np.isfinite(phase_currents)):
                    raise RuntimeError(f"OpenDSS returned non-finite line currents for {name}")
                peak = float(np.max(phase_currents))
                if peak > max_line_current:
                    max_line_current = peak
                    max_line_index = index
                excess = max(peak / self.line_thermal_limit_amperes - 1.0, 0.0)
                line_excess += excess
                line_violations += int(excess > 1e-8)
            if max_line_index < 0:
                raise RuntimeError("OpenDSS returned no enabled line currents")
        violation_score = (
            low_violations
            + high_violations
            + 100.0 * transformer_excess
            + 100.0 * line_excess
        )
        return {
            "minimum_voltage_pu": float(np.min(valid)),
            "maximum_voltage_pu": float(np.max(valid)),
            "voltage_violation_count": low_violations + high_violations,
            "low_voltage_violation_count": low_violations,
            "high_voltage_violation_count": high_violations,
            "transformer_loading_pu": transformer_loading,
            "transformer_violation": int(transformer_excess > 0.0),
            "transformer_excess_pu": transformer_excess,
            "line_violation_count": line_violations,
            "line_excess_pu": line_excess,
            "maximum_line_current_amperes": max_line_current,
            "maximum_line_current_index": max_line_index,
            "constraint_violation_score": violation_score,
            "converged": True,
        }

    def _constraint_safe(
        self,
        measurements: dict[str, float | int | bool],
    ) -> bool:
        return (
            int(measurements["voltage_violation_count"]) == 0
            and float(measurements["transformer_excess_pu"]) <= 1e-8
            and int(measurements["line_violation_count"]) == 0
        )

    def _dispatch_with_filter(
        self,
        requested_p_kw: np.ndarray,
        requested_q_kvar: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | bool]]:
        mask = self.connected.astype(float)
        requested_p_kw = np.clip(requested_p_kw, -self.maximum_power_kw, self.maximum_power_kw) * mask
        soc_min = 0.1 * np.asarray(
            [session.battery_capacity_kwh for session in self.sessions],
            dtype=float,
        )
        charge_limit = np.maximum(self.capacity_kwh - self.soc_kwh, 0.0) / self.interval_hours
        discharge_limit = np.maximum(self.soc_kwh - soc_min, 0.0) / self.interval_hours
        requested_p_kw = np.clip(requested_p_kw, -discharge_limit, charge_limit)

        inverter_kva = self.apparent_power_kva
        q_limit = np.minimum(
            0.44 * inverter_kva,
            np.sqrt(np.maximum(inverter_kva**2 - requested_p_kw**2, 0.0)),
        )
        requested_q_kvar = np.clip(requested_q_kvar, -q_limit, q_limit) * mask

        zeros = np.zeros(self.ev_count, dtype=float)
        self._set_ev_power(zeros, zeros)
        baseline = self._solve_and_measure()
        self._set_ev_power(requested_p_kw, requested_q_kvar)
        candidate = self._solve_and_measure()
        requested_voltage_violations = int(candidate["voltage_violation_count"])
        requested_transformer_excess = float(candidate["transformer_excess_pu"])
        alpha = 1.0

        if self.filter_enabled and not self._constraint_safe(candidate):
            if self._constraint_safe(baseline):
                low, high = 0.0, 1.0
                for _ in range(self.filter_iterations):
                    middle = (low + high) / 2.0
                    self._set_ev_power(
                        requested_p_kw * middle,
                        requested_q_kvar * middle,
                    )
                    trial = self._solve_and_measure()
                    if self._constraint_safe(trial):
                        low = middle
                    else:
                        high = middle
                alpha = low
            else:
                alpha = 0.0
                best_score = float(baseline["constraint_violation_score"])
                for trial_alpha in np.linspace(0.1, 1.0, 10):
                    self._set_ev_power(
                        requested_p_kw * trial_alpha,
                        requested_q_kvar * trial_alpha,
                    )
                    trial = self._solve_and_measure()
                    score = float(trial["constraint_violation_score"])
                    if score < best_score - 1e-9 or (
                        abs(score - best_score) <= 1e-9 and trial_alpha > alpha
                    ):
                        alpha = float(trial_alpha)
                        best_score = score

        dispatched_p = requested_p_kw * alpha
        dispatched_q = requested_q_kvar * alpha
        self._set_ev_power(dispatched_p, dispatched_q)
        measurements = self._solve_and_measure()
        measurements.update(
            {
                "filter_alpha": float(alpha),
                "filter_activated": int(alpha < 1.0 - 1e-7),
                "filter_enabled": int(self.filter_enabled),
                "baseline_constraint_safe": int(self._constraint_safe(baseline)),
                "baseline_voltage_violation_count": int(
                    baseline["voltage_violation_count"]
                ),
                "baseline_transformer_excess_pu": float(
                    baseline["transformer_excess_pu"]
                ),
                "baseline_constraint_violation_score": float(
                    baseline["constraint_violation_score"]
                ),
                "baseline_line_violation_count": int(baseline["line_violation_count"]),
                "baseline_line_excess_pu": float(baseline["line_excess_pu"]),
                "filter_constraint_safe": int(self._constraint_safe(measurements)),
                "requested_voltage_violation_count": requested_voltage_violations,
                "requested_transformer_excess_pu": requested_transformer_excess,
                "requested_constraint_safe": int(self._constraint_safe(candidate)),
                "requested_active_kw": float(np.sum(requested_p_kw)),
                "dispatched_active_kw": float(np.sum(dispatched_p)),
                "dispatched_reactive_kvar": float(np.sum(dispatched_q)),
            }
        )
        return dispatched_p, dispatched_q, measurements

    def _satisfaction(self) -> np.ndarray:
        initial = np.asarray(
            [session.initial_energy_kwh for session in self.sessions],
            dtype=float,
        )
        return np.clip(
            (self.soc_kwh - initial)
            / np.asarray(
                [session.requested_energy_kwh for session in self.sessions],
                dtype=float,
            ),
            0.0,
            1.0,
        )

    def _observation(self) -> np.ndarray:
        hour = min(self.step_index, self.episode_steps - 1)
        connected = self.connected.astype(float)
        soc_fraction = self.soc_kwh / np.maximum(self.capacity_kwh, 1e-6)
        remaining = np.asarray(
            [
                max(0, session.departure_hour - self.step_index)
                for session in self.sessions
            ],
            dtype=float,
        )
        phase = np.asarray([session.phase for session in self.sessions])
        global_features = np.asarray(
            [
                hour / self.episode_steps,
                self.load_multiplier * self._load_shape[hour],
                self.pv_nameplate_kw * self._pv_shape[hour] / 1000.0,
                float(self.last_measurements["minimum_voltage_pu"]),
                float(self.last_measurements["maximum_voltage_pu"]),
                float(self.last_measurements["transformer_loading_pu"]),
                float(self.import_tariff[hour]),
                float(self.export_tariff[hour]),
            ],
            dtype=float,
        )
        vehicle_features = np.column_stack(
            [
                connected,
                soc_fraction,
                remaining / self.episode_steps,
                self.maximum_power_kw / 22.0,
                np.asarray(
                    [session.requested_energy_kwh for session in self.sessions],
                    dtype=float,
                )
                / 40.0,
                (phase == 1).astype(float),
                (phase == 2).astype(float),
                (phase == 3).astype(float),
            ]
        ).ravel()
        return np.concatenate([global_features, vehicle_features]).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict[str, float | int | str]]:
        super().reset(seed=seed)
        if options:
            unknown = set(options) - {"arrival_pattern", "load_multiplier"}
            if unknown:
                raise ValueError(f"Unsupported reset options: {sorted(unknown)}")
            if "arrival_pattern" in options:
                pattern = options["arrival_pattern"]
                if pattern not in {"uniform", "evening_cluster"}:
                    raise ValueError("arrival_pattern must be 'uniform' or 'evening_cluster'")
                self.arrival_pattern = pattern
            if "load_multiplier" in options:
                multiplier = float(options["load_multiplier"])
                if not np.isfinite(multiplier) or multiplier <= 0:
                    raise ValueError("reset load_multiplier must be finite and positive")
                self.load_multiplier = multiplier
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.profile_day_index = int(self.rng.integers(0, self.profile_day_count))
        start = self.profile_day_index * self.episode_steps
        stop = start + self.episode_steps
        self._load_shape = self._annual_load_shape[start:stop]
        self._pv_shape = self._annual_pv_shape[start:stop]
        self.step_index = 0
        self._session_connections = self._sample_connections()
        self.sessions = self._generate_sessions()
        self.capacity_kwh = np.asarray(
            [session.battery_capacity_kwh for session in self.sessions],
            dtype=float,
        )
        self.soc_kwh = np.asarray(
            [session.initial_energy_kwh for session in self.sessions],
            dtype=float,
        )
        self._reset_circuit()
        self._set_exogenous_inputs(0)
        self._set_ev_power(
            np.zeros(self.ev_count, dtype=float),
            np.zeros(self.ev_count, dtype=float),
        )
        self.last_measurements = self._solve_and_measure()
        self.total_import_cost_usd = 0.0
        self.total_export_revenue_usd = 0.0
        self.filter_activation_count = 0
        self.voltage_violation_steps = 0
        self.transformer_violation_steps = 0
        self._last_active_kw = np.zeros(self.ev_count, dtype=float)
        self._last_reactive_kvar = np.zeros(self.ev_count, dtype=float)
        return self._observation(), {
            "hour": 0,
            "minimum_voltage_pu": float(self.last_measurements["minimum_voltage_pu"]),
            "maximum_voltage_pu": float(self.last_measurements["maximum_voltage_pu"]),
            "transformer_loading_pu": float(self.last_measurements["transformer_loading_pu"]),
            "arrival_pattern": self.arrival_pattern,
            "profile_day_index": self.profile_day_index,
        }

    def _sample_connections(self) -> tuple[tuple[str, int], ...]:
        indices = self.rng.integers(0, len(EV_CONNECTIONS), size=self.ev_count)
        return tuple(EV_CONNECTIONS[int(index)] for index in indices)

    def _generate_sessions(self) -> tuple[EVSession, ...]:
        sessions = []
        for index in range(self.ev_count):
            if self.arrival_pattern == "evening_cluster":
                arrival = int(self.rng.integers(16, 19))
            else:
                arrival = int(self.rng.integers(0, 17))
            departure = min(24, arrival + int(self.rng.integers(5, 10)))
            initial_soc = float(self.rng.uniform(0.1, 0.6))
            requested = float(self.rng.uniform(12.0, 32.0))
            capacity = requested / max(1.0 - initial_soc, 0.2)
            bus, phase = self._session_connections[index]
            sessions.append(
                EVSession(
                    arrival_hour=arrival,
                    departure_hour=departure,
                    requested_energy_kwh=requested,
                    initial_energy_kwh=initial_soc * capacity,
                    battery_capacity_kwh=capacity,
                    maximum_power_kw=float(self.rng.choice([6.6, 11.0, 22.0])),
                    bus=bus,
                    phase=phase,
                )
            )
        return tuple(sessions)

    def step(self, action: np.ndarray):
        actions = np.asarray(action, dtype=float).reshape(-1)
        if actions.shape != (2 * self.ev_count,):
            raise ValueError(f"Action shape must be ({2 * self.ev_count},)")
        if not np.all(np.isfinite(actions)):
            raise ValueError("EV active/reactive power actions must be finite")
        if self.step_index >= self.episode_steps:
            raise RuntimeError("The episode has ended; call reset() before step().")

        actions = np.clip(actions, -1.0, 1.0)
        p_action = actions[: self.ev_count]
        q_action = actions[self.ev_count :]
        p_request = p_action * self.maximum_power_kw
        s_rated = self.apparent_power_kva
        q_limit = np.minimum(
            0.44 * s_rated,
            np.sqrt(np.maximum(s_rated**2 - p_request**2, 0.0)),
        )
        q_request = q_action * q_limit
        before_satisfaction = self._satisfaction()
        hour = self.step_index

        self._set_exogenous_inputs(hour)
        dispatched_p, dispatched_q, measurements = self._dispatch_with_filter(
            p_request,
            q_request,
        )
        charge = np.maximum(dispatched_p, 0.0)
        discharge = np.maximum(-dispatched_p, 0.0)
        self.soc_kwh += charge * self.interval_hours * 0.95
        self.soc_kwh -= discharge * self.interval_hours / 0.95
        self.soc_kwh = np.clip(
            self.soc_kwh,
            0.1 * self.capacity_kwh,
            self.capacity_kwh,
        )
        after_satisfaction = self._satisfaction()
        departed = np.asarray(
            [session.departure_hour == hour + 1 for session in self.sessions],
            dtype=bool,
        )
        satisfaction_at_departure = float(np.sum(after_satisfaction[departed]))
        departure_count = int(np.count_nonzero(departed))

        if self.reward_timing == "delayed":
            service_reward = (
                -2.0 * float(np.sum(1.0 - after_satisfaction[departed]))
                + 3.0 * satisfaction_at_departure
            )
        else:
            service_reward = (
                5.0 * float(np.sum(after_satisfaction - before_satisfaction))
                - 2.0 * departure_count
            )

        import_kwh = float(np.sum(charge) * self.interval_hours)
        export_kwh = float(np.sum(discharge) * self.interval_hours)
        import_cost = import_kwh * float(self.import_tariff[hour])
        export_revenue = export_kwh * float(self.export_tariff[hour])
        self.total_import_cost_usd += import_cost
        self.total_export_revenue_usd += export_revenue
        net_bill = import_cost - export_revenue
        reactive_energy_kvarh = float(np.sum(np.abs(dispatched_q)) * self.interval_hours)
        incremental_constraint_violation = max(
            float(measurements["constraint_violation_score"])
            - float(measurements["baseline_constraint_violation_score"]),
            0.0,
        )
        violation_penalty = 100.0 * incremental_constraint_violation
        raw_reward = (
            service_reward
            - self.tariff_cost_weight * net_bill
            - 0.001 * reactive_energy_kvarh
            - violation_penalty
        )
        reward = self.reward_scale * raw_reward
        self.filter_activation_count += int(measurements["filter_activated"])
        self.voltage_violation_steps += int(measurements["voltage_violation_count"] > 0)
        self.transformer_violation_steps += int(measurements["transformer_violation"])
        self._last_active_kw = dispatched_p.copy()
        self._last_reactive_kvar = dispatched_q.copy()
        self.last_measurements = measurements
        terminated = False
        self.step_index += 1
        truncated = self.step_index >= self.episode_steps
        if not truncated:
            self._set_exogenous_inputs(self.step_index)
            self._set_ev_power(
                self._last_active_kw * self.connected.astype(float),
                self._last_reactive_kvar * self.connected.astype(float),
            )
            self.last_measurements = self._solve_and_measure()

        info: dict[str, float | int | bool] = {
            **measurements,
            "hour": hour,
            "profile_day_index": self.profile_day_index,
            "import_energy_kwh": import_kwh,
            "export_energy_kwh": export_kwh,
            "import_cost_usd": import_cost,
            "export_revenue_usd": export_revenue,
            "net_bill_usd": net_bill,
            "reactive_energy_kvarh": reactive_energy_kvarh,
            "service_reward": service_reward,
            "incremental_constraint_violation_score": incremental_constraint_violation,
            "constraint_violation_penalty": violation_penalty,
            "reward": float(reward),
            "departure_count": departure_count,
            "mean_charging_satisfaction": float(np.mean(after_satisfaction)),
            "q10_session_satisfaction": float(np.quantile(after_satisfaction, 0.1)),
        }
        return self._observation(), float(reward), terminated, truncated, info

    def close(self) -> None:
        return None
