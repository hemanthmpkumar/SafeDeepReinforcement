from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from opendssdirect import dss


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATA = ROOT / "third_party" / "DSS-Gymnasium"
PROFILE_DIR = PUBLIC_DATA / "Local_PV_Q_Setpoint_Adj"


@dataclass(frozen=True)
class FeederSpec:
    name: str
    directory: Path
    master_file: str
    bus: str
    bus_phase: str
    pcc_node: int | None
    phases: int
    kv: float
    connection: str
    voltage_bases: tuple[float, ...]


FEEDERS = {
    "ieee13": FeederSpec(
        name="IEEE 13-bus",
        directory=PUBLIC_DATA / "13Bus",
        master_file="IEEE13Nodeckt.dss",
        bus="675",
        bus_phase="675.1",
        pcc_node=1,
        phases=1,
        kv=2.4,
        connection="wye",
        voltage_bases=(115.0, 4.16, 0.48),
    ),
    "ieee34": FeederSpec(
        name="IEEE 34-bus",
        directory=PUBLIC_DATA / "34Bus",
        master_file="ieee34Mod1.dss",
        bus="890",
        bus_phase="890",
        pcc_node=None,
        phases=3,
        kv=4.16,
        connection="delta",
        voltage_bases=(69.0, 24.9, 4.16, 0.48),
    ),
}


def load_public_profiles(
    *,
    start: str = "2006-06-01",
    end: str = "2006-08-30 00:00",
    interval_seconds: int = 15,
    load_scale: float = 1.25,
) -> pd.DataFrame:
    if interval_seconds <= 0 or 3600 % interval_seconds:
        raise ValueError("interval_seconds must be a positive divisor of 3600")
    if load_scale <= 0:
        raise ValueError("load_scale must be positive")
    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    if end_time <= start_time:
        raise ValueError("end must be later than start")

    source = pd.read_csv(PROFILE_DIR / "pv_profile_60min.csv")
    timestamps = pd.to_datetime(source["LocalTime"], format="%m/%d/%Y %H:%M")
    pv = pd.Series(source["Power(kW)"].to_numpy(dtype=float), index=timestamps)
    frequency = f"{interval_seconds}s"
    pv = pv.loc[start_time:end_time].resample(frequency).interpolate("time")
    pv = pv.iloc[:-1]

    load_profiles = []
    for index in range(1, 4):
        source = pd.read_csv(PROFILE_DIR / f"LoadShape{index}.CSV")
        times = pd.to_datetime(source["LocalTime"], format="%m/%d/%Y %H:%M")
        profile = pd.Series(source["Load(kW)"].to_numpy(dtype=float), index=times)
        load_profiles.append(
            profile.loc[start_time:end_time]
            .resample(frequency)
            .interpolate("time")
            .iloc[:-1]
        )

    load = pd.concat(load_profiles, axis=1).mean(axis=1).reindex(pv.index)
    load = load / float(load.mean()) * load_scale
    pv = pv / float(pv.max())
    return pd.DataFrame(
        {
            "timestamp": pv.index,
            "load_multiplier": load.to_numpy(dtype=float),
            "pv_irradiance": pv.to_numpy(dtype=float),
        }
    ).reset_index(drop=True)


class PublicSinglePVEnv(gym.Env):
    """Local PV volt-VAR DQN environment on a public IEEE feeder model."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        feeder: str,
        *,
        interval_seconds: int = 15,
        load_scale: float = 1.25,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        try:
            self.spec = FEEDERS[feeder]
        except KeyError as exc:
            raise ValueError(f"Unknown public feeder: {feeder}") from exc

        self.profiles = load_public_profiles(
            interval_seconds=interval_seconds,
            load_scale=load_scale,
        )
        self.interval_seconds = interval_seconds
        self._load_multipliers = self.profiles["load_multiplier"].to_numpy(dtype=float)
        self._pv_irradiance = self.profiles["pv_irradiance"].to_numpy(dtype=float)
        self._timestamps = self.profiles["timestamp"].to_numpy()
        self.rng = np.random.default_rng(seed)
        self.rating_kva = 500.0
        self.pmpp_kw = 500.0
        self.q_limit_kvar = 0.44 * self.rating_kva
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32),
            high=np.array([2.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.current_step = 0
        self.current_q_kvar = 0.0
        self.current_voltage_pu = 1.0
        self._closed = False

    def _compile_feeder(self) -> None:
        if not self.spec.directory.is_dir():
            raise FileNotFoundError(f"Public feeder directory not found: {self.spec.directory}")

        master_file = self.spec.directory / self.spec.master_file
        dss.Command("ClearAll")
        dss.Command(f'Redirect "{master_file}"')
        dss.Command("Set ControlMode=OFF")
        dss.Command("Set Mode=Snapshot")
        dss.Command(
            f"Set voltagebases=[{' '.join(str(value) for value in self.spec.voltage_bases)}]"
        )
        dss.Command("CalcVoltageBases")
        dss.Command(
            f"New PVSystem.PVagent phases={self.spec.phases} "
            f"bus1={self.spec.bus_phase} kV={self.spec.kv} "
            f"kVA={self.rating_kva} Pmpp={self.pmpp_kw} "
            f"irradiance=0 conn={self.spec.connection} "
            f"%cutin=0.01 %cutout=0.01 "
            f"kvarMax={self.q_limit_kvar} kvarMaxAbs={self.q_limit_kvar}"
        )
        self._solve()

    @staticmethod
    def _solve() -> None:
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError("OpenDSS failed to converge in the public-feeder DQN environment")

    def _set_exogenous_inputs(self, step: int) -> None:
        dss.Solution.LoadMult(float(self._load_multipliers[step]))
        dss.PVsystems.Name("PVagent")
        dss.PVsystems.Irradiance(float(self._pv_irradiance[step]))
        dss.PVsystems.kvar(float(self.current_q_kvar))

    def _observe(self) -> np.ndarray:
        dss.Circuit.SetActiveBus(self.spec.bus)
        voltage_values = np.asarray(dss.Bus.PuVoltage(), dtype=float)
        if voltage_values.size < 2:
            raise RuntimeError(f"No phase voltage returned for bus {self.spec.bus}")
        phase_magnitudes = np.hypot(voltage_values[0::2], voltage_values[1::2])
        if self.spec.pcc_node is None:
            self.current_voltage_pu = float(np.mean(phase_magnitudes))
        else:
            nodes = dss.Bus.Nodes()
            try:
                node_index = nodes.index(self.spec.pcc_node)
            except ValueError as exc:
                raise RuntimeError(
                    f"OpenDSS bus {self.spec.bus} does not expose PCC node {self.spec.pcc_node}"
                ) from exc
            self.current_voltage_pu = float(phase_magnitudes[node_index])

        dss.PVsystems.Name("PVagent")
        p_kw = float(dss.PVsystems.kW())
        q_kvar = float(dss.PVsystems.kvar())
        return np.asarray(
            [
                self.current_voltage_pu,
                self.rating_kva / 500.0,
                p_kw / self.rating_kva,
                q_kvar / self.rating_kva,
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._compile_feeder()
        self.current_step = 0
        self.current_q_kvar = 0.0
        self._set_exogenous_inputs(self.current_step)
        self._solve()
        observation = self._observe()
        return observation, {"bus": self.spec.bus, "step": self.current_step}

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action!r} is outside the three-action space")

        adjustment = min(abs(self.current_voltage_pu - 1.0) * 100.0, self.q_limit_kvar)
        if action == 1:
            self.current_q_kvar += adjustment
        elif action == 2:
            self.current_q_kvar -= adjustment

        dss.PVsystems.Name("PVagent")
        active_power = float(dss.PVsystems.kW())
        apparent_limit = min(
            self.q_limit_kvar,
            float(np.sqrt(max(self.rating_kva**2 - active_power**2, 0.0))),
        )
        self.current_q_kvar = float(
            np.clip(self.current_q_kvar, -apparent_limit, apparent_limit)
        )

        self.current_step += 1
        terminated = self.current_step >= len(self._load_multipliers)
        self._set_exogenous_inputs(min(self.current_step, len(self._load_multipliers) - 1))
        self._solve()
        observation = self._observe()
        reward = -float((self.current_voltage_pu - 1.0) ** 2)
        info = {
            "timestamp": str(self._timestamps[min(self.current_step, len(self._timestamps) - 1)]),
            "bus_voltage_pu": self.current_voltage_pu,
            "active_power_kw": float(observation[2] * self.rating_kva),
            "reactive_power_kvar": float(observation[3] * self.rating_kva),
        }
        return observation, reward, terminated, False, info

    def close(self) -> None:
        if not self._closed:
            dss.Command("ClearAll")
            self._closed = True
