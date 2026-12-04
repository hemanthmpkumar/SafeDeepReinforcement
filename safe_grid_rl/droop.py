from dataclasses import dataclass
import numpy as np

IEEE1547_GAIN_LIMIT = 22.0


@dataclass(frozen=True)
class DroopCurve:
    v1: float
    v2: float
    v3: float
    v4: float
    q_limit: float

    def validate(self) -> bool:
        if not (0.82 <= self.v1 <= self.v2 - 0.02 <= self.v2 <= 1.0):
            return False
        if not (1.0 <= self.v3 <= self.v4 - 0.02 <= self.v4 <= 1.18):
            return False
        return self.maximum_gain <= IEEE1547_GAIN_LIMIT

    @property
    def maximum_gain(self) -> float:
        q = min(abs(self.q_limit), 1.0)
        q_inj = q / max(self.v2 - self.v1, 1e-6)
        q_abs = q / max(self.v4 - self.v3, 1e-6)
        return max(q_inj, q_abs)

    def reactive_power(self, voltage: float) -> float:
        if voltage <= self.v1:
            return self.q_limit
        if voltage < self.v2:
            gain = self.q_limit / (self.v2 - self.v1)
            return gain * (self.v2 - voltage)
        if voltage <= self.v3:
            return 0.0
        if voltage < self.v4:
            gain = self.q_limit / (self.v4 - self.v3)
            return -gain * (voltage - self.v3)
        return -self.q_limit


class BarrierFilter:
    def __init__(self, gain_limit: float = IEEE1547_GAIN_LIMIT):
        self.gain_limit = gain_limit

    def project(self, curve: DroopCurve) -> tuple[DroopCurve, float]:
        v1 = float(np.clip(curve.v1, 0.82, 0.98))
        v2 = float(np.clip(curve.v2, v1 + 0.02, 1.0))
        v3 = float(np.clip(curve.v3, 1.0, 1.03))
        v4 = float(np.clip(curve.v4, v3 + 0.02, 1.18))
        projected = DroopCurve(v1, v2, v3, v4, curve.q_limit)
        gain = projected.maximum_gain
        penalty = max(0.0, gain - self.gain_limit) / self.gain_limit

        if gain > self.gain_limit:
            q_limit = projected.q_limit * self.gain_limit / gain
            projected = DroopCurve(v1, v2, v3, v4, q_limit)
        return projected, penalty
