import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from run_ev_charging_sac_audit import soft_returns


def test_soft_return_uses_future_entropy_and_optional_terminal_bootstrap():
    rewards = np.array([1.0, 2.0])
    log_probs = np.array([-2.0, -3.0])
    np.testing.assert_allclose(soft_returns(rewards, log_probs, 0.5, 0.1, 0.0), [2.15, 2.0])
    np.testing.assert_allclose(soft_returns(rewards, log_probs, 0.5, 0.1, 4.0), [3.15, 4.0])
