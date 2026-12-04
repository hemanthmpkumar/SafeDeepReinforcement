import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from run_ev_charging_reward_diagnostics import collect_episode, discounted_returns
from safe_grid_rl.ev_charging_failure import EVChargingFailureEnvironment


def test_discounted_returns_use_remaining_episode_rewards():
    np.testing.assert_allclose(discounted_returns([1.0, -2.0, 4.0], 0.5), [1.0, 0.0, 4.0])


def test_severe_headroom_reports_infeasible_baseline_and_penalties():
    row = collect_episode("tight_headroom", 1042, "max_rate", None, None, severe_headroom=True)
    env = EVChargingFailureEnvironment(regime="tight_headroom", seed=1042)
    env.filter.transformer_limit_pu = 0.7
    env.reset(seed=1042)
    no_ev_violations = 0
    for _ in range(env.episode_steps):
        _, _, _, _, info = env.step(np.zeros(env.ev_count, dtype=np.float32))
        no_ev_violations += int(info["transformer_violation"])
    env.close()

    assert no_ev_violations > 0
    assert row["baseline_transformer_unsafe_steps"] == no_ev_violations
    assert row["post_transformer_unsafe_steps"] == no_ev_violations
    assert row["filter_steps"] > 0
    assert row["transformer_penalty"] == -10 * no_ev_violations


def test_severe_headroom_penalty_changes_actual_reward():
    stressed = EVChargingFailureEnvironment(regime="tight_headroom", seed=1042)
    unstressed = EVChargingFailureEnvironment(regime="baseline", seed=1042)
    stressed.filter.transformer_limit_pu = 0.7
    stressed.reset(seed=1042)
    unstressed.reset(seed=1042)
    violations = 0
    for _ in range(stressed.episode_steps):
        action = np.zeros(stressed.ev_count, dtype=np.float32)
        _, stress_reward, _, _, stress_info = stressed.step(action)
        _, reference_reward, _, _, reference_info = unstressed.step(action)
        assert not reference_info["transformer_violation"]
        violation = int(stress_info["transformer_violation"])
        violations += violation
        np.testing.assert_allclose(stress_reward - reference_reward, -10.0 * violation)
    stressed.close()
    unstressed.close()
    assert violations > 0
