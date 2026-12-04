import numpy as np

from safe_grid_rl.environment import VoltVAREnvironment


def test_reset_and_step_shapes():
    env = VoltVAREnvironment(der_count=10, episode_steps=2, seed=7)
    obs, info = env.reset(seed=7)
    assert obs.shape == env.observation_space.shape
    action = env.action_space.sample()
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert next_obs.shape == env.observation_space.shape
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_projected_policy_is_compliant():
    env = VoltVAREnvironment(der_count=10, episode_steps=1, seed=7)
    env.reset(seed=7)
    _, _, _, _, info = env.step(env.action_space.sample())
    assert info["compliant"]
