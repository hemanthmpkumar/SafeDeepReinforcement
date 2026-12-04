import numpy as np

from safe_grid_rl.ev_charging import (
    EVChargingBarrierFilter,
    EVChargingEnvironment,
    EVChargingGPMonitor,
    evaluate_ev_policy,
    fair_ev_policy,
    uncontrolled_ev_policy,
)
from safe_grid_rl.ev_charging_failure import EVChargingFailureEnvironment


def test_ev_reset_and_step_shapes():
    env = EVChargingEnvironment(ev_count=4, episode_steps=24, seed=7)
    observation, _ = env.reset(seed=7)
    assert observation.shape == env.observation_space.shape
    assert observation.shape == (3 + 4 * 4,)
    assert np.array_equal(observation[3::4], env.connected)

    action = np.ones(4, dtype=np.float32) * 0.5
    next_observation, reward, terminated, truncated, info = env.step(action)
    assert next_observation.shape == env.observation_space.shape
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "charging_satisfaction" in info
    assert 0.4 < float(np.mean(env._profile_load)) < 0.9


def test_barrier_filter_limits_transformer_and_soc():
    barrier = EVChargingBarrierFilter(transformer_limit_pu=1.0)
    safe, info = barrier.project(
        np.ones(2),
        soc_kwh=np.array([10.0, 10.0]),
        capacity_kwh=np.array([60.0, 60.0]),
        max_power_kw=np.array([22.0, 22.0]),
        connected=np.ones(2),
        base_loading_pu=1.20,
        pv_pu=0.0,
        transformer_rating_kw=500.0,
        interval_hours=5.0 / 60.0,
    )
    assert np.all(safe == 0.0)
    assert info["dispatched_kw"] == 0.0
    assert info["transformer_scaled"] == 1


def test_barrier_filter_converts_remaining_energy_to_power_limit():
    barrier = EVChargingBarrierFilter()
    safe, info = barrier.project(
        np.ones(1),
        soc_kwh=np.array([9.5]),
        capacity_kwh=np.array([10.0]),
        max_power_kw=np.array([22.0]),
        connected=np.ones(1),
        base_loading_pu=0.5,
        pv_pu=0.0,
        transformer_rating_kw=500.0,
        interval_hours=5.0 / 60.0,
    )
    assert np.isclose(info["dispatched_kw"], 6.0)
    assert np.isclose(safe[0], 6.0 / 22.0)


def test_ev_policy_evaluation_reports_metrics():
    env = EVChargingEnvironment(ev_count=4, episode_steps=24, seed=11)
    uncontrolled = evaluate_ev_policy(
        env,
        uncontrolled_ev_policy,
        episodes=2,
        seed=11,
    )
    fair = evaluate_ev_policy(
        env,
        fair_ev_policy,
        episodes=2,
        seed=11,
    )
    assert 0.0 <= uncontrolled["mean_charging_satisfaction"] <= 1.0
    assert 0.0 <= fair["mean_charging_satisfaction"] <= 1.0


def test_ev_gp_monitor_can_classify_shifted_state():
    env = EVChargingEnvironment(ev_count=4, episode_steps=24, seed=5)
    clean = []
    observation, _ = env.reset(seed=5)
    clean.append(observation)
    for _ in range(20):
        observation, _, _, _, _ = env.step(np.zeros(4, dtype=np.float32))
        clean.append(observation)

    monitor = EVChargingGPMonitor(random_state=5).fit(np.asarray(clean), seed=5)
    normal = monitor.predict(clean[0])
    shifted = monitor.predict(clean[0] * 3.0)
    assert isinstance(normal["is_ood"], bool)
    assert isinstance(shifted["is_ood"], bool)


def test_dense_reward_preserves_undiscounted_return_for_same_trajectory():
    baseline = EVChargingFailureEnvironment(regime="baseline", seed=1042)
    dense = EVChargingFailureEnvironment(regime="dense_reward", seed=1042)
    baseline.reset(seed=1042)
    dense.reset(seed=1042)
    baseline_return = dense_return = 0.0
    for _ in range(288):
        action = np.full(10, 0.5, dtype=np.float32)
        observation, reward, _, _, _ = baseline.step(action)
        dense_observation, shaped, _, _, info = dense.step(action)
        np.testing.assert_allclose(observation, dense_observation)
        assert np.isclose(reward, info["original_reward"])
        baseline_return += reward
        dense_return += shaped
    assert np.isclose(baseline_return, dense_return, atol=1e-5)
    baseline.close()
    dense.close()


def test_failure_regimes_modify_only_targeted_scenario_or_observation():
    base = EVChargingFailureEnvironment(regime="baseline", seed=1042)
    short = EVChargingFailureEnvironment(regime="short_deadline", seed=1042)
    long = EVChargingFailureEnvironment(regime="long_deadline", seed=1042)
    masked = EVChargingFailureEnvironment(regime="hidden_deadline", seed=1042)
    shifted = EVChargingFailureEnvironment(regime="arrival_shift", seed=1042)
    base_obs, _ = base.reset(seed=1042)
    short.reset(seed=1042)
    long.reset(seed=1042)
    masked_obs, _ = masked.reset(seed=1042)
    shifted.reset(seed=1042)
    for original, earlier, later in zip(base.scenarios, short.scenarios, long.scenarios):
        assert original.arrival_step == earlier.arrival_step == later.arrival_step
        assert earlier.departure_step <= original.departure_step <= later.departure_step
        assert original.demand_kwh == earlier.demand_kwh == later.demand_kwh
    assert np.all(masked_obs[5::4] == 0)
    np.testing.assert_array_equal(np.delete(masked_obs, np.arange(5, 43, 4)),
                                  np.delete(base_obs, np.arange(5, 43, 4)))
    assert all(192 <= scenario.arrival_step <= 228 for scenario in shifted.scenarios)
    for env in (base, short, long, masked, shifted):
        env.close()


def test_tight_headroom_exercises_filter():
    env = EVChargingFailureEnvironment(regime="tight_headroom", seed=1042)
    env.reset(seed=1042)
    activated = 0
    for _ in range(288):
        _, _, _, _, info = env.step(env.connected.copy())
        activated += int(info["barrier_activation"])
    assert activated > 0
    env.close()


def test_transformer_tolerance_prevents_boundary_roundoff_penalty():
    strict = EVChargingEnvironment(ev_count=10, episode_steps=288, seed=1042)
    tolerant = EVChargingEnvironment(
        ev_count=10, episode_steps=288, seed=1042, transformer_violation_tolerance_pu=1e-8,
    )
    strict.filter.transformer_limit_pu = tolerant.filter.transformer_limit_pu = 0.8
    strict.reset(seed=1042)
    tolerant.reset(seed=1042)
    corrected = 0
    for _ in range(288):
        action = strict.connected.copy()
        _, strict_reward, _, _, strict_info = strict.step(action)
        _, tolerant_reward, _, _, tolerant_info = tolerant.step(action)
        if strict_info["transformer_violation"] and not tolerant_info["transformer_violation"]:
            excess = float(strict_info["transformer_loading_pu"]) - 0.8
            assert 0 < excess <= 1e-8
            assert np.isclose(tolerant_reward - strict_reward, 10.0)
            corrected += 1
    assert corrected > 0
    tolerant.filter.transformer_limit_pu = 0.1
    tolerant.reset(seed=1042)
    _, _, _, _, info = tolerant.step(np.zeros(10, dtype=np.float32))
    assert info["transformer_violation"]
    strict.close()
    tolerant.close()
