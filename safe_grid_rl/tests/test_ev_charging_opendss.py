import numpy as np
import pytest

pytest.importorskip("opendssdirect")

from safe_grid_rl.ev_charging_opendss import OpenDSSChargingEnvironment


def test_opendss_environment_solves_and_reports_network_metrics():
    env = OpenDSSChargingEnvironment(ev_count=4, seed=7, pv_nameplate_kw=20.4)
    observation, info = env.reset(seed=7)

    assert observation.shape == env.observation_space.shape
    assert observation.shape == (8 + 8 * 4,)
    assert 0.5 < info["minimum_voltage_pu"] < 1.1
    assert info["transformer_loading_pu"] > 0.0

    next_observation, reward, terminated, truncated, step_info = env.step(
        np.zeros(env.action_space.shape, dtype=np.float32)
    )
    assert next_observation.shape == env.observation_space.shape
    assert np.isfinite(reward)
    assert terminated is False
    assert truncated is False
    assert step_info["converged"] is True
    assert step_info["import_energy_kwh"] == 0.0
    env.close()


def test_opendss_action_supports_reactive_power_and_v2g_tariff_settlement():
    env = OpenDSSChargingEnvironment(
        ev_count=10,
        seed=5,
        pv_nameplate_kw=20.4,
        arrival_pattern="evening_cluster",
    )
    env.reset(seed=5)
    imported_energy = 0.0
    exported_energy = 0.0
    reactive_energy = 0.0
    export_revenue = 0.0

    for hour in range(24):
        connected = env.connected
        active = np.where(connected, 0.5, 0.0).astype(np.float32)
        if hour >= 19:
            active = np.where(connected, -0.5, 0.0).astype(np.float32)
        reactive = np.where(connected, 0.25, 0.0).astype(np.float32)
        _, _, _, _, info = env.step(np.concatenate([active, reactive]))
        imported_energy += info["import_energy_kwh"]
        exported_energy += info["export_energy_kwh"]
        reactive_energy += info["reactive_energy_kvarh"]
        export_revenue += info["export_revenue_usd"]

    assert imported_energy > 0.0
    assert exported_energy > 0.0
    assert reactive_energy > 0.0
    assert export_revenue > 0.0
    assert env.total_import_cost_usd > 0.0
    assert env.total_export_revenue_usd > 0.0
    assert np.all(env.soc_kwh >= 0.1 * env.capacity_kwh - 1e-8)
    assert np.all(env.soc_kwh <= env.capacity_kwh + 1e-8)
    env.close()


def test_annual_profile_day_selection_is_seeded():
    env = OpenDSSChargingEnvironment(ev_count=1, seed=1, pv_nameplate_kw=20.4)
    _, first = env.reset(seed=1)
    _, repeated = env.reset(seed=1)
    _, alternate = env.reset(seed=2)

    assert first["profile_day_index"] == repeated["profile_day_index"]
    assert first["profile_day_index"] != alternate["profile_day_index"]
    assert 0 <= first["profile_day_index"] < env.profile_day_count
    env.close()


def test_p_and_q_actions_use_separate_blocks():
    env = OpenDSSChargingEnvironment(
        ev_count=10,
        seed=5,
        pv_nameplate_kw=20.4,
        arrival_pattern="evening_cluster",
    )
    env.reset(seed=5)
    zeros = np.zeros(env.action_space.shape, dtype=np.float32)
    while not np.any(env.connected):
        env.step(zeros)

    active = env.connected.astype(np.float32)
    action = np.concatenate([active, np.zeros(10, dtype=np.float32)])
    _, _, _, _, info = env.step(action)

    assert info["requested_active_kw"] > 0.0
    assert info["dispatched_reactive_kvar"] == 0.0
    env.close()


def test_filter_restores_limits_when_the_no_ev_baseline_is_safe():
    env = OpenDSSChargingEnvironment(
        ev_count=40,
        seed=0,
        pv_nameplate_kw=20.4,
        arrival_pattern="evening_cluster",
    )
    env.reset(seed=0)
    activation_count = 0
    protected_unsafe_steps = 0

    for hour in range(24):
        active = np.ones(40, dtype=np.float32) if hour >= 16 else np.zeros(40, dtype=np.float32)
        action = np.concatenate([active, np.zeros(40, dtype=np.float32)])
        _, _, _, _, info = env.step(action)
        activation_count += int(info["filter_activated"])
        assert info["filter_alpha"] <= 1.0
        if info["baseline_constraint_safe"]:
            assert info["filter_constraint_safe"]
            protected_unsafe_steps += int(
                not info["requested_constraint_safe"]
                and info["filter_constraint_safe"]
            )

    assert activation_count > 0
    assert protected_unsafe_steps > 0
    assert env.filter_activation_count == activation_count
    env.close()


def test_reward_does_not_penalize_preexisting_no_ev_violations():
    env = OpenDSSChargingEnvironment(
        ev_count=10,
        seed=1043,
        pv_nameplate_kw=20.4,
        arrival_pattern="evening_cluster",
    )
    env.reset(seed=1043)
    baseline_unsafe_steps = 0
    for _ in range(env.episode_steps):
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        baseline_unsafe_steps += int(not info["baseline_constraint_safe"])
        assert info["incremental_constraint_violation_score"] <= 1e-3
        assert info["constraint_violation_penalty"] <= 0.1

    assert baseline_unsafe_steps > 0
    env.close()


def test_stress_requested_unsafe_steps_count_hours_not_voltage_nodes():
    from scripts.run_ev_charging_opendss_stress import CASES, evaluate_episode

    result = evaluate_episode(CASES[2], 1043, filter_enabled=True, pv_nameplate_kw=20.4)

    assert 0 < result["requested_unsafe_steps"] <= 24
    assert result["requested_unsafe_steps"] + result["requested_safe_steps"] == 24
    assert result["post_constraint_unsafe_steps"] == (
        result["unsafe_with_safe_baseline_steps"] + result["unsafe_with_unsafe_baseline_steps"]
    )


def test_evaluation_can_shift_arrival_pattern(monkeypatch):
    from scripts import run_ev_charging_opendss_ablations as runner

    environments = []

    def create_environment(**kwargs):
        env = OpenDSSChargingEnvironment(**kwargs)
        environments.append(env)
        return env

    class MaximumCharge:
        def predict(self, observation, deterministic):
            return np.concatenate([np.ones(10), np.zeros(10)]), None

    monkeypatch.setattr(runner, "OpenDSSChargingEnvironment", create_environment)
    for pattern in ("evening_cluster", "uniform"):
        runner.evaluate_model(
            MaximumCharge(), runner.ABLATIONS[0], 42, 2000,
            ev_count=10, pv_nameplate_kw=20.4, arrival_pattern=pattern,
        )

    assert all(16 <= session.arrival_hour <= 18 for session in environments[0].sessions)
    assert any(session.arrival_hour < 16 for session in environments[1].sessions)


def test_optional_hypothetical_line_limits_change_constraint_measurement():
    unrestricted = OpenDSSChargingEnvironment(
        ev_count=1, seed=2000, pv_nameplate_kw=20.4, line_thermal_limit_amperes=10_000
    )
    unrestricted.reset(seed=2000)
    _, _, _, _, safe_limit = unrestricted.step(np.zeros(2))
    unrestricted.close()

    restricted = OpenDSSChargingEnvironment(
        ev_count=1, seed=2000, pv_nameplate_kw=20.4, line_thermal_limit_amperes=100
    )
    restricted.reset(seed=2000)
    _, _, _, _, tight_limit = restricted.step(np.zeros(2))
    assert safe_limit["line_violation_count"] == 0
    assert safe_limit["maximum_line_current_amperes"] > 100
    assert tight_limit["line_violation_count"] > 0
    assert tight_limit["baseline_line_violation_count"] > 0
    assert tight_limit["baseline_constraint_safe"] == 0
    assert tight_limit["constraint_violation_score"] > safe_limit["constraint_violation_score"]
    assert restricted._line_names[tight_limit["maximum_line_current_index"]]
    restricted.close()


@pytest.mark.parametrize("rating", [0.0, -1.0, float("nan")])
def test_hypothetical_line_limits_must_be_positive_finite(rating):
    with pytest.raises(ValueError, match="line_thermal_limit_amperes"):
        OpenDSSChargingEnvironment(line_thermal_limit_amperes=rating)


def test_lagrangian_penalty_updates_at_episode_boundary(monkeypatch):
    from safe_grid_rl.ev_charging_lagrangian import IncrementalConstraintPenalty

    env = OpenDSSChargingEnvironment(ev_count=1, seed=7)
    wrapper = IncrementalConstraintPenalty(
        env, initial_multiplier=100, dual_rate=500, cost_limit=0.2, maximum_multiplier=110
    )
    info = {"incremental_constraint_violation_score": 0.5, "constraint_violation_penalty": 50.0}
    monkeypatch.setattr(env, "step", lambda action: (np.zeros(16), -45.0, False, True, info))

    _, first_reward, _, _, first_info = wrapper.step(np.zeros(2))
    assert first_reward == -45.0
    assert first_info["lagrangian_multiplier"] == 100
    assert wrapper.multiplier == 110
    wrapper.reset(seed=7)
    _, second_reward, _, _, second_info = wrapper.step(np.zeros(2))
    assert second_reward == -50.0
    assert second_info["lagrangian_multiplier"] == 110
    assert wrapper.history[0]["cost"] == 0.5
    assert wrapper.multiplier == 110
    wrapper.close()


def test_fixed_penalty_wrapper_preserves_environment_rewards():
    from safe_grid_rl.ev_charging_lagrangian import IncrementalConstraintPenalty

    rewards = []
    costs = []
    for wrapped in (False, True):
        env = OpenDSSChargingEnvironment(
            ev_count=10, seed=2000, pv_nameplate_kw=20.4, arrival_pattern="evening_cluster",
            filter_enabled=False, line_thermal_limit_amperes=700,
        )
        controller = (
            IncrementalConstraintPenalty(
                env, initial_multiplier=100, dual_rate=0, cost_limit=0, maximum_multiplier=1000
            )
            if wrapped else env
        )
        controller.reset(seed=2000)
        episode_rewards = []
        episode_costs = []
        for _ in range(24):
            _, reward, _, _, info = controller.step(np.r_[np.ones(10), np.zeros(10)])
            episode_rewards.append(reward)
            episode_costs.append(info["incremental_constraint_violation_score"])
        rewards.append(episode_rewards)
        costs.append(episode_costs)
        controller.close()
    assert sum(costs[0]) > 0
    np.testing.assert_allclose(rewards[0], rewards[1], rtol=0, atol=1e-10)
