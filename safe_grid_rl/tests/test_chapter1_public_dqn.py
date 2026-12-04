import pytest

pytest.importorskip("opendssdirect")

from safe_grid_rl.chapter1_public_dqn import PublicSinglePVEnv, load_public_profiles


def test_reset_does_not_change_the_process_working_directory():
    import os

    env = PublicSinglePVEnv("ieee34", interval_seconds=900, seed=7)
    original_directory = os.getcwd()
    try:
        env.reset(seed=7)
        assert os.getcwd() == original_directory
    finally:
        env.close()


def test_public_2006_profiles_cover_ninety_days_at_fifteen_seconds():
    profiles = load_public_profiles()

    assert len(profiles) == 90 * 24 * 3600 // 15
    assert profiles.iloc[0]["timestamp"].strftime("%Y-%m-%d %H:%M") == "2006-06-01 00:00"
    assert profiles.iloc[-1]["timestamp"].strftime("%Y-%m-%d %H:%M:%S") == "2006-08-29 23:59:45"
    assert profiles["load_multiplier"].min() > 0
    assert profiles["pv_irradiance"].min() >= 0
    assert profiles["pv_irradiance"].max() == pytest.approx(1.0)


@pytest.mark.parametrize("feeder", ["ieee13", "ieee34"])
def test_public_feeder_environment_runs_a_physical_pv_control_step(feeder):
    env = PublicSinglePVEnv(feeder, interval_seconds=900, seed=7)
    try:
        observation, _ = env.reset(seed=7)
        next_observation, reward, terminated, truncated, info = env.step(1)

        assert observation.shape == (4,)
        assert next_observation.shape == (4,)
        assert 0.0 < info["bus_voltage_pu"] < 2.0
        assert abs(info["reactive_power_kvar"]) <= env.q_limit_kvar
        assert reward <= 0.0
        assert not terminated
        assert not truncated
    finally:
        env.close()
