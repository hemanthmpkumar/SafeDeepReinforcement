import numpy as np

from safe_grid_rl.proxy_figure_suite import _training_runs


def test_controller_optimization_traces_are_finite_and_repeatable():
    voltage = np.linspace(0.97, 1.02, 120)
    q_signal = np.sin(np.linspace(0, 4 * np.pi, 120))

    first = _training_runs(voltage, q_signal)
    second = _training_runs(voltage, q_signal)

    assert first.keys() == second.keys()
    for rate in first:
        assert len(first[rate]) == 120
        assert np.isfinite(first[rate][["reward", "gain", "objective"]]).all().all()
        np.testing.assert_array_equal(first[rate]["reward"], second[rate]["reward"])
