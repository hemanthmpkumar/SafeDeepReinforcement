from safe_grid_rl.droop import BarrierFilter, DroopCurve


def test_base_curve_is_compliant():
    curve = DroopCurve(0.92, 0.98, 1.02, 1.08, 0.44)
    assert curve.validate()


def test_barrier_reduces_gain_violation():
    unsafe = DroopCurve(0.977, 0.988, 1.015, 1.023, 0.44)
    safe, penalty = BarrierFilter().project(unsafe)
    assert safe.maximum_gain <= 22.0
    assert penalty >= 0.0
