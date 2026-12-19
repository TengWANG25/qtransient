"""Check the independent continuous-time references and the startup convention."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import qtransient as qt
from qtransient.validation import line_reference, series_rlc_reference
from conftest import line_ladder, series_rlc


@pytest.mark.parametrize("times", [[], [[0.0]], 0.5, [np.nan], [np.inf], [-1.0], [1j]])
def test_invalid_samples(times):
    with pytest.raises(ValueError):
        line_reference(times)


def test_series_rlc_matches_underdamped_step():
    t = np.array([0, 1.7e-6, 1e-4, 6.1e-4, 1e-3, 5e-3])
    ref = series_rlc_reference(t)
    r, inductance, c = 1.0, 1e-3, 100e-6
    alpha = r / (2 * inductance)
    omega = np.sqrt(1 / (inductance * c) - alpha**2)
    voltage = 1 - np.exp(-alpha * t) * (np.cos(omega * t) + alpha * np.sin(omega * t) / omega)
    current = np.exp(-alpha * t) * np.sin(omega * t) / (inductance * omega)
    np.testing.assert_allclose(ref.voltage_v, voltage, atol=2e-12, rtol=0)
    np.testing.assert_allclose(ref.current_a, current, atol=2e-12, rtol=0)


def test_line_matches_adaptive_flux_charge_integration():
    # Independent integration in flux linkages and charges, driven directly
    # by the sinusoid. This path has no oscillator state or matrix exponential.
    def derivative(t, state):
        phi1, q1, phi2, q2 = state
        i1, i2 = phi1 / 5e-3, phi2 / 5e-3
        v1, v2 = q1 / 20e-6, q2 / 20e-6
        source = np.cos(2 * np.pi * 60 * t)
        return [source - i1 - v1, i1 - i2, v1 - 2 * i2 - v2, i2 - v2 / 50]

    t = np.linspace(0, 20e-3, 257)
    solution = solve_ivp(derivative, (0, t[-1]), np.zeros(4), t_eval=t,
                         method="DOP853", rtol=1e-11, atol=1e-16)
    assert solution.success
    ref = line_reference(t)
    np.testing.assert_allclose(ref.voltage_v, solution.y[3] / 20e-6, atol=2e-9, rtol=0)
    np.testing.assert_allclose(ref.current_a, solution.y[0] / 5e-3, atol=2e-10, rtol=0)


@pytest.mark.parametrize("circuit,reference,node,end", [
    (line_ladder, line_reference, "n4", 20e-3),
    (series_rlc, series_rlc_reference, "n2", 5e-3),
])
def test_unshifted_lu_converges_under_time_step_refinement(circuit, reference, node, end):
    errors = []
    for dt in [20e-6, 10e-6, 5e-6]:
        lu = qt.simulate(circuit(), dt, end)
        ref = reference(lu.t)
        errors.append([np.max(np.abs(lu.v(node) - ref.voltage_v)),
                       np.max(np.abs(lu.i("L1") - ref.current_a))])
    # A source jump occurs in both problems and there is no time shift.
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(orders, 1, atol=0.05, rtol=0)
    assert errors[-1][0] < 7e-3
    assert errors[-1][1] < 3e-3


def test_solver_target_is_distinct_from_continuous_voltage_error():
    circuit = line_ladder()
    target = qt.VoltageTolerance("n4", 1e-3, max_refinements=6, on_failure="raise")
    lu = qt.simulate(circuit, 20e-6, 20e-3)
    hhl = qt.simulate(circuit, 20e-6, 20e-3, qt.HHLSolver(6), accuracy=target)
    ref = line_reference(lu.t)
    assert hhl.accuracy.met
    assert hhl.max_error(lu, "n4") < target.atol_v
    assert np.max(np.abs(hhl.v("n4") - ref.voltage_v)) > 20 * target.atol_v
