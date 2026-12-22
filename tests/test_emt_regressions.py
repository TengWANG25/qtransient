"""Topology timing, current validity and independently checked solver residuals."""

from functools import partial

import numpy as np
import pytest

import qtransient as qt
from qtransient.switching import SwitchEvent, simulate_switched


@pytest.fixture(params=["fixed", "switched"])
def integrate(request):
    if request.param == "fixed":
        return qt.simulate
    return partial(simulate_switched, events=[])


def divider(voltage):
    c = qt.Circuit()
    c.add_voltage_source("V", "v", "0", voltage)
    c.add_resistor("feed", "v", "u", 1)
    c.add_resistor("load", "u", "0", 1)
    return c


def test_step_at_switch_opening_keeps_the_last_connected_sample():
    # 5 * dt rounds one spacing below the separately specified onset.
    c = divider(qt.step(1, 5e-6))
    fixed = qt.simulate(c, 1e-6, 7e-6)
    pulse = simulate_switched(c, 1e-6, 7e-6, [SwitchEvent(5e-6, "feed", False)])
    np.testing.assert_array_equal(fixed.v("u"), [0, 0, 0, 0, 0, .5, .5, .5])
    np.testing.assert_array_equal(pulse.v("u"), [0, 0, 0, 0, 0, .5, 0, 0])


def test_step_distinguishes_roundoff_from_a_later_edge():
    assert qt.step(1, .1 + .2)(.3) == 1
    assert qt.step(1, 5e-6 + 1e-18)(5e-6) == 0


class ReusedBuffer(qt.LinearSolver):
    def prepare(self, A):
        self.out = np.empty(A.shape[0])

    def solve(self, b):
        self.out[:] = .9 * b
        return self.out


class InPlaceScaling(qt.LinearSolver):
    def prepare(self, A):
        self.d = A.diagonal().copy()
        A.data /= self.d  # diagonal system only

    def solve(self, b):
        b *= .5 / self.d
        return b


def resistor(ohms):
    c = qt.Circuit()
    c.add_current_source("I", "0", "u", 1)
    c.add_resistor("R", "u", "0", ohms)
    return c


def test_refinement_preserves_previous_solution_with_reused_buffer(integrate):
    target = qt.VoltageTolerance("u", .05, max_refinements=1, on_failure="raise")
    run = integrate(resistor(1), 1, 1, solver=ReusedBuffer(), accuracy=target)
    assert run.accuracy.met
    assert run.v("u")[-1] == pytest.approx(.99)
    assert run.accuracy.error_bound_v == pytest.approx(.01)


def test_voltage_bound_uses_original_matrix_and_rhs(integrate):
    target = qt.VoltageTolerance("u", .05, max_refinements=1)
    with pytest.warns(RuntimeWarning, match="unconfirmed"):
        run = integrate(resistor(2), 1, 1, solver=InPlaceScaling(), accuracy=target)
    assert not run.accuracy.met
    assert run.v("u")[-1] == pytest.approx(1.5)
    assert run.residual_inf_a[-1] == pytest.approx(.25)
    assert run.accuracy.error_bound_v == pytest.approx(.5)


def test_replay_preserves_reference_when_solver_normalizes_in_place():
    run = qt.compare_histories(resistor(2), 1, 2, InPlaceScaling(), "u")
    np.testing.assert_array_equal(run.reference.v("u"), [0, 2, 2])
    np.testing.assert_array_equal(run.isolated_v, [0, 1, 1])
    np.testing.assert_array_equal(run.feedback.residual_inf_a, [0, .5, .5])


@pytest.mark.parametrize("kind", ["current", "norton"])
def test_nonfinite_injection_at_prescribed_voltage(integrate, kind):
    c = divider(1)
    if kind == "current":
        c.add_current_source("I", "v", "0", lambda t: float("nan"))
    else:
        c.add_voltage_source("Vs", "v", "0", lambda t: float("inf"), r_series=2)
    with pytest.raises(ArithmeticError, match="nonfinite.*step 1"):
        integrate(c, 1, 1)


@pytest.mark.parametrize("kind", ["passive", "ideal", "norton"])
def test_overflow_in_reconstructed_currents(integrate, kind):
    c = resistor(1)
    c.add_voltage_source("V", "v", "0", 1e308)
    if kind == "passive":
        c.add_resistor("load", "v", "0", .5)
    elif kind == "ideal":
        c.add_resistor("a", "v", "0", 1)
        c.add_resistor("b", "v", "0", 1)
    else:
        c.add_voltage_source("Vs", "v", "0", -1e308, r_series=1)
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ArithmeticError, match="nonfinite.*current.*step 1"):
            integrate(c, 1, 1)


@pytest.mark.parametrize("amps", [1e-200, 1e200, 1.5e308])
def test_relative_residual_with_extreme_current_scales(integrate, amps):
    c = qt.Circuit()
    c.add_current_source("I", "a", "b", amps)
    c.add_resistor("Ra", "a", "0", 1)
    c.add_resistor("Rb", "b", "0", 1)
    run = integrate(c, 1, 1, solver=ReusedBuffer())
    assert run.residual[-1] == pytest.approx(.1)
