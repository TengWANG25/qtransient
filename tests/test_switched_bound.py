"""Independent checks of the switched solver's bound on voltage error."""

from itertools import repeat

import numpy as np
import pytest

import qtransient as qt
from qtransient.switching import ResistanceEvent, SwitchEvent, simulate_switched


class _PerturbedLU(qt.LUSolver):
    """Inject a prescribed KCL residual without resetting it at each prepare."""

    def __init__(self, residuals):
        super().__init__()
        self.residuals = iter(residuals)

    def solve(self, b):
        return super().solve(b + next(self.residuals))


def test_constant_current_error_attains_capacitor_gain_on_split_steps():
    # Switching the source's other load splits the grid without damping C.
    # Equal-sign errors accumulate as t*r/C even across these boundaries.
    c = qt.Circuit()
    c.add_voltage_source("V", "src", "0", 4)
    c.add_capacitor("C", "src", "x", 0.25)
    c.add_resistor("load", "src", "0", 1)
    events = [SwitchEvent(0.125, "load", False), SwitchEvent(0.5625, "load", True)]
    target = qt.VoltageTolerance("x", 0.55, max_refinements=0, on_failure="raise")
    run = simulate_switched(c, 0.25, 1, events, _PerturbedLU(repeat(0.125)),
                            accuracy=target, align_events=True)
    np.testing.assert_allclose(run.t, [0, 0.125, 0.25, 0.5, 0.5625, 0.75, 1])
    np.testing.assert_allclose(run.v("x") - run.v("src"), 0.125 * run.t / 0.25)
    report = run.accuracy
    np.testing.assert_allclose(report.gain.step_ohm, run.t / 0.25)
    assert report.gain.peak_ohm == pytest.approx(4)
    assert report.residual_limit_a == pytest.approx(0.55 / 4)
    assert report.error_bound_v == pytest.approx(0.5)
    assert report.met


def test_opening_can_amplify_an_earlier_error_with_no_new_residual():
    c = qt.Circuit()
    c.add_inductor("L", "x", "0", 1)
    c.add_resistor("shunt", "x", "0", 1)
    target = qt.VoltageTolerance("x", 32, max_refinements=0, on_failure="raise")
    run = simulate_switched(c, 1, 2, [SwitchEvent(0.875, "shunt", False)],
                            _PerturbedLU([1, 0, 0]), accuracy=target, align_events=True)
    # First solve stores i = (7/8) / (1 + 7/8). The next interval forces
    # i to zero in 1/8 s, so v = -8*i even with an exact nodal solve.
    np.testing.assert_allclose(run.i("L"), [0, 7/15, 0, 0], atol=1e-14)
    np.testing.assert_allclose(run.v("x"), [0, 8/15, -56/15, 0], atol=1e-14)
    np.testing.assert_allclose(run.residual_inf_a, [0, 1, 0, 0], atol=1e-14)
    assert run.accuracy.error_bound_v >= 56/15


def _impulse_matrix(grid):
    """Solve the mixed network in branch currents and node voltages.

    Each column is a unit residual at one time and one unknown node. Use
    branch equations directly, independently of qtransient's companion
    stamps, history updates and gain computation.
    """
    # Branch order L1, L2, C1, C2. Eliminate the fixed source and ground.
    incidence = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 0, -1]])
    link = np.array([-1, 0, 1])
    inputs = np.eye(3 * (len(grid) - 1))
    previous = np.zeros((7, len(inputs)))
    response = []
    for k, (t, h) in enumerate(zip(grid, np.diff(grid))):
        fault = 0
        if 0.4375 <= t < 0.8125:
            fault = 4 if t < 0.6875 else 8
        conductance = np.diag([0, fault, 0.5])
        if t < 0.125 or t >= 0.6875:
            conductance += np.outer(link, link)

        # For L, v - L*i/h = -L*i_prev/h. For C, v - h*i/C = v_prev.
        impedance = np.array([0.25/h, 0.125/h, h/0.5, h/0.25])
        matrix = np.block([[conductance, incidence], [incidence.T, -np.diag(impedance)]])
        rhs = np.vstack([inputs[3*k:3*k+3], -impedance[:2, None] * previous[3:5],
                         incidence[:, 2:].T @ previous[:3]])
        previous = np.linalg.solve(matrix, rhs)
        response.append(previous[:3])
    return np.array(response)


@pytest.mark.parametrize("index, node", [(0, "a"), (1, "b"), (2, "c")])
def test_bound_covers_worst_case_residuals_across_topology_changes(index, node):
    c = qt.Circuit()
    c.add_voltage_source("V", "src", "0", lambda t: 1 + t)
    c.add_inductor("L1", "a", "src", 0.25)
    c.add_capacitor("C1", "b", "a", 0.5)
    c.add_inductor("L2", "b", "c", 0.125)
    c.add_capacitor("C2", "0", "c", 0.25)
    c.add_resistor("link", "c", "a", 1)
    c.add_resistor("fault", "b", "0", 0.25)
    c.add_voltage_source("N", "c", "0", 0.75, r_series=2)
    events = [SwitchEvent(0, "fault", False), SwitchEvent(0.125, "link", False),
              SwitchEvent(0.4375, "fault", True), ResistanceEvent(0.6875, "fault", 0.125),
              SwitchEvent(0.6875, "link", True), SwitchEvent(0.8125, "fault", False)]
    grid = [0, 0.125, 0.25, 0.4375, 0.5, 0.6875, 0.75, 0.8125, 1]
    transfer = _impulse_matrix(grid)[:, index, :]
    # The row 1-norm gives the exact supremum for 1 A componentwise
    # bounds. Match the signs of the final row to attain it at t_end.
    worst = np.linalg.norm(transfer, ord=1, axis=1)
    signs = np.sign(transfer[-1])
    target = qt.VoltageTolerance(node, 1e3, max_refinements=0, on_failure="raise")
    ref = simulate_switched(c, 0.25, 1, events, align_events=True)
    run = simulate_switched(c, 0.25, 1, events, _PerturbedLU(signs.reshape(-1, 3)),
                            align_events=True, accuracy=target)
    np.testing.assert_allclose(run.t, grid)
    error = run.v(node)[1:] - ref.v(node)[1:]
    np.testing.assert_allclose(error, transfer @ signs, atol=1e-12)
    assert error[-1] == pytest.approx(worst[-1])
    assert np.all(worst <= run.accuracy.gain.step_ohm[1:] + 1e-12)
    assert np.max(np.abs(error)) <= run.accuracy.error_bound_v + 1e-12
