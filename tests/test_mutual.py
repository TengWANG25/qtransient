"""Independent winding equations and adversarial checks of solver bounds."""

import numpy as np
import pytest
import scipy.sparse as sp

import qtransient as qt
from qtransient.emt import _compile
from qtransient.switching import (
    ResistanceEvent, SwitchEvent, simulate_switched, switched_voltage_gain,
)


def _coils():
    c = qt.Circuit()
    for name in "abc":
        c.add_inductor(name, name, "0", 1)
    return c


@pytest.mark.parametrize("first, second, value", [
    ("a", "a", 0.1), ("a", "missing", 0.1), ("a", "R", 0.1),
    ("a", "b", np.nan), ("a", "b", np.inf), ("a", "b", 1),
    ("a", "b", -1), ("a", "b", -2),
])
def test_bad_pair(first, second, value):
    c = _coils().add_resistor("R", "a", "0", 1)
    with pytest.raises(ValueError):
        c.add_mutual_inductance(first, second, value)


def test_zero_mutual_and_reversed_duplicate():
    c = _coils().add_current_source("I", "0", "a", 1)
    ref = qt.simulate(c, 0.1, 0.5)
    assert c.add_mutual_inductance("a", "b", 0) is c
    with pytest.raises(ValueError, match="duplicate"):
        c.add_mutual_inductance("b", "a", 0.5)
    np.testing.assert_array_equal(qt.simulate(c, 0.1, 0.5).voltages, ref.voltages)


@pytest.mark.parametrize("mutual", [-0.5, -0.8])
def test_singular_or_indefinite_group_despite_admissible_pairs(mutual):
    # Equal off-diagonal entries give a common-mode eigenvalue 1 + 2M.
    c = _coils()
    for pair in ("ab", "ac", "bc"):
        c.add_mutual_inductance(*pair, mutual)
    with pytest.raises(ValueError, match="positive definite"):
        qt.simulate(c, 1, 2)
    with pytest.raises(ValueError, match="positive definite"):
        switched_voltage_gain(c, 1, 2, [], "a")


def test_magnetic_coupling_does_not_ground_a_floating_secondary():
    c = qt.Circuit().add_inductor("p", "src", "0", 1)
    c.add_inductor("s", "a", "b", 1).add_mutual_inductance("p", "s", 0.75)
    with pytest.raises(ValueError, match="conductive path"):
        qt.simulate(c, 0.1, 1)


@pytest.mark.parametrize("switched", [False, True])
def test_two_open_secondaries_driven_by_prescribed_primary_voltages(switched):
    c = qt.Circuit()
    for suffix, mutual in [("1", 0.4), ("2", -0.3)]:
        c.add_voltage_source("V" + suffix, "in" + suffix, "0", 3)
        c.add_inductor("p" + suffix, "in" + suffix, "0", 0.5)
        c.add_inductor("s" + suffix, "out" + suffix, "0", 1)
        c.add_mutual_inductance("p" + suffix, "s" + suffix, mutual)
    net = _compile(c, 0.25)
    assert sp.issparse(net.g_uu) and sp.issparse(net.br_matrix)
    assert net.g_uu.nnz == 2
    run = simulate_switched(c, 0.25, 1, []) if switched else qt.simulate(c, 0.25, 1)
    for suffix, mutual in [("1", 0.4), ("2", -0.3)]:
        # i_s = 0 implies v_s = M di_p/dt = M v_p/L_p.
        np.testing.assert_allclose(run.v("out" + suffix), mutual * run.v("in" + suffix) / 0.5)
        np.testing.assert_allclose(run.i("s" + suffix), 0, atol=1e-14)
        np.testing.assert_allclose(run.i("p" + suffix), run.i("V" + suffix))


@pytest.mark.parametrize("switched", [False, True])
def test_three_windings_against_direct_current_equations(switched):
    # The first two mutual terms alone are inadmissible. All three
    # together form a positive definite matrix.
    scale = np.sqrt([0.1, 0.2, 0.3])
    L = np.outer(scale, scale) * [[1, .8, -.72], [.8, 1, -.81], [-.72, -.81, 1]]
    c = qt.Circuit()
    sign = np.array([1, -1, 1])
    loads = np.array([1., 2., 3.])
    for j, name in enumerate("abc"):
        src = "src" + name
        c.add_voltage_source("V" + name, src, "0", lambda t, j=j: (j+1) * (1+t))
        ends = (src, name) if sign[j] > 0 else (name, src)
        c.add_inductor("L" + name, *ends, L[j, j])
        c.add_resistor("R" + name, name, "0", loads[j])
    c.add_mutual_inductance("La", "Lb", L[0, 1])
    c.add_mutual_inductance("Lb", "Lc", L[1, 2])
    c.add_mutual_inductance("Lc", "La", L[0, 2])
    event = ResistanceEvent(.15, "Rb", .4)
    if switched:
        run = simulate_switched(c, .1, .4, [event], align_events=True)
    else:
        run = qt.simulate(c, .1, .4)
    # Integrate L di/dt = signed source - R i in winding coordinates.
    i = np.zeros(3)
    drop = np.zeros(3)
    for k, h in enumerate(np.diff(run.t), 1):
        if switched and run.t[k-1] >= event.time_s:
            loads[1] = event.ohms
        drive = sign * np.arange(1, 4) * (1 + run.t[k])
        factor = h if switched else h/2
        rhs = L @ i + factor * (drive if switched else drive + drop)
        i = np.linalg.solve(L + factor * np.diag(loads), rhs)
        drop = drive - loads * i
        np.testing.assert_allclose([run.i("L"+n)[k] for n in "abc"], i, atol=1e-12)
        np.testing.assert_allclose([run.v(n)[k] for n in "abc"], sign * loads * i, atol=1e-12)
        np.testing.assert_allclose([run.i("V"+n)[k] for n in "abc"], sign * i, atol=1e-12)


def test_both_gains_with_negative_inverse_entries():
    c = qt.Circuit().add_inductor("p", "x", "0", 1).add_inductor("s", "y", "0", 1)
    c.add_mutual_inductance("p", "s", -0.95)
    # With only grounded coils and current errors r, i = r. Trapezoidal
    # integration gives v[k] = 2 L (r[k] - r[k-1])/h - v[k-1].
    h = 0.5
    fixed = qt.voltage_gain(c, h, 2, "x")
    np.testing.assert_allclose(fixed.lag_ohm, (2 * 1.95/h) * np.array([1, 2, 2, 2]))
    # Backward Euler gives v[k] = L (r[k] - r[k-1])/h. Alternating
    # opposite-sign residuals defeat a bound based on 1^T G^-1 1.
    class Adversarial(qt.LUSolver):
        def __init__(self):
            super().__init__()
            self.sign = 1

        def solve(self, b):
            self.sign *= -1
            return super().solve(b + np.array([self.sign, -self.sign]))

    policy = qt.VoltageTolerance("x", 32, max_refinements=0, on_failure="raise")
    run = simulate_switched(c, h, 2, [], Adversarial(), accuracy=policy)
    expected = (1.95 + np.arange(4) * np.sqrt(3.9)) / h
    np.testing.assert_allclose(run.accuracy.gain.step_ohm[1:], expected)
    np.testing.assert_allclose(np.abs(run.v("x")[1:]), [3.9, 7.8, 7.8, 7.8])
    assert np.all(np.abs(run.v("x")[1:]) <= expected + 1e-12)


@pytest.mark.parametrize("switched", [False, True])
def test_coupled_rlc_with_scaled_hhl_and_norton_source(switched):
    c = qt.Circuit()
    c.add_voltage_source("source", "x", "0", 1, r_series=2)
    # A legal winding name can match the internal name of a Norton branch.
    c.add_inductor("source:r_series", "x", "0", .5)
    c.add_inductor("link", "y", "x", .25)
    c.add_capacitor("cout", "y", "0", .05)
    c.add_current_source("I", "y", "0", .2)
    c.add_resistor("load", "y", "0", 2)
    c.add_mutual_inductance("source:r_series", "link", .125)

    def run(**options):
        if switched:
            events = [SwitchEvent(.21, "load", False), SwitchEvent(.64, "load", True)]
            return simulate_switched(c, .1, 1, events, align_events=True, **options)
        return qt.simulate(c, .1, 1, **options)

    ref = run()
    np.testing.assert_allclose(ref.i("source") + ref.i("link"), ref.i("source:r_series"),
                               atol=1e-12)
    np.testing.assert_allclose(ref.i("cout") + ref.i("link") + ref.i("load") + ref.i("I"),
                               0, atol=1e-12)
    policy = qt.VoltageTolerance("y", 1e-3, max_refinements=8, on_failure="raise")
    trial = run(solver=qt.DiagonalScaling(qt.HHLSolver(clock_qubits=6)), accuracy=policy)
    assert trial.accuracy.met
    assert trial.max_error(ref, "y") <= trial.accuracy.error_bound_v <= policy.atol_v
