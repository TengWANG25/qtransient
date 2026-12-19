"""Independent checks of the finite-horizon gain from nodal residuals to voltage."""

from copy import deepcopy

import numpy as np
import pytest

import qtransient as qt


@pytest.mark.parametrize(
    "add_branch, value, expected",
    [
        (qt.Circuit.add_resistor, 5.0, [5, 0, 0, 0]),
        (qt.Circuit.add_inductor, 0.5, [4, 8, 8, 8]),
        (qt.Circuit.add_capacitor, 0.0625, [2, 4, 4, 4]),
    ],
)
def test_single_branch_gain(add_branch, value, expected):
    # L and C have lag magnitudes 1/g, 2/g, 2/g, ... even without damping.
    ckt = qt.Circuit()
    add_branch(ckt, "branch", "n", "0", value)
    gain = qt.voltage_gain(ckt, dt=0.25, t_end=1.0, node="n")
    np.testing.assert_allclose(gain.lag_ohm, expected)
    assert gain.peak_ohm == pytest.approx(sum(expected))


def test_sign_aligned_residuals_attain_peak_gain():
    ckt = qt.Circuit()
    ckt.add_voltage_source("Vs", "src", "0", 0.0)
    ckt.add_resistor("R", "src", "a", 1.0)
    ckt.add_inductor("L", "a", "b", 0.5)
    ckt.add_capacitor("C", "b", "0", 0.5)

    # At dt = 1, G = [[2,-1],[-1,2]]. The rows for output b at lags
    # 0, 1, 2 are (1,2)/3, (2,2)/3, (2,-2)/9. Apply signs in reverse order.
    class PerturbedLU(qt.LUSolver):
        def prepare(self, A):
            super().prepare(A)
            self.perturbations = iter([[1, -1], [1, 1], [1, 1]])

        def solve(self, b):
            return super().solve(b + next(self.perturbations))

    gain = qt.voltage_gain(ckt, 1.0, 3.0, "b")
    np.testing.assert_allclose(gain.lag_ohm, [1, 4 / 3, 4 / 9])
    assert gain.peak_ohm == pytest.approx(25 / 9)
    assert gain.residual_limit_a(0.25) == pytest.approx(0.09)
    result = qt.simulate(ckt, 1.0, 3.0, solver=PerturbedLU())
    np.testing.assert_allclose(result.residual_inf_a, [0, 1, 1, 1])
    np.testing.assert_allclose(result.v("b"), [0, -1 / 3, 1, 25 / 9])
    assert result.v("b")[-1] == pytest.approx(gain.peak_ohm * result.residual_inf_a.max())


def test_gain_matches_independent_current_impulses():
    # Probe each unknown separately with a one-step, one-ampere injection.
    dt = 1e-4
    ckt = qt.Circuit()
    ckt.add_voltage_source("Vs", "a", "0", 0.0, r_series=3.0)
    ckt.add_inductor("L", "b", "a", 2e-3)
    ckt.add_capacitor("C", "0", "b", 50e-6)
    ckt.add_resistor("R", "b", "c", 2.0)
    ckt.add_capacitor("Co", "c", "0", 30e-6)
    gain = qt.voltage_gain(ckt, dt, 12 * dt, "c")
    impulses = []
    for node in ("a", "b", "c"):
        probe = deepcopy(ckt)
        probe.add_current_source("I", "0", node, lambda t: float(t < 1.5 * dt))
        impulses.append(qt.simulate(probe, dt, 12 * dt).v("c")[1:])
    expected = np.sum(np.abs(impulses), axis=0)
    np.testing.assert_allclose(gain.lag_ohm, expected, rtol=1e-12, atol=1e-14)
    assert gain.peak_ohm == pytest.approx(expected.sum())
