"""Regression checks for finite clock bins and small observable coefficients."""

import numpy as np
import pytest

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit.primitives import StatevectorEstimator

from qtransient import HHLSolver, SignedHHLSolver, VQLSSolver


@pytest.mark.parametrize("solver, bits, low", [
    (HHLSolver, 3, 5.0), (SignedHHLSolver, 4, 5.0), (SignedHHLSolver, 4, -5.0),
])
def test_grid_rotation_and_probability_are_invariant_to_units(solver, bits, low):
    # Seven positive bins. 5 / 7 is exactly on the fifth bin in either unit.
    runs = []
    for scale in (1.0, 1e-6):
        h = solver(clock_qubits=bits)
        h.prepare(scale * np.diag([low, 5.5, 7.0]))
        x = h.solve(scale * np.ones(3))
        assert h.info()["rotation_constant"] == 5 / 7
        runs.append(np.r_[x, h.info()["success_probability_mean"]])
    np.testing.assert_allclose(runs[0], runs[1], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("solver, bits, low", [
    (HHLSolver, 8, 5.0), (SignedHHLSolver, 9, -5.0),
])
def test_small_eigenvalue_on_grid_in_a_coupled_system(solver, bits, low):
    # [1, 1] and [1, -1] have eigenvalues low and 255. Eigensolver
    # roundoff in the smaller value can exceed several of its own ulps.
    a, b = (255 + low) / 2, (low - 255) / 2
    h = solver(clock_qubits=bits)
    h.prepare([[a, b], [b, a]])
    assert h.info()["rotation_constant"] == 5 / 255


@pytest.mark.parametrize("solver, bits", [(HHLSolver, 3), (SignedHHLSolver, 4)])
def test_grid_rotation_floors_genuinely_off_grid_values(solver, bits):
    h = solver(clock_qubits=bits)
    h.prepare(np.diag([5 - 1e-12, 7.0]))
    assert h.info()["rotation_constant"] == 4 / 7


@pytest.mark.parametrize("solver", [HHLSolver, SignedHHLSolver])
def test_symmetric_encoding_preserves_subnormal_coefficient(solver):
    value = 3 * np.nextafter(0.0, 1.0)
    h = solver(clock_qubits=3)
    h.prepare([[value]])
    np.testing.assert_allclose(h.solve([value]), [1.0], rtol=1e-12)


@pytest.mark.parametrize("invalid", [True, 0, -1, 1.9, None])
def test_clock_register_needs_positive_integer(invalid):
    with pytest.raises(ValueError, match="clock_qubits"):
        HHLSolver(clock_qubits=invalid)


@pytest.mark.parametrize("solver", [HHLSolver, SignedHHLSolver])
def test_build_circuit_rejects_matrix_rhs(solver):
    h = solver(clock_qubits=3)
    h.prepare(np.eye(4))
    with pytest.raises(ValueError, match="vector"):
        h.build_circuit(np.eye(2))


def test_estimator_keeps_small_nonzero_numerator():
    # The only two Pauli terms in A|b><b|A both have coefficient 5e-7.
    a, b = np.diag([0.001, 1.0]), np.array([1.0, 0.0])
    v = VQLSSolver(estimator=StatevectorEstimator(), seed=3, restarts=1)
    v.prepare(a)
    np.testing.assert_allclose(a @ v.solve(b), b, rtol=0, atol=1e-5)


def test_estimator_preserves_small_denominator_contrast():
    a = np.diag([1.0 - 1e-6, 1.0])
    v = VQLSSolver(estimator=StatevectorEstimator())
    v.prepare(a)
    np.testing.assert_allclose(v._obs_a2.to_matrix(), a @ a, rtol=0, atol=1e-15)
