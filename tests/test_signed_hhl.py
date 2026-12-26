"""Direct comparisons of signed phase estimation, analytic profiles and LU."""

import numpy as np
import pytest
from conftest import sparse_eye

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit.quantum_info import Statevector

import qtransient as qt
from qtransient.linsolve.hhl import fejer_kernel
from qtransient import powerflow as pf


@pytest.mark.parametrize("spectrum,m", [
    ([-1.0, 1.0], 2), ([-2.0, -1.0], 3), ([-3.0, 1.5, 8.0], 4),
    ([-2.3, -1.0, 0.8, 1.0], 4), ([1.0, 2.0, 5.0], 4),
])
def test_signed_clock_matches_original_unitary_circuit(spectrum, m):
    n = len(spectrum)
    rng = np.random.default_rng(43)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    matrix = (q * spectrum) @ q.T
    analytic = qt.SignedHHLSolver(m)
    actual = qt.SignedHHLSolver(m, mode="circuit")
    for solver in (analytic, actual):
        solver.prepare(matrix)
    np.testing.assert_allclose(actual._map, analytic._map, atol=1e-9)
    assert actual.info()["statevector_simulations"] == actual.encoding.dim
    assert actual.info()["negative_eigenvalues"] == np.count_nonzero(np.array(spectrum) < 0)
    b = rng.normal(size=n)
    np.testing.assert_allclose(actual.solve(b), analytic.solve(b), atol=1e-9)
    assert actual.info()["success_probability_mean"] == pytest.approx(
        analytic.info()["success_probability_mean"], abs=1e-10)


def test_signed_bins_and_postselection_probability():
    h = qt.get_solver("signed_hhl", clock_qubits=3)
    h.prepare(np.diag([-3., 1.]))
    assert h.info()["levels_per_sign"] == 3
    assert h.info()["negative_eigenvalues"] == 1
    assert h.info()["map_bytes"] == 32
    assert h.info()["statevector_bytes"] == 16 * 2**5
    assert h.info()["rotations_per_call"] == 6
    assert h.info()["clock_resolved"]
    np.testing.assert_allclose(h.rotation_amplitudes(), [1, .5, 1/3, 0, -1/3, -.5, -1])
    np.testing.assert_allclose(h.solve([1., 1.]), [-1/3, 1.])
    assert h.info()["expected_postselection_attempts"] == pytest.approx(9 / 5)
    sv = Statevector(h.build_circuit([1, 1], flat=True))
    np.testing.assert_allclose(sv.data[16:18], np.array([-1/3, 1]) / np.sqrt(2), atol=1e-10)
    assert h.resource_counts([1, 1])["cx"] > 0


@pytest.mark.parametrize("m", [2, 4, 7, 12])
def test_paired_profile_agrees_with_direct_fejer_sum(m):
    h = qt.SignedHHLSolver(m, rotation_constant=0.13)
    h.prepare(np.diag([-1., 1.]))
    n, levels = 2**m, 2**(m - 1) - 1
    x = np.r_[0., 1e-8, 0.001, 0.125, 1/levels, .81, 1 - 1e-12, 1.]
    amps = h.rotation_amplitudes()
    expected = [fejer_kernel((v * levels - np.arange(1, n)) / n, n) @ amps for v in x]
    np.testing.assert_allclose(h.inverse_profile(x), expected, atol=1e-11)
    np.testing.assert_array_equal(h.inverse_profile(-x), -h.inverse_profile(x))
    assert h.inverse_profile(x)[1] > 0
    assert h.inverse_profile([0])[0] == 0


def test_signed_limit_and_failure_reset():
    h = qt.SignedHHLSolver(3)
    with pytest.warns(RuntimeWarning, match="clock resolution"):
        h.prepare(np.diag([-1., 100.]))
    assert not h.info()["clock_resolved"]
    assert h.info()["kappa"] == pytest.approx(100.)
    assert not np.any(h.solve([0, 0]))
    with pytest.raises(ValueError, match="nonsingular"):
        h.prepare(np.diag([0., -1.]))
    with pytest.raises(RuntimeError):
        h.solve([1., 2.])
    with pytest.raises(ValueError, match="system qubits"):
        h.prepare(sparse_eye(100_000))
    with pytest.raises(ValueError, match="real symmetric"):
        h.prepare(np.eye(2, dtype=complex))
    with pytest.raises(ValueError, match="symmetric"):
        h.prepare([[1, 1], [0, 1]])
    with pytest.raises(ValueError, match="limit"):
        qt.SignedHHLSolver(13, mode="circuit").prepare(np.eye(2))
    large = qt.SignedHHLSolver(13)
    large.prepare(np.eye(2))
    with pytest.raises(ValueError, match="limit"):
        large.resource_counts()
    with pytest.raises(ValueError, match="positive definite"):
        qt.HHLSolver().prepare(np.diag([-3., 1.]))


@pytest.mark.parametrize("invalid", [True, 1, -1, 2.5, 21, None])
def test_clock_validation(invalid):
    with pytest.raises(ValueError):
        qt.SignedHHLSolver(invalid)


def test_nonsymmetric_correction_with_dilation():
    a = np.array([[1., 2.], [3., -4.]])
    b = np.array([4., 9.])
    h = qt.DilationSolver(qt.SignedHHLSolver(9, refine_iters=5))
    h.prepare(a)
    np.testing.assert_allclose(h.solve(b), np.linalg.solve(a, b), atol=1e-9)
    assert h.info()["kappa"] == pytest.approx(np.linalg.cond(a))
    assert h.info()["negative_eigenvalues"] == 2


def test_case300_is_indefinite_and_short_clock_failure_is_visible():
    from pypower.api import case300

    c = pf.from_ppc(case300())
    with pytest.warns(RuntimeWarning, match="under-resolved"):
        direct = pf.dc_power_flow(c, qt.SignedHHLSolver(12, max_qubits=9, refine_iters=4))
    assert direct.solver["negative_eigenvalues"] == 1
    assert not direct.converged and direct.mismatch[-1] > 1e-4
    reduced = pf.dc_power_flow(c, qt.SchurSolver(qt.SignedHHLSolver(12, refine_iters=4), size=8))
    assert reduced.converged and reduced.solver["matrix_size"] == 299
    assert reduced.solver["total_qubits"] == 16
    np.testing.assert_allclose(reduced.va, pf.dc_power_flow(c).va, rtol=0, atol=1e-8)


@pytest.mark.parametrize("common", [1e-180, 1e180])
def test_extreme_units_keep_the_same_linear_system(common):
    h = qt.SignedHHLSolver(3, refine_iters=2)
    h.prepare(common * np.diag([-1., 3.]))
    b = common * np.array([1., 3.])
    np.testing.assert_allclose(h.solve(b), [-1., 1.])
    assert h.info()["expected_postselection_attempts"] > 1
    assert np.isfinite(Statevector(h.build_circuit(b)).data).all()
    with pytest.raises(ValueError, match="real"):
        h.solve(b + 1j)


def test_reused_schur_solver_can_prepare_two_fast_decoupled_blocks():
    from pypower.api import case14

    solver = qt.SchurSolver(qt.LUSolver(), size=5)
    case = pf.from_ppc(case14())
    a = pf.ac_power_flow(case, solver=solver)
    b = pf.ac_power_flow(case, solver=solver)
    assert a.converged and b.converged
    np.testing.assert_allclose(a.vm, b.vm)


def test_retention_uses_exact_floor_at_integer_boundaries():
    solver = qt.SchurSolver(qt.LUSolver(), size=15)
    solver.prepare(sparse_eye(123))
    assert solver.retained_indices[7] == 61
