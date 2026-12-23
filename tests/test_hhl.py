"""HHL solver: closed form against the simulated Qiskit circuit, and accuracy."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import random_spd

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit.quantum_info import Statevector

from qtransient import HHLSolver


@pytest.mark.parametrize("n,m", [(2, 3), (2, 5), (3, 4), (4, 4)])
def test_analytic_mode_matches_circuit_mode(n, m):
    A = random_spd(n, seed=n + m)
    analytic = HHLSolver(clock_qubits=m, mode="analytic")
    circuit = HHLSolver(clock_qubits=m, mode="circuit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        analytic.prepare(A)
        circuit.prepare(A)
    np.testing.assert_allclose(analytic._map, circuit._map, atol=1e-10)
    assert analytic.info()["map_source"] == "analytic"
    assert analytic.info()["statevector_simulations"] == 0
    assert circuit.info()["map_source"] == "qiskit_statevector"
    assert circuit.info()["statevector_simulations"] == circuit.encoding.dim
    assert analytic.info()["modeled_circuit_qubits"] == circuit.total_qubits


def test_full_circuit_with_state_preparation(rng):
    """Running StatePreparation(b) + HHL and post-selecting gives the cached map times |b>."""
    A = random_spd(4, seed=5)
    h = HHLSolver(clock_qubits=4)
    h.prepare(A)
    b = rng.normal(size=4)
    sv = Statevector(h.build_circuit(b, flat=True)).data
    q, m = h.encoding.num_qubits, h.clock_qubits
    post = sv[(1 << (q + m)) + np.arange(4)]
    np.testing.assert_allclose(post.real, h._map @ (b / np.linalg.norm(b)), atol=1e-10)
    assert np.abs(post.imag).max() < 1e-10


def test_exact_inverse_on_grid_eigenvalues():
    h = HHLSolver(clock_qubits=5)
    h.prepare(np.diag([4.0, 31.0]))  # scaled eigenvalues 4/31 and 1 sit on the 31-level grid
    lam = h.encoding.eigvals
    np.testing.assert_allclose(h.inverse_profile(lam), h._c / lam, rtol=1e-12)


def test_refinement_reaches_machine_precision(rng):
    A = random_spd(4, kappa=8.0, seed=3)
    b = rng.normal(size=4)
    exact = np.linalg.solve(A, b)
    h = HHLSolver(clock_qubits=6, refine_iters=8)
    h.prepare(A)
    x = h.solve(b)
    assert np.linalg.norm(x - exact) / np.linalg.norm(exact) < 1e-10


def test_more_clock_qubits_help_on_average():
    errors = {4: [], 10: []}
    for seed in range(8):
        A = random_spd(4, kappa=6.0, seed=seed)
        b = np.random.default_rng(seed).normal(size=4)
        exact = np.linalg.solve(A, b)
        for m in errors:
            h = HHLSolver(clock_qubits=m)
            h.prepare(A)
            errors[m].append(np.linalg.norm(h.solve(b) - exact) / np.linalg.norm(exact))
    assert np.mean(errors[10]) < 0.5 * np.mean(errors[4])


def test_warns_when_kappa_exceeds_clock_resolution():
    with pytest.warns(RuntimeWarning, match="clock resolution"):
        HHLSolver(clock_qubits=3).prepare(np.diag([1.0, 100.0]))


def test_rejects_bad_matrices():
    with pytest.raises(ValueError, match="positive definite"):
        HHLSolver().prepare(np.diag([1.0, -1.0]))
    with pytest.raises(ValueError, match="symmetric"):
        HHLSolver().prepare(np.array([[2.0, 1.0], [0.0, 2.0]]))
    with pytest.raises(ValueError, match="system qubits"):
        HHLSolver(max_qubits=2).prepare(np.eye(5))


def test_zero_rhs_and_info():
    h = HHLSolver(clock_qubits=4)
    h.prepare(random_spd(3, seed=1))
    assert np.all(h.solve(np.zeros(3)) == 0.0)
    h.solve(np.ones(3))
    info = h.info()
    assert info["total_qubits"] == 2 + 4 + 1
    assert 0.0 < info["success_probability_mean"] <= 1.0


def test_resource_counts():
    h = HHLSolver(clock_qubits=3)
    h.prepare(random_spd(2, kappa=4.0, seed=2))
    counts = h.resource_counts()
    assert counts["qubits"] == 1 + 3 + 1
    assert counts["cx"] > 0 and counts["depth"] > 0


def test_postselection_budget_uses_individual_probabilities_and_resets():
    h = HHLSolver(clock_qubits=2)
    A = np.diag([1.0, 3.0])  # exact grid, C=1/3
    h.prepare(A)
    h.solve(np.zeros(2))
    assert h.info()["expected_postselection_attempts"] == 0
    h.solve([1.0, 0.0])  # p=1
    h.solve([0.0, 1.0])  # p=1/9
    assert h.info()["quantum_calls"] == 2
    assert h.info()["expected_postselection_attempts"] == pytest.approx(10.0)
    h.prepare(A)
    assert h.info()["expected_postselection_attempts"] == 0


def test_postselection_budget_includes_refinement():
    h = HHLSolver(clock_qubits=3, refine_iters=1)
    h.prepare(np.diag([1.0, 4.0]))
    h.solve(np.ones(2))
    probs = h._stats["success_probability"]
    assert len(probs) == h.info()["quantum_calls"] == 2
    assert h.info()["expected_postselection_attempts"] == pytest.approx(1 / probs[0] + 1 / probs[1])


def test_oversized_sparse_input_rejected_before_densifying(monkeypatch):
    A = sp.eye(33, format="csr")
    monkeypatch.setattr(A, "toarray", lambda: pytest.fail("densified before checking max_qubits"))
    with pytest.raises(ValueError, match="max_qubits"):
        HHLSolver().prepare(A)


def test_encoding_rejects_nonfinite_or_unsupported_data():
    h = HHLSolver()
    with pytest.raises(ValueError, match="nonempty"):
        h.prepare(np.empty((0, 0)))
    with pytest.raises(ValueError, match="finite"):
        h.prepare(np.diag([1.0, np.inf]))
    with pytest.raises(ValueError, match="real symmetric"):
        h.prepare(np.array([[2, 1j], [-1j, 2]]))
    h.prepare(np.eye(2))
    with pytest.raises(ValueError, match="finite"):
        h.solve([0, np.nan])
