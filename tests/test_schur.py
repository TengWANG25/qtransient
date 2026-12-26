"""Reduced solves and elimination work in original equation order."""
import json

import numpy as np
import pytest
from conftest import old_matrices
from scipy import sparse
from scipy.sparse.linalg import splu

import qtransient as qt
from qtransient.linsolve.schur import SchurSolver


class RecordingLU(qt.LUSolver):
    def prepare(self, A):
        self.matrix = A.copy()
        super().prepare(A)

    def solve(self, b):
        self.rhs = b.copy()
        return super().solve(b)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("form", [np.array, sparse.csr_array, sparse.coo_array, sparse.csc_array, *old_matrices])
def test_nonsymmetric_order_repeated_solves_and_counts(form):
    a = np.array([[6., 1., -2., 2.], [-3., 7., -1., 0.],
                  [2., -1., 9., -2.], [1., -2., 3., 8.]])
    inner = RecordingLU()
    order = [3, 0]
    solver = SchurSolver(inner, indices=order)
    order.reverse()
    solver.prepare(form(a))
    returned = solver.retained_indices
    returned[0] = 1
    r, e = [3, 0], [1, 2]
    np.testing.assert_array_equal(solver.retained_indices, r)
    ee, er, re = a[np.ix_(e, e)], a[np.ix_(e, r)], a[np.ix_(r, e)]
    np.testing.assert_allclose(inner.matrix, a[np.ix_(r, r)] - re @ np.linalg.solve(ee, er))
    for b in (np.arange(1., 5.), np.array([1., 2., 4., 8.]), np.zeros(4)):
        np.testing.assert_allclose(solver.solve(b), np.linalg.solve(a, b), atol=1e-14)
        np.testing.assert_allclose(inner.rhs, b[r] - re @ np.linalg.solve(ee, b[e]), atol=1e-14)
    info = solver.info()
    json.dumps(info, allow_nan=False)
    assert info["matrix_size"] == 4
    assert info["retained_size"] == info["eliminated_size"] == 2
    assert info["setup_rhs"] == 2 and info["solve_rhs"] == 4
    assert info["solves"] == 3 and info["factorizations"] == 2
    assert info["schur_bytes"] == 32
    lu = splu(sparse.csc_array(ee))
    assert info["factor_nnz"] == lu.L.nnz + lu.U.nnz
    assert info["factor_bytes"] == sum(
        a.nbytes for f in (lu.L, lu.U) for a in (f.data, f.indices, f.indptr)
    )
    solver.prepare(np.eye(6))
    assert solver.info()["solves"] == solver.info()["solve_rhs"] == solver.info()["setup_rhs"] == 0


def test_sparse_ladder_only_materializes_small_retained_matrix(monkeypatch):
    n, k = 4097, 8
    a = sparse.dia_array((np.outer([-1., 3., -1.], np.ones(n)), [-1, 0, 1]), shape=(n, n)).tocsr()

    def restricted(method):
        def check(self, *args, **kwargs):
            assert self.shape == (k, k)
            return method(self, *args, **kwargs)
        return check

    for cls in (sparse.csr_array, sparse.csc_array):
        monkeypatch.setattr(cls, "toarray", restricted(cls.toarray))
    solver = SchurSolver(qt.LUSolver(), size=k)
    solver.prepare(a)
    np.testing.assert_array_equal(solver.retained_indices, np.arange(k) * (n - 1) // (k - 1))
    x = np.linspace(-1, 1, n)
    np.testing.assert_allclose(solver.solve(a @ x), x, atol=1e-13)
    assert solver.info()["setup_rhs"] == k
    assert solver.info()["solve_rhs"] == 2


@pytest.mark.parametrize("a, setup", [
    ([[3, 0], [0, 2]], 0), ([[3, 0], [1, 2]], 0),
    ([[3, 1], [0, 2]], 0), ([[3, 1], [1, 2]], 1),
])
def test_skip_redundant_lu_solves(a, setup):
    solver = SchurSolver(qt.LUSolver(), size=1)
    solver.prepare(a)
    np.testing.assert_array_equal(solver.retained_indices, [0])
    b = np.array([1., 2.])
    np.testing.assert_allclose(solver.solve(b), np.linalg.solve(a, b), atol=1e-14)
    # In the fully coupled case x_R = 0, so there is no back correction.
    assert solver.info()["setup_rhs"] == setup
    assert solver.info()["solve_rhs"] == 1
    np.testing.assert_array_equal(solver.solve([0., 0.]), [0., 0.])
    assert solver.info()["solve_rhs"] == 1


def test_on_grid_hhl_matches_original_equations():
    # Eliminating index 1 gives [[2, -1], [-1, 2]], whose eigenvalues
    # lie on the two-bit clock grid.
    a = np.array([[3., -2., 0.], [-2., 4., -2.], [0., -2., 3.]])
    b = np.array([1., -2., 3.])
    inner = qt.HHLSolver(clock_qubits=2)
    solver = SchurSolver(inner, size=2)
    solver.prepare(a)
    np.testing.assert_allclose(solver.solve(b), np.linalg.solve(a, b), atol=1e-13)
    info = solver.info()
    assert info["matrix_size"] == 3 and info["retained_size"] == 2
    assert info["name"] == "schur(hhl)" and info["inner_solver"] == "hhl"
    assert info["factorizations"] == info["quantum_calls"] == info["system_qubits"] == 1
    assert info["kappa"] == pytest.approx(3)
    assert info["expected_postselection_attempts"] == pytest.approx(9/5)
    assert info["total_qubits"] == 4


@pytest.mark.parametrize("transposed", [False, True])
def test_signed_hhl_after_elimination_and_dilation(transposed):
    # Eliminate row 1 to get [[0, 1], [3, 0]], with singular values
    # 1 and 3. Both signs are represented exactly on the 3-bit clock.
    a = np.array([[1., 1., 3.], [2., 2., 4.], [5., 2., 4.]])
    if transposed:
        a = a.T
    b = np.array([3., -2., 1.])
    solver = qt.SchurSolver(qt.DilationSolver(qt.SignedHHLSolver(3)), size=2)
    solver.prepare(a)
    np.testing.assert_allclose(solver.solve(b), np.linalg.solve(a, b), atol=1e-12)
    info = solver.info()
    assert info["matrix_size"] == 3 and info["dilated_size"] == 4
    assert info["quantum_calls"] == 1 and info["factorizations"] == 1
    assert info["negative_eigenvalues"] == 2
    assert info["retained_size"] == 2 and info["system_qubits"] == 2


def test_inexact_solve_leaves_only_retained_residual():
    a = np.array([[4., -1., -2.], [-1., 3., -1.], [-2., -1., 6.]])
    b = np.array([1., 2., 3.])
    solver = SchurSolver(qt.HHLSolver(3), indices=[2, 0])
    solver.prepare(a)
    residual = a @ solver.solve(b) - b
    assert abs(residual[1]) < 1e-13
    assert np.linalg.norm(residual[[2, 0]]) > 1e-6
    assert SchurSolver(qt.HHLSolver(refine_iters=3)).refine_iters == 3


@pytest.mark.parametrize("options", [
    {"size": 0}, {"size": 1.5}, {"size": True}, {"indices": []}, {"indices": 1},
    {"indices": [True]}, {"indices": [-1]}, {"indices": [0, 0]}, {"indices": [0.5]},
])
def test_invalid_selection(options):
    with pytest.raises(ValueError):
        SchurSolver(qt.LUSolver(), **options)


@pytest.mark.parametrize("a", [
    [], [[0]], [[1, 2]], np.empty((0, 0)), np.ones((2, 2, 2)), np.eye(2, dtype=complex),
    [[1, 2], [0, np.nan]], sparse.csr_array([[1, 1], [1, np.inf]]),
])
def test_failed_preparation_invalidates_previous_state(a):
    solver = SchurSolver(qt.LUSolver(), size=1)
    solver.prepare(np.eye(2))
    with pytest.raises(ValueError):
        solver.prepare(a)
    with pytest.raises(RuntimeError, match="prepare"):
        solver.solve([1., 2.])
    with pytest.raises(RuntimeError, match="prepare"):
        _ = solver.retained_indices


def test_partition_and_inner_solver_errors_are_visible():
    with pytest.raises(TypeError):
        SchurSolver("lu")
    with pytest.raises(ValueError, match="outside"):
        SchurSolver(qt.LUSolver(), indices=[2]).prepare(np.eye(2))
    # The full matrix is invertible, but the selected interior is singular.
    with pytest.raises(ValueError, match="eliminated block"):
        SchurSolver(qt.LUSolver(), size=1).prepare([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="positive definite"):
        SchurSolver(qt.HHLSolver(), size=1).prepare([[-2, 0], [0, 1]])


@pytest.mark.parametrize("b", [[0], [[1, 0]], [1j, 0], [0, np.inf], [np.nan, 0]])
def test_invalid_rhs(b):
    solver = SchurSolver(qt.LUSolver(), size=1)
    solver.prepare(np.eye(2))
    with pytest.raises(ValueError):
        solver.solve(b)


@pytest.mark.parametrize("bad", [[np.nan], [1j], [[1]], [1, 2]])
def test_invalid_inner_result(bad):
    solver = SchurSolver(qt.LUSolver(), size=1)
    solver.prepare(np.eye(2))
    solver.solver.solve = lambda _: bad
    with pytest.raises(ValueError, match="wrapped solver"):
        solver.solve([1, 2])
    assert solver.info()["solves"] == 0
