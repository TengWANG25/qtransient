"""Regression checks for repeated preparations and right-hand side handling."""

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import old_matrices

import qtransient as qt


@pytest.mark.parametrize("make", [
    qt.LUSolver, qt.HHLSolver, qt.SignedHHLSolver, qt.VQLSSolver,
    lambda: qt.DiagonalScaling(qt.LUSolver()),
    lambda: qt.SchurSolver(qt.LUSolver(), size=1),
    lambda: qt.DilationSolver(qt.LUSolver()),
])
def test_failed_replacement_cannot_solve_old_system(make):
    solver = make()
    solver.prepare(np.eye(2))
    np.testing.assert_array_equal(solver.solve([0, 0]), [0, 0])
    with pytest.raises(ValueError):
        solver.prepare(np.ones((2, 3)))
    with pytest.raises(RuntimeError, match="prepare"):
        solver.solve([1, 2])
    assert "matrix_size" not in solver.info()
    assert solver.info().get("solves", 0) == solver.info().get("quantum_calls", 0) == 0
    solver.prepare(np.eye(3))
    np.testing.assert_array_equal(solver.solve([0, 0, 0]), [0, 0, 0])


@pytest.mark.parametrize("make", [qt.HHLSolver, qt.SignedHHLSolver])
def test_circuit_failure_clears_partially_built_encoding(make):
    solver = make(clock_qubits=13, mode="circuit")
    with pytest.raises(ValueError, match="limit"):
        solver.prepare(np.eye(2))
    assert solver.encoding is None
    for operation in (solver.rotation_amplitudes, solver.build_circuit, solver.resource_counts):
        with pytest.raises(RuntimeError, match="prepare"):
            operation()
    with pytest.raises(RuntimeError, match="prepare"):
        solver.solve([1, 0])


def test_vqls_optimizer_setup_failure():
    solver = qt.VQLSSolver(seed=7)
    solver.prepare(np.eye(2))
    solver.seed = -1
    with pytest.raises(ValueError):
        solver.prepare(np.eye(3))
    assert solver.info()["num_params"] == 0
    for operation in (solver.ansatz_circuit, lambda: solver.state([]),
                      lambda: solver.cost([], [1., 0.])):
        with pytest.raises(RuntimeError, match="prepare"):
            operation()


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64, np.complex64, np.complex128])
def test_lu_preserves_columns_and_imaginary_parts(sparse, dtype):
    A = np.array([[3, -1], [2, 5]], dtype=dtype)
    if np.iscomplexobj(A):
        A[0, 1] += 1j
    solver = qt.LUSolver()
    solver.prepare(sp.csr_array(A) if sparse else A)
    for b in (np.array([1, 2], dtype=np.float32), np.array([1j, 2 - 0.5j]),
              np.array([[1.0, 2j], [2 - 3j, 4]])):
        x = solver.solve(b)
        assert x.shape == b.shape
        np.testing.assert_allclose(A @ x, b, atol=1e-13, rtol=1e-13)
    assert solver.info()["solves"] == 3
    assert solver.info()["factorizations"] == 1


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("form", old_matrices)
def test_solvers_still_accept_sparse_matrices(form):
    A, b = form([[4., 1., 0.], [1., 3., 1.], [0., 1., 5.]]), np.array([1., -2., 3.])
    for solver in (qt.LUSolver(), qt.DiagonalScaling(qt.LUSolver()), qt.DilationSolver(qt.LUSolver()),
                   qt.SchurSolver(qt.LUSolver(), size=1), qt.HHLSolver(8, refine_iters=4)):
        solver.prepare(A)
        np.testing.assert_allclose(A @ solver.solve(b), b, atol=1e-6)


def test_lu_rejects_bad_input_before_counting_and_invalidates_singular_replacement():
    solver = qt.LUSolver()
    for invalid in (np.empty((0, 0)), np.array([1.]), sp.csr_array(np.diag([1., np.nan]))):
        with pytest.raises(ValueError):
            solver.prepare(invalid)
    solver.prepare(np.eye(2))
    for invalid in (np.inf, [1.], [1., np.inf], [1j, np.nan], np.ones((2, 1, 1))):
        with pytest.raises(ValueError):
            solver.solve(invalid)
    assert solver.info()["solves"] == 0
    with pytest.raises(RuntimeError):
        solver.prepare(np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="prepare"):
        solver.solve([1., 2.])


class BadBackend(qt.LUSolver):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def solve(self, b):
        if self.mode == "complex":
            return super().solve(b) + 1j
        if self.mode == "scalar":
            return 0.0
        return np.full_like(b, np.nan)


@pytest.mark.parametrize("mode", ["complex", "scalar", "nonfinite"])
def test_emt_rejects_invalid_output_before_computing_bound(mode):
    line = qt.Circuit()
    line.add_resistor("R", "x", "0", 1)
    line.add_current_source("I", "0", "x", 1)
    with pytest.raises(ArithmeticError, match="nodal voltages"):
        qt.simulate(line, .01, .02, BadBackend(mode),
                    accuracy=qt.VoltageTolerance("x", 1e-3))


@pytest.mark.parametrize("mode", ["complex", "scalar", "nonfinite"])
def test_power_flow_rejects_invalid_backend_output(mode):
    pf = qt.powerflow
    case = pf.grid_case(3, 3)
    with pytest.raises(ArithmeticError, match="DC voltage"):
        pf.dc_power_flow(case, solver=BadBackend(mode))
    with pytest.raises(ArithmeticError, match="AC angle"):
        pf.ac_power_flow(case, solver=BadBackend(mode))
    with pytest.raises(ArithmeticError, match="AC magnitude"):
        pf.ac_power_flow(case, solver_q=BadBackend(mode))
    with pytest.raises(ArithmeticError, match="Newton"):
        pf.newton_power_flow(case, solver=BadBackend(mode))


@pytest.mark.parametrize("limit", [True, -1, 0.5, np.nan])
def test_fast_decoupled_iteration_limit(limit):
    with pytest.raises(ValueError, match="max_iter"):
        qt.powerflow.ac_power_flow(qt.powerflow.grid_case(2, 2), max_iter=limit)


@pytest.mark.parametrize("make", [qt.HHLSolver, qt.SignedHHLSolver, qt.VQLSSolver])
def test_quantum_solver_requires_one_finite_rhs(make):
    solver = make()
    solver.prepare(np.eye(4))
    for bad in (np.ones((2, 2)), np.ones((1, 4, 1))):
        with pytest.raises(ValueError, match="vector"):
            solver.solve(bad)
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            solver.solve([1, 0, invalid, 0])
    for shape in ((4,), (1, 4), (4, 1)):
        np.testing.assert_array_equal(solver.solve(np.zeros(shape)), np.zeros(4))
