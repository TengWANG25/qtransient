"""Real dilation, Jacobian updates and nonlinear power-balance checks."""
import numpy as np
import pytest
import scipy.sparse as sp
from conftest import sparse_eye

from qtransient import DilationSolver, LUSolver, LinearSolver, SchurSolver, SignedHHLSolver
from qtransient import powerflow as pf


@pytest.fixture
def two_bus():
    return pf.Case(
        "two_bus", 100,
        [[1, 3, 0, 0, 0, 0, 1, 1, 0, 230, 1, 1.1, 0.9],
         [2, 1, 80, 40, 0, 0, 1, 1, 0, 230, 1, 1.1, 0.9]],
        [[1, 0, 0, 200, -200, 1, 100, 1, 200, 0]],
        [[1, 2, 0.02, 0.1, 0, 0, 0, 0, 0, 0, 1]],
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_dilation_preserves_singular_values_and_solves_the_original_problem(sparse):
    class Capture(LUSolver):
        def prepare(self, A):
            assert sp.issparse(A)
            self.matrix = A.toarray()
            super().prepare(A)

    A = np.array([[1., 3., -1.], [4., 0., 2.], [0., 1., 3.]])
    inner = Capture()
    solver = DilationSolver(inner)
    solver.prepare(sp.csc_array(A) if sparse else A)
    s = np.linalg.svd(A, compute_uv=False)
    np.testing.assert_allclose(np.linalg.eigvalsh(inner.matrix), np.r_[-s, s[::-1]])
    for b in ([0., 0., 0.], [1., -2., 0.], [0., 1., 4.]):
        np.testing.assert_allclose(A @ solver.solve(b), b, atol=1e-12)
    assert solver.info()["matrix_size"] == 3
    assert solver.info()["dilated_size"] == 6
    assert solver.info()["solves"] == 3
    assert solver.info()["factorizations"] == 1


@pytest.mark.parametrize("bad", [[], [[1, 2]], np.zeros((0, 0)), [[np.nan]],
                                 sparse_eye(2, complex)])
def test_failed_prepare_clears_previous_dilation(bad):
    solver = DilationSolver(LUSolver())
    solver.prepare([[2]])
    with pytest.raises(ValueError):
        solver.prepare(bad)
    with pytest.raises(RuntimeError, match="prepare"):
        solver.solve([1])
    assert "dilated_size" not in solver.info()


@pytest.mark.parametrize("b", [[1], [[1, 2]], [1, np.inf], [1j, 2]])
def test_dilation_rejects_invalid_rhs(b):
    solver = DilationSolver(LUSolver())
    solver.prepare(sparse_eye(2))
    with pytest.raises(ValueError):
        solver.solve(b)


def test_dilation_requires_an_indefinite_solver():
    with pytest.raises(TypeError):
        DilationSolver("lu")
    singular = DilationSolver(LUSolver())
    with pytest.raises(RuntimeError):
        singular.prepare([[0]])


def test_dilated_newton_matches_pypower_and_original_power_balance():
    pp = pytest.importorskip("pypower.api")
    case = pf.from_ppc(pp.case14())
    options = pp.ppoption(PF_ALG=1, PF_TOL=1e-10, VERBOSE=0, OUT_ALL=0)
    oracle, ok = pp.runpf(pp.case14(), options)
    run = pf.newton_power_flow(case, solver=DilationSolver(LUSolver()), tol=1e-10)
    assert ok and run.converged
    np.testing.assert_allclose(run.vm, oracle["bus"][:, 7], rtol=0, atol=1e-9)
    np.testing.assert_allclose(run.va, oracle["bus"][:, 8], rtol=0, atol=1e-7)
    v = run.vm * np.exp(1j * np.deg2rad(run.va))
    error = v * (pf.make_ybus(case) @ v).conj() - pf.make_sbus(case)
    _, pv, pq = pf.bus_types(case)
    mismatch = np.r_[error.real[pv], error.real[pq], error.imag[pq]]
    assert np.max(abs(mismatch)) < 1e-10
    assert run.solver["matrix_size"] == mismatch.size
    assert run.solver["dilated_size"] == 2 * mismatch.size
    assert run.solver["factorizations"] == run.iterations


@pytest.mark.parametrize("size", [None, 8])
def test_signed_hhl_on_a_nonsymmetric_newton_step(size):
    pp = pytest.importorskip("pypower.api")
    case = pf.from_ppc(pp.case9())
    linear = DilationSolver(SignedHHLSolver(clock_qubits=12, refine_iters=4))
    solver = SchurSolver(linear, size=size) if size else linear
    run = pf.newton_power_flow(case, solver=solver, tol=1e-10)
    ref = pf.newton_power_flow(case, tol=1e-10)
    assert run.converged and run.mismatch[-1] < 1e-10
    np.testing.assert_allclose(run.vm, ref.vm, rtol=0, atol=1e-9)
    np.testing.assert_allclose(run.va, ref.va, rtol=0, atol=1e-7)
    stats = run.solver
    n = size or stats["matrix_size"]
    q = (2 * n - 1).bit_length()
    assert stats["dilated_size"] == 2 * n
    assert stats["negative_eigenvalues"] == n
    assert stats["clock_resolved"] and stats["rotations_per_call"] == 4094
    assert stats["total_qubits"] == q + 13
    assert stats["map_bytes"] == 8 * (2**q)**2
    assert stats["statevector_bytes"] == 16 * 2**(q + 13)
    assert stats["expected_postselection_attempts"] >= stats["quantum_calls"] >= run.iterations
    assert stats["factorizations"] == (run.iterations if size else 0)
    if size:
        assert stats["setup_rhs"] > size and stats["solve_rhs"] == 2 * run.iterations


def test_changing_jacobians_sum_costs_and_report_peak_width(two_bus):
    class Instrumented(LinearSolver):
        name = "instrumented"

        def __init__(self):
            self.matrices = []

        def prepare(self, A):
            self.matrices.append(A.toarray())

        def solve(self, b):
            return np.linalg.solve(self.matrices[-1], b)

        def info(self):
            k = len(self.matrices)
            return dict(quantum_calls=k, total_qubits=12 - k, expected_postselection_attempts=k + 0.5,
                        kappa=np.linalg.cond(self.matrices[-1]))

    backend = Instrumented()
    run = pf.newton_power_flow(two_bus, solver=DilationSolver(backend))
    reference = pf.newton_power_flow(two_bus)
    assert run.converged and run.iterations == reference.iterations
    np.testing.assert_allclose(run.vm, reference.vm)
    np.testing.assert_allclose(run.va, reference.va)
    n = len(backend.matrices)
    stats = run.solver
    assert not np.array_equal(backend.matrices[0], backend.matrices[-1])
    assert stats["solves"] == stats["preparations"] == run.iterations == n
    assert stats["factorizations"] == 0
    assert stats["quantum_calls"] == n * (n + 1) // 2
    assert stats["expected_postselection_attempts"] == stats["quantum_calls"] + n * 0.5
    assert stats["total_qubits"] == 11
    assert stats["kappa"] == max(np.linalg.cond(A) for A in backend.matrices)
    assert stats["stop"] == "converged"


def test_backtracking_reuses_the_same_correction(two_bus):
    class Overshoot(LUSolver):
        def solve(self, b):
            return 4 * super().solve(b)

    solver = Overshoot()
    run = pf.newton_power_flow(two_bus, solver=solver, max_iter=1)
    assert run.iterations == 1
    assert solver.info()["solves"] == run.solver["solves"] == 1
    assert run.solver["stop"] == "iteration limit"
    # Full overshoot would change this angle by more than 15 degrees.
    assert abs(run.va[1]) < 10
    assert run.mismatch[-1] < run.mismatch[0]


def test_stalled_correction_is_counted_but_never_accepted(two_bus):
    class Stalled(LUSolver):
        def solve(self, b):
            return np.zeros_like(b)

    start = pf.newton_power_flow(two_bus, max_iter=0)
    run = pf.newton_power_flow(two_bus, solver=Stalled())
    assert start.solver["factorizations"] == start.solver["preparations"] == 0
    assert not run.converged and run.iterations == 0
    assert run.solver["stop"] == "no decreasing step"
    assert run.solver["preparations"] == run.solver["solves"] == 1
    np.testing.assert_array_equal(run.vm, start.vm)
    np.testing.assert_array_equal(run.va, start.va)
    np.testing.assert_array_equal(run.mismatch, start.mismatch)


@pytest.mark.parametrize("wrapper", [DilationSolver, lambda solver: solver])
@pytest.mark.parametrize("bad", [lambda b: b[:, None], lambda b: b * 1j, lambda b: b * np.nan])
def test_skip_invalid_step_before_backtracking(two_bus, wrapper, bad):
    class Invalid(LUSolver):
        def solve(self, b):
            return bad(b)

    with pytest.raises(ArithmeticError, match="invalid"):
        pf.newton_power_flow(two_bus, solver=wrapper(Invalid()))


def test_no_work_when_initial_power_is_balanced(two_bus):
    two_bus.bus[1, 2:4] = 0.
    run = pf.newton_power_flow(two_bus, solver=DilationSolver(LUSolver()))
    assert run.converged and not run.iterations
    assert run.solver["solves"] == run.solver["preparations"] == 0
    assert run.solver["stop"] == "converged"
