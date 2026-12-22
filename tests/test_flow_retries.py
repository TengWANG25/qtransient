"""Congruence scaling and separate power-flow controls at fixed clock width."""

from pathlib import Path
import warnings

import numpy as np
from pypower import api as pp
import pytest
from scipy import sparse

import qtransient as qt


@pytest.mark.parametrize("form", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_row_max_with_zero_and_negative_diagonals(form):
    matrix = np.array([[0., 2., -4.], [2., -8., 1.], [-4., 1., 16.]])
    original = matrix.copy()
    d = 1 / np.sqrt([4., 8., 16.])
    solver = qt.DiagonalScaling(qt.LUSolver(), mode="row_max")
    solver.prepare(form(matrix))
    np.testing.assert_array_equal(matrix, original)
    np.testing.assert_allclose(solver.factors, d)
    solver.factors[:] = 0.  # external diagnostics cannot change the solve
    for b in ([1., -3., 0.], [0., 1., 1.]):
        np.testing.assert_allclose(matrix @ solver.solve(b), b, atol=1e-13)
    assert solver.info()["preconditioner"] == "row_max"
    assert solver.info()["solves"] == 2
    with pytest.raises(ValueError, match="positive"):
        qt.DiagonalScaling(qt.LUSolver()).prepare(matrix)


def test_sparse_scaling_assembles_duplicates_without_mutating_input():
    matrix = sparse.csr_matrix(([3., -2., 4.], [0, 0, 1], [0, 2, 3]), shape=(2, 2))
    solver = qt.DiagonalScaling(qt.LUSolver(), mode="row_max")
    solver.prepare(matrix)
    assert matrix.nnz == 3
    np.testing.assert_array_equal(solver.factors, [1, .5])
    np.testing.assert_allclose(solver.solve([3, 12]), [3, 3])


@pytest.mark.parametrize("bad", [np.diag([1., 0.]), sparse.csr_matrix([[0., 0.], [1., 2.]]),
                                 np.diag([2., np.inf]), np.array([[np.nan]])])
def test_bad_scaled_matrix_leaves_no_factor_in_use(bad):
    solver = qt.DiagonalScaling(qt.LUSolver(), mode="row_max")
    solver.prepare(np.eye(2))
    with pytest.raises(ValueError):
        solver.prepare(bad)
    with pytest.raises(RuntimeError):
        solver.solve([1, 2])
    with pytest.raises(ValueError, match="mode"):
        qt.DiagonalScaling(qt.LUSolver(), mode="unknown")


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import retry_power_flow
    return retry_power_flow


def test_fixed_clock_retry_and_controls(study):
    case = qt.powerflow.from_ppc(pp.case300(), "case300")
    reference = qt.powerflow.dc_power_flow(case)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="HHL: kappa.*")
        failed = study.base.solve(case, False, qt.SignedHHLSolver(12, refine_iters=4, max_qubits=9))
        rows = list(study.trials(case, False, "direct_12", failed, reference))
    assert [r["attempt"] for r in rows] == list(study.ATTEMPTS)
    assert [r["passed"] for r in rows] == [False, False, False, True]
    assert [r["refine_iters"] for r in rows] == [4, 4, 64, 64]
    assert [r["scaling"] for r in rows] == ["none", "row_max", "none", "row_max"]
    assert all(r["clock_qubits"] == 12 and r["total_qubits"] == 22 for r in rows)
    assert all(r["retained_size"] is None and r["tolerance_pu"] == 1e-8 for r in rows)
    assert rows[-1]["quantum_calls"] <= 65
    assert rows[-1]["balance_pu"] < 1e-8
    assert rows[-1]["angle_error_deg"] < 1e-5
    assert rows[-1]["kappa"] < rows[0]["kappa"]


def test_hybrid_ac_keeps_partition_and_dilation(study):
    case = qt.powerflow.from_ppc(pp.case300(), "case300")
    reference = qt.powerflow.newton_power_flow(case)
    solver = qt.SchurSolver(qt.DilationSolver(qt.SignedHHLSolver(6, refine_iters=4)), size=8)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="HHL: kappa.*")
        run = study.base.solve(case, True, solver)
        rows = list(study.trials(case, True, "schur_hhl_6", run, reference))
    assert len(rows) == 4 and not rows[0]["passed"] and rows[-1]["passed"]
    assert all((r["retained_size"], r["dilated_size"], r["clock_qubits"]) == (8, 16, 6)
               for r in rows)
    assert all(r["iterations"] <= 10 and r["factorizations"] > 0 for r in rows)
    assert rows[-1]["scaling"] == "row_max"
    assert rows[-1]["vm_error_pu"] < 1e-7


def test_original_pass_is_not_retried(study, monkeypatch):
    case = qt.powerflow.grid_case(5, 5)
    ref = qt.powerflow.dc_power_flow(case)
    monkeypatch.setattr(study, "retry_solver", lambda *a, **kw: pytest.fail("unexpected retry"))
    assert len(list(study.trials(case, False, "lu", ref, ref))) == 1
    monkeypatch.setattr(study, "balance_pu", lambda *a: 1e-8)
    row = study.measure(case, False, "lu", "original", ref, ref)
    assert row["converged"] and not row["passed"]
