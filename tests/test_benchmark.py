"""Scaling invariants, original-unit checks, regression and report tests."""
import csv
import json

import numpy as np
import pytest
from conftest import needs_qiskit, old_matrices, sparse_eye
from scipy import sparse

import qtransient as qt


def rc():
    c = qt.Circuit("rc")
    c.add_voltage_source("Vs", "src", "0", 1)
    c.add_resistor("R", "src", "a", 20)
    c.add_resistor("R2", "a", "out", 1)
    c.add_capacitor("C", "out", "0", 1e-4)
    return c


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("form", [np.array, sparse.csr_array, sparse.csc_array, *old_matrices])
def test_repeated_solve_and_stats(form):
    a = np.array([[1., -1.], [-1., 400.]])
    solver = qt.DiagonalScaling(qt.LUSolver())
    with pytest.raises(RuntimeError):
        solver.solve(np.ones(2))
    solver.prepare(form(a))
    for rhs in ([1, 0], [-2, 3], [0, 0]):
        np.testing.assert_allclose(solver.solve(rhs), np.linalg.solve(a, rhs), atol=1e-14)
    assert solver.info()["solves"] == 3
    solver.prepare(form([[9]]))
    np.testing.assert_allclose(solver.solve([3]), [1/3])
    assert solver.info()["solves"] == 1


@pytest.mark.parametrize("a", [[[0]], [[-1]], [[np.inf]], [[np.nan]], [[1+2j]],
                                [[1, 2]], [], np.empty((0, 0)), sparse.csr_array([[2j]])])
def test_invalid_preparation_clears_state(a):
    solver = qt.DiagonalScaling(qt.LUSolver())
    solver.prepare([[2]])
    with pytest.raises(ValueError):
        solver.prepare(a)
    with pytest.raises(RuntimeError):
        solver.solve([1])


@pytest.mark.parametrize("b", [[1, 2], [np.nan], [[1]], [1j], [np.inf]])
def test_bad_rhs(b):
    solver = qt.DiagonalScaling(qt.LUSolver())
    solver.prepare([[1.]])
    with pytest.raises(ValueError):
        solver.solve(b)


def test_large_sparse_remains_sparse(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("dense conversion")
    monkeypatch.setattr(sparse.csr_array, "toarray", fail)
    solver = qt.DiagonalScaling(qt.LUSolver())
    solver.prepare(sparse_eye(2000) * 3)
    np.testing.assert_allclose(solver.solve(np.ones(2000)), 1/3)


def test_emt_original_units():
    goal = qt.VoltageTolerance("out", 1e-3, max_refinements=6, on_failure="raise")
    c = rc()
    hhl = qt.DiagonalScaling(qt.HHLSolver(6))
    run = qt.simulate(c, 1e-5, 1e-3, hhl, accuracy=goal)
    lu = qt.simulate(c, 1e-5, 1e-3)
    assert run.accuracy.met
    assert run.max_error(lu, "out") <= run.accuracy.error_bound_v + 1e-11
    kcl = np.maximum(np.abs(run.i("R") - run.i("R2")), np.abs(run.i("R2") - run.i("C")))
    np.testing.assert_allclose(kcl, run.residual_inf_a, atol=5e-14)
    assert run.solver["quantum_calls"] == len(run.t)-1 + sum(run.accuracy.refinements)
    with pytest.raises(ValueError, match="refine_iters"):
        qt.simulate(c, 1e-5, 1e-3, qt.DiagonalScaling(qt.HHLSolver(6, refine_iters=1)),
                    accuracy=goal)


def test_benchmark_source_replay_current_and_exports(tmp_path):
    c = qt.Circuit("sampled")
    times = []
    def source(t):
        times.append(t)
        return len(times)
    c.add_voltage_source("V", "in", "0", source)
    c.add_resistor("R", "in", "out", 10)
    c.add_resistor("load", "out", "0", 7)
    report = qt.benchmark(c, 1e-5, 5e-5, "out",
                          {"plain": "lu", "scaled": qt.DiagonalScaling(qt.LUSolver())}, current="R")
    assert len(times) == 5
    assert [r["label"] for r in report.rows] == ["reference", "plain", "scaled"]
    for row in report.rows:
        assert row["max_error_v"] < 1e-13 and row["max_error_a"] < 1e-13
        assert row["wall_s"] >= row["solve_s"] >= 0
        assert row["logical_calls"] is None and row["target_met"] is None
    report.to_csv(tmp_path / "table.csv")
    with (tmp_path / "table.csv").open(encoding="utf-8") as stream:
        assert list(csv.DictReader(stream))[2]["scaling"] == "diagonal"
    report.to_json(tmp_path / "table.json")
    data = json.loads((tmp_path / "table.json").read_text())
    assert data["metadata"]["qtransient"] == qt.__version__
    assert data["rows"][2]["original_kappa"] == pytest.approx(1.0)


@needs_qiskit
def test_benchmark_circuit_cost_and_feedback():
    c = rc()
    report = qt.benchmark(c, 1e-5, 5e-5, "out",
                          {"candidate": qt.DiagonalScaling(qt.HHLSolver(3))}, count_gates=True)
    row = report.rows[1]
    assert row["representative_cx"] > 0 and row["representative_depth"] > 0
    assert row["expected_attempts"] >= row["logical_calls"] == 5
    study = qt.compare_histories(c, 1e-5, 5e-5, qt.DiagonalScaling(qt.HHLSolver(3)), "out")
    assert row["max_error_v"] == pytest.approx(study.max_feedback_error_v)


def test_benchmark_missed_goal_visible():
    goal = qt.VoltageTolerance("out", 1e-16, max_refinements=0)
    with pytest.warns(RuntimeWarning, match="unconfirmed"):
        report = qt.benchmark(rc(), 1e-5, 5e-5, "out", {"candidate": qt.HHLSolver(6)}, accuracy=goal)
    assert not report.rows[1]["target_met"]
    assert report.rows[1]["missed_steps"] > 0


@pytest.mark.parametrize("solvers", [{}, {"": "lu"}, {"reference": "lu"}])
def test_invalid_benchmark_labels(solvers):
    with pytest.raises(ValueError):
        qt.benchmark(rc(), 1e-5, 1e-3, "out", solvers)


def test_wrong_monitor():
    with pytest.raises(ValueError, match="benchmark node"):
        qt.benchmark(rc(), 1e-5, 1e-3, "out", {"candidate": "lu"},
                     accuracy=qt.VoltageTolerance("a", 1e-3))


@needs_qiskit
def test_schur_metadata_reports_inner_resources_without_losing_the_reduction():
    tree = qt.SchurSolver(qt.LUSolver(), size=1)
    signed = qt.SchurSolver(qt.SignedHHLSolver(3), size=1)
    report = qt.benchmark(rc(), 1e-5, 2e-5, "out", {"lu8": tree, "q": signed},
                          count_gates=True)
    _, classical, quantum = report.rows
    assert classical["solver"] == "schur(lu)"
    assert classical["solver_kappa"] is None
    assert quantum["solver"] == "schur(signed_hhl)"
    assert quantum["solver_kappa"] == pytest.approx(1)
    assert quantum["representative_cx"] > 0 and quantum["representative_depth"] > 0
    assert quantum["logical_calls"] == 2
