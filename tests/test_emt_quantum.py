"""EMT runs with quantum backends against the sparse LU reference."""

import warnings

import numpy as np
from conftest import line_ladder, needs_qiskit, series_rlc

import qtransient as qt


def test_hhl_with_refinement_matches_lu():
    ckt = line_ladder()
    ref = qt.simulate(ckt, 20e-6, 5e-3)
    res = qt.simulate(ckt, 20e-6, 5e-3, solver=qt.HHLSolver(clock_qubits=8, refine_iters=3))
    assert res.max_error(ref) < 1e-6
    assert res.solver["system_qubits"] == 2


@needs_qiskit
def test_hhl_circuit_and_analytic_modes_give_the_same_waveforms():
    ckt = series_rlc()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a = qt.simulate(ckt, 1e-5, 1e-3, solver=qt.HHLSolver(clock_qubits=4, mode="analytic"))
        c = qt.simulate(ckt, 1e-5, 1e-3, solver=qt.HHLSolver(clock_qubits=4, mode="circuit"))
    assert a.max_error(c) < 1e-10


def test_vqls_matches_lu():
    ckt = line_ladder()
    ref = qt.simulate(ckt, 20e-6, 4e-3)
    res = qt.simulate(ckt, 20e-6, 4e-3, solver=qt.VQLSSolver(seed=3))
    assert res.max_error(ref) < 1e-4
    assert res.solver["not_converged"] == 0
    assert res.residual.max() < 1e-4


def test_solver_by_name():
    ckt = series_rlc()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = qt.simulate(ckt, 1e-5, 2e-4, solver="hhl")
    assert res.solver["name"] == "hhl"
    assert len(res.t) == 21
