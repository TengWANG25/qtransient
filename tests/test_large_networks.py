"""Check the reported resource budget, clocks, and tiny end-to-end circuits."""

import csv
from pathlib import Path
import runpy

import numpy as np
import pytest
from conftest import needs_qiskit
from pypower import api as pp

import qtransient as qt
from qtransient import powerflow as pf


ROOT = Path(__file__).resolve().parents[1]
driver = runpy.run_path(str(ROOT / "examples" / "large_networks.py"))


@needs_qiskit
@pytest.mark.parametrize("ac", [False, True])
def test_case14_two_retained_variables_with_actual_qiskit_circuits(ac):
    case = pf.from_ppc(pp.case14(), "case14")
    run = pf.newton_power_flow if ac else pf.dc_power_flow
    results = []
    for mode in ("analytic", "circuit"):
        h = qt.SignedHHLSolver(5, mode=mode, refine_iters=8)
        s = qt.SchurSolver(qt.DilationSolver(h) if ac else h, size=2)
        results.append(run(case, solver=s))
    ideal, circuit = results
    assert ideal.solver["statevector_simulations"] == 0
    assert circuit.solver["statevector_simulations"] == (4 * circuit.iterations if ac else 2)
    assert circuit.solver["total_qubits"] == (8 if ac else 7)
    assert circuit.converged == ideal.converged
    np.testing.assert_allclose(circuit.va, ideal.va, atol=1e-8, rtol=0)
    np.testing.assert_allclose(circuit.vm, ideal.vm, atol=1e-10, rtol=0)
    np.testing.assert_allclose(circuit.mismatch, ideal.mismatch, atol=1e-10, rtol=0)


def test_published_design_and_resource_arithmetic():
    with (ROOT / "benchmarks" / "large_networks.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = {(case.name, flow, method)
                for case, ppc, _ in driver["networks"]() for flow in ("dc", "ac")
                for method, _ in driver["methods"](case.n_bus, flow == "ac", ppc is None)}
    assert len(rows) == len(expected) == 72
    for row in rows:
        case, flow, method = row["case"], row["flow"], row["method"]
        expected.remove((case, flow, method))
        assert (row["converged"] == "True") == (float(row["mismatch_pu"]) < 1e-8)
        assert float(row["median_s"]) > 0 and int(row["repeats"]) == 3
        order = int(row["matrix_size"])
        if method.startswith("schur"):
            assert int(row["eliminated_size"]) + int(row["retained_size"]) == order
            assert int(row["retained_size"]) == 8
            assert int(row["schur_bytes"]) == 8 * 8 * 8
            assert int(row["factor_bytes"]) >= 12 * int(row["factor_nnz"])
            assert int(row["solve_rhs"]) <= 2 * int(row["iterations"])
            order = 8
        if method in ("lu", "schur_lu", "schur_hhl_12"):
            assert row["converged"] == "True"
        if method.endswith("lu"):
            assert not row["quantum_calls"]
            continue
        if flow == "ac":
            assert int(row["dilated_size"]) == 2 * order
            order *= 2
        m = int(row["clock_qubits"])
        system = (order - 1).bit_length()
        assert int(row["total_qubits"]) == system + m + 1
        assert int(row["statevector_bytes"]) == 16 * 2**(system + m + 1)
        assert int(row["rotations_per_call"]) == 2**m - 2
        assert int(row["map_bytes"]) == 8 * 4**system
        assert float(row["expected_postselection_attempts"]) >= int(row["quantum_calls"])
    assert not expected


def test_large_mesh_ac_original_equations_and_classical_work():
    case = pf.grid_case(32, 32)
    h = qt.SignedHHLSolver(12, refine_iters=4)
    result = pf.newton_power_flow(case, solver=qt.SchurSolver(qt.DilationSolver(h), size=8))
    info = result.solver
    assert result.converged
    assert info["matrix_size"] == 1535 and info["eliminated_size"] == 1527
    assert info["factorizations"] == info["preparations"] == result.iterations
    assert info["setup_rhs"] == 8 * result.iterations
    assert info["solve_rhs"] == 2 * result.iterations
    assert info["total_qubits"] == 17 and info["dilated_size"] == 16
    _, pv, pq = pf.bus_types(case)
    v = result.vm * np.exp(1j * np.deg2rad(result.va))
    mismatch = v * np.conj(pf.make_ybus(case) @ v) - pf.make_sbus(case)
    assert np.max(abs(mismatch[np.r_[pv, pq]].real)) < 1e-8
    assert np.max(abs(mismatch[pq].imag)) < 1e-8
