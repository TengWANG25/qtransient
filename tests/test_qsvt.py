"""NWQLib's QSVT solver against its own circuit, plain references, and the guide docs/qsvt.md."""

import csv
import math
import re
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import jv

pytest.importorskip("nwqlib", reason="needs the nwqlib extra")
from qiskit.quantum_info import Statevector

import qtransient as qt
from qtransient import powerflow as pf
from qtransient.linsolve.qsvt import EXTRA_QUBITS

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/qsvt.md").read_text(encoding="utf-8")
MATRICES = {
    "2 unknowns": np.array([[2.0, -1.0], [-1.0, 3.0]]),
    "3 unknowns, padded": np.array([[4.0, -1.0, 0.0], [-1.0, 3.0, -1.0], [0.0, -1.0, 2.0]]),
    "both signs": np.array([[2.0, -1.0, 0.0, 0.5], [-1.0, -2.0, 1.0, 0.0], [0.0, 1.0, 3.0, 0.0], [0.5, 0.0, 0.0, -1.0]]),
    "chain of 8": 2.2 * np.eye(8) - np.eye(8, k=1) - np.eye(8, k=-1),
}


@pytest.fixture(scope="module")
def study():
    sys.path.insert(0, str(ROOT / "examples"))
    try:
        yield runpy.run_path(str(ROOT / "examples/qsvt_study.py"))
    finally:
        sys.path.remove(str(ROOT / "examples"))


@pytest.fixture(scope="module")
def archive():
    with (ROOT / "benchmarks/qsvt.csv").open(encoding="utf-8", newline="") as stream:
        return [{**row, "scaled": row["scaled"] == "True", "met": row["met"] == "True",
                 "uses_in_all": int(row["uses_in_all"])} for row in csv.DictReader(stream)]


@pytest.mark.parametrize("A", MATRICES.values(), ids=MATRICES)
def test_simulated_circuit_gives_the_planned_polynomial(A):
    analytic, circuit = qt.QSVTSolver(0.01), qt.QSVTSolver(0.01, mode="circuit")
    b = np.random.default_rng(5).normal(size=len(A))
    x = np.linalg.solve(A, b)
    for solver in (analytic, circuit):
        solver.prepare(A)
        assert np.linalg.norm(solver.solve(b) - x) < 0.02 * np.linalg.norm(x)
    # NWQLib allows its rotation angles a tenth of the tolerance.
    angles = 0.1 * 0.01 * analytic.inverse_gain / analytic.encoding.scale
    assert np.linalg.norm(circuit._map - analytic._map, 2) <= angles * (1 + 1e-3)
    assert circuit.info()["statevector_simulations"] == circuit.encoding.dim
    assert analytic.info()["statevector_simulations"] == 0

    # A run succeeds if all qubits but the last ones are measured as 0. The last ones then hold the solution.
    psi = np.asarray(Statevector(circuit.build_circuit(b)))
    assert circuit.total_qubits == circuit.encoding.num_qubits + EXTRA_QUBITS
    kept = psi.reshape(-1, 2**EXTRA_QUBITS)[:, 0]
    assert np.linalg.norm(kept) ** 2 == pytest.approx(circuit.info()["success_probability_mean"], abs=1e-9)
    unit = circuit.solve(b) / np.linalg.norm(circuit.solve(b))
    np.testing.assert_allclose(kept / np.linalg.norm(kept), np.r_[unit, np.zeros(len(kept) - len(A))], atol=1e-8)


@pytest.mark.parametrize("kappa", [2.0, 10.4, 121.0])
@pytest.mark.parametrize("tolerance", [0.5, 0.1, 1e-3])
def test_polynomial_is_the_shortest_within_the_tolerance(kappa, tolerance):
    solver = qt.QSVTSolver(tolerance)
    solver.prepare(np.diag([1.0, -kappa]))
    z = np.r_[1 / kappa, np.geomspace(1 / kappa, 1, 2001)[1:-1], 1]
    gain = solver.inverse_gain / solver.encoding.scale
    error = np.abs(z * solver.inverse_profile(z) / gain - 1)
    assert error.max() <= tolerance * (1 + 1e-9)
    np.testing.assert_allclose(solver.inverse_profile(-z), -solver.inverse_profile(z), atol=1e-12)
    # The smallest error of an odd polynomial of degree d is 1 / cosh((d + 1) / 2 log((kappa + 1) / (kappa - 1))).
    least = lambda d: 1 / math.cosh((d + 1) / 2 * math.log((kappa + 1) / (kappa - 1)))
    d = solver.info()["matrix_uses"]
    assert error.max() == pytest.approx(least(d), rel=1e-3)
    assert least(d) <= tolerance and (d == 1 or least(d - 2) > tolerance)
    # The amplitudes stay below 1, and only just.
    assert 0.99 < np.abs(solver.inverse_profile(np.linspace(-1, 1, 20001))).max() < 1


def test_polynomial_that_leaves_out_the_smallest_eigenvalues():
    Q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(4, 4)))
    lam = np.array([1.0, 0.3, -0.1, 0.01])
    A = 7 * (Q * lam) @ Q.T
    A = (A + A.T) / 2
    full, short = qt.QSVTSolver(0.1), qt.QSVTSolver(0.1, kappa=20)
    for solver in (full, short):
        solver.prepare(A)
    assert full.info()["matrix_uses"] > 4 * short.info()["matrix_uses"]
    assert full.total_qubits == short.total_qubits == 5
    inverse = lam * short.inverse_profile(lam) * short.encoding.scale / short.inverse_gain  # 1 is the exact inverse
    assert np.abs(inverse[:3] - 1).max() <= 0.1 and 0 < inverse[3] < 0.1
    assert np.abs(short.inverse_profile(np.linspace(-1, 1, 20001))).max() < 1  # so a circuit for it exists
    b = Q @ [1.0, 2.0, -1.0, 0.5]
    refined = qt.QSVTSolver(0.1, kappa=20, refine_iters=200, refine_tol=1e-10)
    refined.prepare(A)
    np.testing.assert_allclose(refined.solve(b), np.linalg.solve(A, b), rtol=1e-6)
    same = qt.QSVTSolver(0.1, kappa=100)  # covers all of them
    same.prepare(A)
    np.testing.assert_allclose(same.inverse_profile(lam), full.inverse_profile(lam), rtol=1e-6)
    with pytest.raises(ValueError, match="kappa must be None"):
        short.build_circuit(b)


def test_voltage_tolerance_and_resources(study):
    line = study["build_circuit"]
    exact = qt.simulate(line(), 10e-6, 2e-3)
    goal = qt.VoltageTolerance("n4", 1e-3, max_refinements=30, on_failure="raise")
    for solver in (qt.QSVTSolver(0.5), qt.QSVTSolver(0.01), qt.QSVTSolver(0.1, mode="circuit"),
                   qt.DiagonalScaling(qt.QSVTSolver(0.1))):
        run = qt.simulate(line(), 10e-6, 2e-3, solver, accuracy=goal)
        assert run.accuracy.met and run.max_error(exact, "n4") < 1e-3
        assert run.solver["total_qubits"] == 5
    report = qt.benchmark(line(), 10e-6, 1e-4, "n4", {"qsvt": qt.QSVTSolver(0.1)}, count_gates=True)
    row = report.rows[1]
    assert (row["modeled_qubits"], row["logical_calls"]) == (5, 10) and row["representative_cx"] > 0
    assert report.metadata["dependencies"]["nwqlib"]


def test_a_user_defined_model_runs_with_qsvt():
    """The load stays out of the nodal matrix, so one polynomial serves the whole run."""
    net = qt.Circuit("DC feeder")
    net.add_voltage_source("V", "in", "0", 380, r_series=0.05)
    net.add_inductor("L", "in", "bus", 50e-6).add_capacitor("C", "bus", "0", 5e-3)
    net.add_resistor("cable", "bus", "rack", 0.02).add_capacitor("Cr", "rack", "0", 1e-3)
    net.add_model("servers", "rack", lambda t, v: 20e3 * v / max(v, 200) ** 2)
    exact = qt.simulate(net, 10e-6, 5e-3)
    plain, refined = (qt.simulate(net, 10e-6, 5e-3, solver=qt.QSVTSolver(tolerance=1e-4, refine_iters=count))
                      for count in (0, 2))
    assert plain.solver["quantum_calls"] == 500 + 1  # one per step and one for the terminal of the model
    assert plain.max_error(exact) < 5 and refined.max_error(exact) < 1e-6


def test_power_flow_with_both_signs_and_a_nonsymmetric_matrix():
    case = pf.grid_case(4, 4)
    exact = pf.newton_power_flow(case)
    fast = pf.ac_power_flow(case, qt.QSVTSolver(0.1), "qsvt")
    newton = pf.newton_power_flow(case, solver=qt.DilationSolver(qt.QSVTSolver(0.01, max_qubits=6)))
    for flow in (fast, newton):
        assert flow.converged
        np.testing.assert_allclose(flow.vm, exact.vm, atol=1e-7)
    assert pf.dc_power_flow(case, qt.QSVTSolver(1e-3, refine_iters=5)).converged


def test_solution_read_from_a_finite_number_of_copies():
    A = MATRICES["both signs"]
    b = np.array([1.0, 0.5, -1.0, 2.0])
    solver = qt.FeedbackSolver(qt.QSVTSolver(0.1), qt.FixedShots(4000), tol=1e-8, seed=3)
    solver.prepare(A)
    np.testing.assert_allclose(solver.solve(b), np.linalg.solve(A, b), atol=1e-7)
    assert solver.info()["copies"] > 0


def test_wrong_settings_and_failed_setup(monkeypatch):
    for bad in (dict(tolerance=0.0), dict(tolerance=1.0), dict(tolerance=float("nan")), dict(mode="noisy"),
                dict(kappa=0.5), dict(kappa=float("inf")), dict(kappa=float("nan")), dict(kappa=5, mode="circuit")):
        with pytest.raises(ValueError):
            qt.QSVTSolver(**bad)
    solver = qt.get_solver("qsvt", tolerance=0.1)
    for call in (lambda: solver.solve([1.0, 2.0]), solver.build_circuit, lambda: solver.inverse_profile(1.0),
                 lambda: solver.inverse_gain, lambda: solver.total_qubits):
        with pytest.raises(RuntimeError, match="prepare"):
            call()
    solver.prepare(MATRICES["2 unknowns"])
    for bad in ([0.0, 0.0], [1.0, 2.0, 3.0]):
        with pytest.raises(ValueError):
            solver.build_circuit(bad)
    with pytest.raises(ValueError, match="nonsingular"):
        solver.prepare(np.diag([1.0, 0.0]))
    with pytest.raises(RuntimeError, match="prepare"):  # nothing of the last matrix is left
        solver.solve([1.0, 2.0])
    monkeypatch.setattr("qtransient.linsolve.qsvt.MAX_CIRCUIT_QUBITS", 4)
    qt.QSVTSolver(0.5, mode="circuit").prepare(np.eye(2))
    with pytest.raises(ValueError, match="simulates 5 qubits; the limit is 4"):
        qt.QSVTSolver(0.5, mode="circuit").prepare(np.eye(3))


def test_an_evolution_takes_about_as_many_uses_as_its_time():
    """The study counts t uses for an evolution exp(-i x t). Here x = cos(theta).

    The amplitudes after q uses of the gate are trigonometric polynomials of degree q in
    theta. The Bessel functions J_k(t) are the coefficients of the evolution, so those
    beyond q are an error that no circuit avoids. With q = t it is above 10 %.
    """
    for t in (3, 5.5, 11, 22, 44, 88, 176, 402):
        k = np.arange(math.floor(t) + 1, math.floor(t) + 200)
        assert np.sqrt(2 * np.sum(jv(k, t) ** 2)) > 0.1


def test_archive_holds_the_table_of_the_guide(study, archive):
    assert len(archive) == 88
    best = study["best"](archive)
    table = [[cell.strip() for cell in line.strip("|").split("|")]
             for line in GUIDE.split("## Against HHL")[1].splitlines() if re.match(r"\| .*QSVT, tol|\| .*HHL.*clock", line)]
    assert len(best) == len(table) == 8
    ratios = []
    for row, (case, kappa, solver, *numbers) in zip(best, table):
        setting = float(re.search(r"\d+(\.\d+)?", solver).group())
        assert setting == float(row["setting"])
        assert ("QSVT" in solver, "Signed" in solver) == (row["solver"] == "QSVT", row["solver"] == "signed HHL")
        assert [int(n.replace(",", "")) for n in numbers] == [
            int(row[key]) for key in ("qubits", "uses_per_run", "expected_runs", "uses_in_all")]
        if case:
            assert case.lower() == row["case"].lower() + ", scaled" * row["scaled"]
            assert int(kappa.split(",")[0]) == round(float(row["kappa"]))
            hhl = row
        else:
            ratios.append(hhl["uses_in_all"] / row["uses_in_all"])
            assert int(row["qubits"]) <= int(hhl["qubits"])
    assert f"at least {min(ratios):.1f} to {max(ratios):.1f} times as often" in GUIDE
    gates = [round(int(row["cx_per_run"]) * int(row["expected_runs"]) / 1e6) for row in best[:2]]
    assert f"{gates[1]} million for QSVT and {gates[0]} million for HHL" in GUIDE
    lengths = {round(float(r["kappa"])): r["uses_per_run"] for r in archive if (r["solver"], r["setting"]) == ("QSVT", "0.5")}
    assert "it is {} at κ = 2, {} at 10, {} at 55 and {} at 121".format(*(lengths[k] for k in (2, 10, 55, 121))) in GUIDE


@pytest.mark.filterwarnings("ignore:HHL")  # small clocks
def test_best_settings_give_the_archived_numbers_again(study, archive):
    for row in study["best"](archive):
        kind = next(kind for name, kind, _ in study["SOLVERS"] if name == row["solver"])
        setting = float(row["setting"]) if kind is qt.QSVTSolver else int(row["setting"])
        again = study["CASES"][row["case"]](lambda: kind(setting), row["scaled"])
        assert again["met"] and (again["qubits"], again["uses_per_run"]) == (int(row["qubits"]), int(row["uses_per_run"]))
        assert again["uses_in_all"] == pytest.approx(row["uses_in_all"], rel=0.02)


@pytest.mark.parametrize("code, expected", re.findall(r"```python\n(.*?)```\n\n```text\n(.*?)```", GUIDE, re.S))
def test_guide_examples_print_what_the_page_says(code, expected):
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == expected.split()
