"""The linear systems, their limits and qt.score, against plain references and the guide."""

import csv
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import qtransient as qt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/qtransient/data"
GUIDE = (ROOT / "docs/linear_systems.md").read_text(encoding="utf-8")
SYSTEMS = {system.name: system for system in qt.linear_systems()}
EXAMPLES = re.findall(r"```python\n(.*?)```\n\n```text\n(.*?)```", GUIDE, re.S)


@pytest.fixture(scope="module")
def make():
    """The script that takes the systems out of the simulations."""
    sys.path.insert(0, str(ROOT / "examples"))
    try:
        yield importlib.import_module("make_linear_systems")
    finally:
        sys.path.remove(str(ROOT / "examples"))


@pytest.fixture(scope="module")
def results():
    with (ROOT / "benchmarks/linear_systems.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_files_are_plain_and_complete():
    assert list(SYSTEMS) == [s.name for s in sorted(SYSTEMS.values(), key=lambda s: (s.unknowns, s.name))]
    assert {file.stem for file in DATA.glob("*.json")} == set(SYSTEMS)
    for name, system in SYSTEMS.items():
        data = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
        assert list(data) == ["title", "unit", "limit", "solves", "rows", "columns", "values", "b"]
        A = np.zeros((len(data["b"]),) * 2)
        for row, column, value in zip(data["rows"], data["columns"], data["values"], strict=True):
            assert A[row, column] == 0 and value != 0
            A[row, column] = value
        np.testing.assert_array_equal(A, system.A)
        np.testing.assert_array_equal(data["b"], system.b)
        assert np.array_equal(A, A.T) != name.startswith("ac-")
        assert system.unit == ("A" if name.startswith("emt-") else "MW")
        x = np.linalg.solve(A, system.b)
        assert system.imbalance(x) < 1e-6 * system.limit
        # The relative accuracy is always enough: its residual could sit in a single entry.
        worst = np.zeros(system.unknowns)
        worst[0] = system.accuracy * np.linalg.norm(system.b)
        assert system.imbalance(x - np.linalg.solve(A, worst)) == pytest.approx(system.limit, rel=1e-6)


def test_choosing_systems():
    assert [s.name for s in qt.linear_systems("dc-14bus", "emt-rlc")] == ["dc-14bus", "emt-rlc"]
    assert max(s.unknowns for s in qt.linear_systems(max_unknowns=32)) <= 32
    with pytest.raises(ValueError, match="unknown linear system 'case5'.*dc-14bus"):
        qt.linear_systems("case5")
    system = SYSTEMS["emt-line"]
    with pytest.raises(ValueError):
        system.A[0, 0] = 1.0  # solvers cannot change a system by accident
    for bad in (dict(A=np.ones((2, 3)), b=[1, 2]), dict(A=np.eye(2), b=[0, 0]), dict(A=np.eye(2), b=[1, np.nan]),
                dict(A=np.eye(2), b=[1, 2], limit=0)):
        with pytest.raises(ValueError):
            qt.LinearSystem("mine", "", **{"limit": 0.1, **bad})


def test_simulations_give_the_files_again(make):
    pytest.importorskip("pypower")
    checked = 0
    for name, title, A, b, limit, unit, solves in make.build():
        system = SYSTEMS[name]
        assert (title, unit, solves) == (system.title, system.unit, system.solves)
        np.testing.assert_allclose(A.toarray(), system.A, rtol=1e-9, atol=1e-9 * np.abs(system.A).max())
        np.testing.assert_allclose(b, system.b, atol=1e-7 * np.abs(system.b).max())
        assert limit == pytest.approx(system.limit, rel=1e-4)
        checked += 1
    assert checked == len(SYSTEMS) == 14


class Off(qt.LUSolver):
    """Sparse LU that leaves an imbalance of a given size at every node."""

    def __init__(self, size, signs):
        super().__init__()
        self.size, self.signs = size, signs

    def solve(self, b):
        return super().solve(b + self.size * self.signs(b.size))


@pytest.mark.parametrize("name", [name for name in SYSTEMS if name.startswith("emt-")])
def test_limit_keeps_the_voltages_of_the_whole_run_within_a_thousandth(make, name):
    peak, dt, end, net = 1.0, 10e-6, 5e-3, None
    if name == "emt-rlc":
        net = make.rlc()
    elif name == "emt-line":
        net, end = make.two_sections(), 20e-3
    elif name == "emt-230kv":
        peak, end = 230e3 * np.sqrt(2 / 3), 50e-3
        net = make.line_230kv(peak)
    else:
        api = pytest.importorskip("pypower.api")
        net, peak, volts = make.network(getattr(api, f"case{name[4:-3]}")())
        dt, end = 50e-6, 0.1
        assert max(abs(abs(v) - phasors(net)[bus] / peak) for bus, v in volts.items()) < 1e-12
    exact = qt.simulate(net, dt, end)
    assert len(exact.t) - 1 == SYSTEMS[name].solves
    rng = np.random.default_rng(4)
    errors = [qt.simulate(net, dt, end, Off(SYSTEMS[name].limit, signs)).max_error(exact) / peak
              for signs in (lambda n: rng.choice([-1.0, 1.0], n), np.ones)]
    assert max(errors) < 1e-3
    assert 1e-3 / errors[0] > 8  # random imbalances partly cancel


def phasors(net, frequency=60.0):
    """Peak node voltages in steady state, from the elements alone."""
    omega = 2 * np.pi * frequency
    admittance = {"R": lambda v: 1 / v, "L": lambda v: 1 / (1j * omega * v), "C": lambda v: 1j * omega * v}
    nodes = sorted({node for el in net.elements for node in (el.n1, el.n2)} - {"0"})
    Y, held = np.zeros((len(nodes),) * 2, dtype=complex), {}
    for el in net.elements:
        if el.kind == "V":
            held[el.n1] = el.waveform(0.0) - 1j * el.waveform(0.25 / frequency)
            continue
        for a, b, sign in ((el.n1, el.n1, 1), (el.n2, el.n2, 1), (el.n1, el.n2, -1), (el.n2, el.n1, -1)):
            if "0" not in (a, b):
                Y[nodes.index(a), nodes.index(b)] += sign * admittance[el.kind](el.value)
    known, free = [nodes.index(n) for n in held], [k for k, n in enumerate(nodes) if n not in held]
    v = np.linalg.solve(Y[np.ix_(free, free)], -Y[np.ix_(free, known)] @ np.array(list(held.values())))
    return dict(zip([nodes[k] for k in free], np.abs(v)))


def test_every_direct_solver_passes_in_one_call():
    for solver in ("lu", qt.LUSolver(), np.linalg.solve):
        score = qt.score(solver)
        assert score.solved == len(score.rows) == len(SYSTEMS)
        assert {row["calls"] for row in score.rows} == {1}
        assert list(score.rows[0]) == ["system", "unknowns", "solved", "calls", "imbalance", "limit", "unit", "note"]


def test_length_sign_and_phase_do_not_matter():
    rng = np.random.default_rng(2)

    def state(A, b):
        x = np.linalg.solve(A, b)
        return x / np.linalg.norm(x) * np.exp(2j * np.pi * rng.random())

    score = qt.score(state)
    assert score.solved == len(SYSTEMS) and {row["calls"] for row in score.rows} == {1}


def test_inaccurate_solver_is_called_again_and_its_costs_add_up():
    system = SYSTEMS["dc-30bus"]
    seen = []

    def coarse(A, b):
        assert A is system.A
        seen.append(b.copy())
        x = np.linalg.solve(A + 0.1 * np.diag(np.diag(A)), b)
        b[:] = 0  # must not matter
        return x, {"qubits": 5 + len(seen) % 2, "depth": 100 * len(seen), "runs": 2.5}

    row, = qt.score(coarse, [system]).rows
    assert row["solved"] and row["calls"] == len(seen) > 2
    assert (row["qubits"], row["depth"], row["runs"]) == (6, 100 * len(seen), 2.5 * len(seen))
    sizes = [np.linalg.norm(b) for b in seen]
    assert all(later < earlier for earlier, later in zip(sizes, sizes[1:]))
    np.testing.assert_array_equal(seen[0], system.b)
    row, = qt.score(coarse, [system], max_calls=2).rows
    assert not row["solved"] and row["calls"] == 2 and row["imbalance"] > system.limit


def test_report(tmp_path):
    def small_only(A, b):
        if len(b) > 4:
            raise MemoryError("too large " * 40)
        return np.linalg.solve(A, b), {"qubits": 3, "uses": 12_345.6} if len(b) > 2 else {"qubits": 2}

    score = qt.score(small_only, qt.linear_systems(max_unknowns=12))
    assert score.solved == 2
    lines = str(score).splitlines()
    assert lines[0].split() == ["system", "unknowns", "solved", "calls", "imbalance", "limit", "qubits", "uses"]
    assert lines[1].split()[:4] == ["emt-rlc", "2", "yes", "1"] and lines[1].split()[-2:] == ["2", "-"]
    assert lines[2].split()[-2:] == ["3", "12,346"]
    assert lines[4] == "2 of 3 systems solved"
    assert lines[5].startswith("emt-9bus: MemoryError: too large") and len(lines[5]) <= 160
    score.to_csv(tmp_path / "score.csv")
    with (tmp_path / "score.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["uses"] == "" and float(rows[1]["uses"]) == 12_345.6 and rows[0]["unit"] == "A"
    score.to_json(tmp_path / "score.json")
    assert json.loads((tmp_path / "score.json").read_text(encoding="utf-8"))["metadata"]["max_calls"] == 1000


def test_useless_answers():
    system = SYSTEMS["emt-line"]
    for answer in (np.zeros(4), np.ones(3), np.full(4, np.nan), np.array(["a"] * 4)):
        with pytest.raises(ValueError, match="finite, nonzero vector with 4 entries"):
            qt.score(lambda A, b: answer, [system])
    with pytest.raises(ZeroDivisionError):  # an error in every system is more likely a mistake in the solver
        qt.score(lambda A, b: 1 / 0)
    with pytest.raises(ValueError, match="no system"):
        qt.score("lu", [])


def test_solvers_of_this_package():
    small = qt.linear_systems(max_unknowns=13)
    exact = qt.score(qt.SignedHHLSolver(8), small)
    assert exact.solved == len(small)
    for row, system in zip(exact.rows, small):
        solver = qt.SignedHHLSolver(8)
        solver.prepare(system.A)
        x = np.zeros(system.unknowns)
        while system.imbalance(x) > system.limit:
            x += solver.solve(system.b - system.A @ x)
        info = solver.info()
        assert row["runs"] == pytest.approx(info["expected_postselection_attempts"], rel=1e-6)
        assert row["qubits"] == info["total_qubits"]
        assert row["uses"] == pytest.approx(row["runs"] * info["matrix_uses"])
    measured = qt.score(qt.FeedbackSolver(qt.SignedHHLSolver(8), qt.FixedShots(400), tol=0.3, seed=1), small)
    assert measured.solved == len(small)
    assert all(a["uses"] > 100 * b["uses"] for a, b in zip(measured.rows, exact.rows))
    system, = qt.linear_systems("ac-14bus")
    with pytest.raises(ValueError, match="DilationSolver"):
        qt.score(qt.SignedHHLSolver(8), [system])
    assert qt.score(qt.DilationSolver(qt.SignedHHLSolver(9, max_qubits=6)), [system]).solved == 1


def test_uses_of_the_matrix_in_hhl():
    """Half of the evolution time of phase estimation and its inverse, in units of 1 / norm."""
    for solver, time in ((qt.HHLSolver(5), 2 * np.pi * 31 / 32), (qt.SignedHHLSolver(5), 2 * np.pi * 15 / 32)):
        solver.prepare(np.diag([1.0, 3.0]))
        assert solver.info()["matrix_uses"] == np.ceil(31 * time)


def test_guide_lists_the_systems():
    table = GUIDE.split("## The systems")[1].split("\n## ")[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    assert [row[0].strip("`") for row in rows] == list(SYSTEMS)
    for (name, title, unknowns, kappa, accuracy, solves), system in zip(rows, SYSTEMS.values()):
        assert title == system.title
        assert int(unknowns) == system.unknowns and int(solves.replace(",", "")) == system.solves
        assert float(kappa.replace(",", "")) == pytest.approx(system.kappa, rel=0.05)
        assert float(accuracy) == pytest.approx(system.accuracy, rel=0.06)


def test_guide_lists_the_results(results):
    table = GUIDE.split("## First results")[1].split("\n## ")[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines() if line.startswith("| `")]
    assert [row[0].strip("`") for row in rows] == list(SYSTEMS)
    exact, measured = [], []
    for name, *numbers in rows:
        found = {(r["solver"], r["readout"]): r for r in results if r["system"] == name.strip("`")}
        gmres, *quantum = (float(found[key]["uses"]) for key in (
            ("GMRES", ""), ("QSVT", "exact"), ("HHL", "exact"), ("QSVT", "measured"), ("HHL", "measured")))
        calls = float(found["QSVT", "measured"]["calls"])
        assert [float(n.replace(",", "")) for n in numbers] == pytest.approx([gmres, *quantum, calls], rel=0.06)
        assert calls > gmres
        exact.append(quantum[1] / quantum[0])
        measured.append(quantum[3] / quantum[2])
    assert f"{min(exact):.1f} to {max(exact):.0f} times as many uses with the exact state" in GUIDE
    assert f"{min(measured):.1f} to {max(measured):.0f} times as many with measurements" in GUIDE
    lowest, highest = min(exact + measured), max(exact + measured)
    assert f"HHL needed {lowest:.1f} to {highest:.0f} times as many uses" in (ROOT / "docs/qsvt.md").read_text(encoding="utf-8")
    short = [sum("kappa" in r["setting"] for r in results if r["readout"] == readout) for readout in ("exact", "measured")]
    assert f"in {short[0]} of the 14 systems with the exact state and in {short[1]} with measurements" in GUIDE
    products = [int(r["uses"]) for r in results if r["solver"] == "GMRES"]
    assert f"[{min(products)} to {max(products)}](#first-results)" in GUIDE
    dc14 = {(r["solver"], r["readout"]): float(r["uses"]) for r in results if r["system"] == "dc-14bus"}
    assert f"GMRES uses the matrix {dc14['GMRES', '']:.0f} times" in GUIDE
    assert (f"needs {round(dc14['QSVT', 'exact'], -3):,.0f} uses, or {dc14['QSVT', 'measured'] / 1e6:.0f} million "
            "with the measurements") in GUIDE


def test_gmres_counts(results, make):  # make puts the examples on the path
    study = importlib.import_module("score_solvers")
    for row in results:
        if row["solver"] == "GMRES":
            system = SYSTEMS[row["system"]]
            scaled = system.A * study.scaling(system.A) ** 2
            assert int(row["uses"]) == min(study.gmres_products(A, system.b, system.limit) for A in (system.A, scaled))


@pytest.mark.filterwarnings("ignore:HHL")  # small clocks
def test_quantum_results_for_small_systems(results, make):
    pytest.importorskip("nwqlib", reason="needs the nwqlib extra")
    study = importlib.import_module("score_solvers")
    for name in ("emt-line", "emt-9bus"):
        for kind in ("QSVT", "HHL"):
            kappa = float(next(r["scaled_kappa"] for r in results if r["system"] == name))
            for found in study.fewest_uses(SYSTEMS[name], kind, kappa, True):
                old = next(r for r in results if (r["system"], r["solver"], r["readout"]) == (name, kind, found["readout"]))
                assert found["uses"] == pytest.approx(float(old["uses"]), rel=0.01 if found["readout"] == "exact" else 0.3)


@pytest.mark.parametrize("code, expected", EXAMPLES)
def test_guide_examples_print_what_the_page_says(code, expected):
    if "nwqlib" in code or "QSVT" in code:
        pytest.importorskip("nwqlib", reason="needs the nwqlib extra")
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == expected.split()
