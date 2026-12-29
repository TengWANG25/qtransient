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
        assert list(data) == ["title", "unit", "limit", "solves", "gmres", "rows", "columns", "values", "b"]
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


def gmres_products(A, b, limit):
    """Products with A that GMRES needs until no entry of the residual is above the limit, by Arnoldi's method."""
    V, H = [b / np.linalg.norm(b)], np.zeros((len(b) + 1, len(b)))
    for k in range(len(b)):
        w = A @ V[k]
        for _ in range(2):
            for i, v in enumerate(V):
                h = v @ w
                H[i, k] += h
                w = w - h * v
        H[k + 1, k] = np.linalg.norm(w)
        start = np.zeros(k + 2)
        start[0] = np.linalg.norm(b)
        y = np.linalg.lstsq(H[:k + 2, :k + 1], start, rcond=None)[0]
        if np.abs(b - A @ (np.array(V).T @ y)).max() <= limit:
            return k + 1
        V.append(w / H[k + 1, k])


def test_trivial_answers_make_gmres():
    """The numbers of products to beat, against another implementation of GMRES."""
    plain, scaled = qt.score(lambda A, b: b), qt.score(lambda A, b: b / np.diag(A))
    for system, one, two in zip(SYSTEMS.values(), plain.rows, scaled.rows, strict=True):
        products = [gmres_products(A, system.b, system.limit) for A in (system.A, system.A / np.diag(system.A))]
        assert one["solved"] and two["solved"]
        assert [one["calls"], two["calls"]] == pytest.approx(products, abs=2)
        assert system.gmres == pytest.approx(min(one["calls"], two["calls"]), abs=1)  # 1 for rounding at the limit


def test_every_direct_solver_passes_in_one_call():
    for solver in ("lu", qt.LUSolver(), np.linalg.solve):
        score = qt.score(solver)
        assert score.solved == len(score.rows) == len(SYSTEMS)
        assert score.useful == len(SYSTEMS) - 1  # GMRES needs only one product for the smallest system
        assert {row["calls"] for row in score.rows} == {1}
        assert list(score.rows[0]) == [
            "system", "unknowns", "solved", "calls", "gmres", "imbalance", "limit", "unit", "note"]


def test_length_sign_and_phase_do_not_matter():
    rng = np.random.default_rng(2)

    def state(A, b):
        x = np.linalg.solve(A, b)
        return x / np.linalg.norm(x) * np.exp(2j * np.pi * rng.random())

    score = qt.score(state)
    assert score.solved == len(SYSTEMS) and {row["calls"] for row in score.rows} == {1}


def test_scaled_and_column_answers():
    system = SYSTEMS["dc-14bus"]
    x = np.linalg.solve(system.A, system.b)
    assert system.imbalance(x[:, None]) <= system.limit
    for factor in (1e-250, 1e200):
        assert qt.score(lambda A, b: factor * x[:, None], [system], max_calls=1).solved == 1
    with pytest.raises(ValueError, match="vector"):
        qt.score(lambda A, b: np.eye(2), [SYSTEMS["emt-line"]])


def test_two_orthogonal_complex_answers_span_the_solution():
    system = qt.LinearSystem("pair", "", np.eye(2), [1, 2], 1e-10)
    answers = iter(([1, 1j], [1, -1j]))
    row, = qt.score(lambda A, b: next(answers), [system], max_calls=2).rows
    assert row["solved"] and row["calls"] == 2


@pytest.mark.parametrize("key", ["system", "unknowns", "solved", "calls", "gmres", "imbalance", "limit",
                                 "unit", "note", "GMRES", " solved "])
def test_cost_cannot_replace_a_score_column(key):
    system = SYSTEMS["dc-14bus"]
    row, = qt.score(lambda A, b: b, [system], max_calls=1).rows
    assert not row["solved"] and row["imbalance"] > system.limit
    assert row["imbalance"] == pytest.approx(68.03, abs=0.01)
    with pytest.raises(ValueError, match="reserved"):
        qt.score(lambda A, b: (b, {key: 1}), [system], max_calls=1)


def test_bad_costs_do_not_affect_other_rows():
    def custom(A, b):
        return np.linalg.solve(A, b), ({"runs": 12, "calls": 0} if b.size == 13 else {"runs": 3})

    score = qt.score(custom, qt.linear_systems("dc-14bus", "emt-line"))
    bad, good = score.rows
    assert score.solved == score.useful == 1
    assert not bad["solved"] and "reserved" in bad["note"] and bad["runs"] is None
    assert good["solved"] and good["calls"] == 1 and good["runs"] == 3 and good["note"] == ""


@pytest.mark.parametrize("cost", [None, [], {1: 2}, {" ": 2}, {"runs": True}, {"runs": -1}, {"runs": "2"},
                                  {"runs": 1j}, {"depth": np.nan}, {"uses": np.inf}, {"runs": 10**400}])
def test_invalid_costs(cost):
    with pytest.raises(ValueError, match="cost"):
        qt.score(lambda A, b: (b, cost), [SYSTEMS["dc-14bus"]], max_calls=1)


def test_costs_sum_without_wrapping_or_overflow():
    system = SYSTEMS["dc-14bus"]
    row, = qt.score(lambda A, b: (b, {"runs": np.int64(2**62)}), [system], max_calls=np.int64(2)).rows
    assert row["runs"] == 2**63
    with pytest.raises(ValueError, match="finite"):
        qt.score(lambda A, b: (b, {"runs": 1e308}), [system], max_calls=2)


def test_invalid_statistics_after_an_exact_solve():
    class BadStatistics(qt.LUSolver):
        def info(self):
            return {"expected_postselection_attempts": np.nan if self.bad else 2.0}

        def solve(self, b):
            self.bad = b.size == 13
            return super().solve(b)

    bad, good = qt.score(BadStatistics(), qt.linear_systems("dc-14bus", "emt-line")).rows
    assert not bad["solved"] and "finite" in bad["note"] and bad["runs"] is None
    assert good["solved"] and good["runs"] == 2


@pytest.mark.parametrize("budget", [True, 0, -1, 1.5, np.nan, np.inf])
def test_invalid_score_budget(budget):
    with pytest.raises(ValueError, match="max_calls"):
        qt.score("lu", [SYSTEMS["dc-14bus"]], max_calls=budget)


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


def test_random_and_repeated_answers():
    rng = np.random.default_rng(5)
    system = SYSTEMS["dc-14bus"]
    row, = qt.score(lambda A, b: rng.normal(size=len(b)), [system]).rows
    assert row["solved"] and row["calls"] == system.unknowns  # any independent vectors span the solution
    first = np.linalg.solve(system.A, system.b) + 1
    row, = qt.score(lambda A, b: first, [system], max_calls=20).rows
    assert not row["solved"] and row["calls"] == 20 and row["imbalance"] < np.abs(system.b).max()


def test_report(tmp_path):
    def small_only(A, b):
        if len(b) > 4:
            raise MemoryError("too large " * 40)
        return np.linalg.solve(A, b), {"qubits": 3, "uses": 12_345.6} if len(b) > 2 else {"qubits": 2}

    score = qt.score(small_only, qt.linear_systems(max_unknowns=12))
    assert score.solved == 2
    lines = str(score).splitlines()
    assert lines[0].split() == [
        "system", "unknowns", "solved", "calls", "GMRES", "imbalance", "limit", "qubits", "uses"]
    assert lines[1].split()[:5] == ["emt-rlc", "2", "yes", "1", "1"] and lines[1].split()[-2:] == ["2", "-"]
    assert lines[2].split()[-2:] == ["3", "12,346"]
    assert lines[4] == "2 of 3 systems solved, 1 with fewer calls than GMRES needs products"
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
    mine = qt.LinearSystem("mine", "", np.eye(2), [1.0, 2.0], 0.1)  # without the products of GMRES
    assert str(qt.score("lu", [mine])).splitlines()[1].split()[:5] == ["mine", "2", "yes", "1", "-"]


def test_solvers_of_this_package():
    small = qt.linear_systems(max_unknowns=13)
    exact = qt.score(qt.SignedHHLSolver(8), small)
    assert exact.solved == len(small)
    for row, system in zip(exact.rows, small):
        solver = qt.SignedHHLSolver(8)
        solver.prepare(system.A)
        again, = qt.score(lambda A, b: solver.solve(b), [system]).rows
        info = solver.info()
        assert again["calls"] == row["calls"] == info["quantum_calls"]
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


def table(section):
    """The rows of the guide's table in a section that begin with the name of a system."""
    lines = GUIDE.split(f"## {section}")[1].split("\n## ")[0].splitlines()
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("| `")]


def test_guide_lists_the_systems():
    rows = table("The systems")
    assert [row[0].strip("`") for row in rows] == list(SYSTEMS)
    for (name, title, unknowns, kappa, accuracy, solves), system in zip(rows, SYSTEMS.values()):
        assert title == system.title
        assert int(unknowns) == system.unknowns and int(solves.replace(",", "")) == system.solves
        assert float(kappa.replace(",", "")) == pytest.approx(system.kappa, rel=0.05)
        assert float(accuracy) == pytest.approx(system.accuracy, rel=0.06)


def test_guide_lists_the_results(results):
    rows = table("First results")
    assert [row[0].strip("`") for row in rows] == list(SYSTEMS)
    uses = {(r["system"], r["solver"], r["readout"]): float(r["uses"]) for r in results}
    for name, *numbers in rows:
        name = name.strip("`")
        expected = [SYSTEMS[name].gmres, *(uses[name, solver, readout] for readout in ("exact", "measured")
                                           for solver in ("QSVT", "HHL"))]
        assert [float(n.replace(",", "")) for n in numbers] == pytest.approx(expected, rel=0.06)
    for row in results:
        most = max(1, SYSTEMS[row["system"]].gmres // 2)
        assert row["solver"] == "GMRES" or float(row["calls"]) <= most
    settings = [r["setting"] for r in results if r["solver"] == "QSVT"]
    assert len(settings) == 2 * len(SYSTEMS)

    def said(sentence, text=GUIDE):
        """The numbers that stand for # in a sentence."""
        pattern = re.escape(sentence).replace(r"\#", r"([\d.,]*\d)")
        return [float(n.replace(",", "")) for n in re.search(pattern, text).groups()]

    ratio = lambda one, two: sorted(uses[(name, *one)] / uses[(name, *two)] for name in SYSTEMS)
    exact, measured = (ratio(("HHL", readout), ("QSVT", readout)) for readout in ("exact", "measured"))
    reading = ratio(("QSVT", "measured"), ("QSVT", "exact"))
    numbers = [exact[0], exact[-1], measured[0], measured[-1]]
    assert said("HHL needs # to # times as many uses with the exact state and # to # times as many with "
                "measurements") == pytest.approx(numbers, rel=0.06)
    qsvt = (ROOT / "docs/qsvt.md").read_text(encoding="utf-8")
    assert said("HHL needed # to # times as many uses", qsvt) == pytest.approx([min(numbers), max(numbers)], rel=0.06)
    assert said("With measurements QSVT needs # to # million times as many uses") == pytest.approx(
        [reading[0], reading[-1] / 1e6], rel=0.06)
    assert said("in # of the 14 systems with the exact state and in # with measurements") == [
        sum("kappa" in r["setting"] for r in results if r["readout"] == readout) for readout in ("exact", "measured")]
    gmres, exact, measured = (uses[("dc-14bus", *key)] for key in [("GMRES", ""), ("QSVT", "exact"), ("QSVT", "measured")])
    assert said("GMRES needs # products with the matrix. With at most five calls, the best quantum solver uses the matrix "
                "# times, or # million times") == pytest.approx([gmres, exact, measured / 1e6], rel=0.06)


@pytest.mark.filterwarnings("ignore:HHL")  # small clocks
def test_quantum_results_for_small_systems(results, make):  # make puts the examples on the path
    pytest.importorskip("nwqlib", reason="needs the nwqlib extra")
    study = importlib.import_module("score_solvers")
    for name in ("emt-line", "emt-9bus"):
        for kind in ("QSVT", "HHL"):
            kappa = float(next(r["scaled_kappa"] for r in results if r["system"] == name))
            for found in study.fewest_uses(SYSTEMS[name], kind, kappa, True):
                key = (name, kind, found["readout"])
                old = next(float(r["uses"]) for r in results if (r["system"], r["solver"], r["readout"]) == key)
                assert found["uses"] == pytest.approx(old, rel=0.01 if found["readout"] == "exact" else 0.3)


@pytest.mark.parametrize("code, expected", EXAMPLES)
def test_guide_examples_print_what_the_page_says(code, expected):
    if "nwqlib" in code or "QSVT" in code:
        pytest.importorskip("nwqlib", reason="needs the nwqlib extra")
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    printed, page = ([re.split("  +", line) for line in text.strip().splitlines()] for text in (done.stdout, expected))
    assert (printed[0], printed[-1]) == (page[0], page[-1])
    for row, old in zip(printed[1:-1], page[1:-1], strict=True):
        row, old = dict(zip(page[0], row, strict=True)), dict(zip(page[0], old, strict=True))
        assert [row.pop("imbalance").split()[1], old.pop("imbalance").split()[1]] == [row["limit"].split()[1]] * 2
        for key in ("calls", "runs", "uses"):  # rounding can add a call where the limit is just met
            if key in row:
                assert float(row.pop(key).replace(",", "")) == pytest.approx(
                    float(old.pop(key).replace(",", "")), abs=1 if key == "calls" else 0, rel=0.01)
        assert row == old
