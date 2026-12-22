"""The query counts for one line flow, examples/one_line_flow.py, against dense algebra and simulated estimation."""

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.linalg import norm
from scipy.sparse.csgraph import connected_components

from qtransient import powerflow as pf
from qtransient import qae

ROOT = Path(__file__).resolve().parents[1]
CASE = """function mpc = small
mpc.version = '2';
mpc.baseMVA = 100.0;
mpc.bus = [
  10 1 90.0 0 5.0 0 1 1.0 0.0 230 1 1.1 0.9;
  20 3 10.0 0 0.0 0 1 1.0 0.0 230 1 1.1 0.9;
  30 2 60.0 0 0.0 0 1 1.0 0.0 230 1 1.1 0.9;
  40 1 35.0 0 0.0 0 1 1.0 0.0 230 1 1.1 0.9;
  50 1 25.0 0 0.0 0 1 1.0 0.0 230 1 1.1 0.9;
];
mpc.gen = [
  20 50.0 0 100 -100 1.0 100 1 100 0;
  30 30.0 0 100 -100 1.0 100 1 100 0;
];
mpc.branch = [
  20 30 0.01  0.10 0 250 250 250 0.00 0.0 1 -30 30;
  30 10 0.01  0.20 0 250 250 250 0.98 3.0 1 -30 30;
  10 40 0.01  0.05 0 250 250 250 0.00 0.0 1 -30 30;
  20 40 0.01  0.40 0 250 250 250 0.00 0.0 1 -30 30;
  40 50 0.01  0.10 0 250 250 250 0.00 0.0 1 -30 30;
  50 40 0.01  0.30 0 250 250 250 0.00 0.0 1 -30 30;
  20 10 0.01  0.05 0 250 250 250 0.00 0.0 0 -30 30;
];
"""


@pytest.fixture(scope="module")
def line():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("one_line_flow")


def random_network(line, kind: str, seed: int = 0, n: int = 30) -> dict:
    """A meshed network with random injections, given in the form that ``network`` returns.

    'star point' adds a transformer whose star point has a negative reactance towards its third winding.
    'series capacitor' adds a line whose reactance is overcompensated, which leaves a negative eigenvalue.
    """
    rng = np.random.default_rng(seed)
    i, j = np.r_[1:n], np.array([rng.integers(k) for k in range(1, n)])
    more = rng.integers(n, size=(2, n))
    i, j = np.r_[i, more[0][more[0] != more[1]]], np.r_[j, more[1][more[0] != more[1]]]
    x = rng.uniform(0.02, 0.3, i.size)
    if kind == "star point":
        i, j, x, n = np.r_[i, n, n, n], np.r_[j, 3, 7, 11], np.r_[x, 0.1, 0.12, -0.005], n + 1
    if kind == "series capacitor":
        i, j, x = np.r_[i, 2], np.r_[j, 9], np.r_[x, -0.4 / np.count_nonzero((i == 2) | (j == 2))]
    p = rng.standard_normal(n)
    p -= p.mean()
    C = np.zeros((i.size, n))
    C[np.arange(i.size), i], C[np.arange(i.size), j] = 1.0, -1.0
    L = C.T @ np.diag(1.0 / x) @ C
    return {"A": sp.csr_matrix(L[1:, 1:]), "p": p, "i": i, "j": j, "y": 1.0 / x, "shift": np.zeros(i.size),
            "ends": [f"{a}-{b}" for a, b in zip(i, j)], "negative": int((x < 0).sum()), "C": C, "L": L}


def test_the_lines_and_flows_are_those_of_the_dc_power_flow(line, tmp_path):
    path = tmp_path / "pglib_opf_case5_k.m"
    path.write_text(CASE)
    s = line.network(path)
    q = line.scaled(s)
    r = line.readouts(s, q)
    case = pf.load_matpower(path)
    case.gen[:, 1] *= 225.0 / 80.0  # loads of 220 MW and 5 MW of shunts against 80 MW
    angle = np.deg2rad(pf.dc_power_flow(case).va)
    expected = (angle[1] - angle[2]) / 0.1, (angle[2] - angle[0] - np.deg2rad(3.0)) / (0.2 * 0.98)
    assert s["ends"] == ["20-30", "30-10", "10-40", "20-40", "40-50", "50-40"]
    assert r["line"].tolist() == [0, 1, 2, 3]  # the two parallel lines to bus 50 carry its load
    assert np.allclose(r["flow"][:2], expected, atol=1e-12)
    assert np.isclose(r["flow"][0] + r["flow"][3], 0.5 * 225.0 / 80.0 - 0.1)  # all that leaves the reference
    assert np.allclose(np.linalg.solve(s["A"].toarray(), s["p"][1:]), angle[[2, 0, 3, 4]], atol=1e-12)


def test_a_line_is_in_a_loop_if_the_network_holds_together_without_it(line):
    rng = np.random.default_rng(3)
    found = set()
    for _ in range(40):
        n = int(rng.integers(4, 14))
        i, j = np.r_[1:n], np.array([rng.integers(k) for k in range(1, n)])
        extra = rng.integers(n, size=(2, 4))
        i, j = np.r_[i, extra[0]], np.r_[j, extra[1]]
        i, j = i[i != j], j[i != j]
        expected = []
        for a, b in zip(i, j):
            left = (np.minimum(i, j) != min(a, b)) | (np.maximum(i, j) != max(a, b))
            graph = sp.coo_matrix((np.ones(left.sum()), (i[left], j[left])), (n, n))
            expected.append(connected_components(graph, directed=False)[0] == 1)
        assert line.in_loops(n, i, j).tolist() == expected
        found |= set(expected)
    assert found == {True, False}
    with pytest.raises(ValueError, match="not connected"):
        line.in_loops(4, np.array([0, 2]), np.array([1, 3]))


@pytest.mark.parametrize("kind", ["meshed", "star point", "series capacitor"])
def test_the_read_outs_against_dense_algebra(line, kind):
    s = random_network(line, kind)
    q = line.scaled(s)
    r = line.readouts(s, q)
    L, p = s["L"], s["p"]
    kept, out = np.flatnonzero(np.diag(L) > 0.0), np.flatnonzero(np.diag(L) <= 0.0)
    assert (out.size > 0) == (kind == "star point")
    assert q["kept"].nonzero()[0].tolist() == kept.tolist()
    assert not np.isin(np.r_[s["i"][r["line"]], s["j"][r["line"]]], out).any()
    factor = L[np.ix_(kept, out)] @ np.linalg.inv(L[np.ix_(out, out)])
    L, p = L[np.ix_(kept, kept)] - factor @ L[np.ix_(out, kept)], p[kept] - factor @ p[out]
    root = np.sqrt(np.diag(L))
    values, V = np.linalg.eigh(L / np.outer(root, root))
    zero = np.argmin(np.abs(values))
    values, V = np.delete(values, zero), np.delete(V, zero, axis=1)
    assert (values < 0).sum() == q["values"].size == (kind == "series capacitor")
    theta = np.linalg.pinv(s["L"], 1e-10) @ s["p"]
    load = V.T @ (p / root)  # everything in the eigenbasis from here on
    line_vectors = V.T @ ((s["C"][:, kept] * s["y"][:, None])[r["line"]] / root).T
    lengths = [norm(line_vectors, axis=0) * norm(load / values),
               norm(line_vectors / values[:, None], axis=0) * norm(load),
               norm(line_vectors / np.sqrt(np.abs(values))[:, None], axis=0) * norm(load / np.sqrt(np.abs(values)))]
    assert np.allclose(r["flow"], (s["y"] * (s["C"] @ theta))[r["line"]], atol=1e-10)
    assert np.allclose(r["length"], lengths, rtol=1e-8)
    assert (np.abs(r["value"]) <= r["length"] * (1 + 1e-12)).all()
    size = np.abs(values)
    assert math.isclose(r["worst"], math.sqrt(size.max() / size.min()), rel_tol=1e-6)
    walk = norm(load / values) / norm(load / np.sqrt(size))
    assert math.isclose(r["walk"], walk, rel_tol=1e-6)
    assert 1.0 / math.sqrt(size.max()) <= r["walk"] <= 1.0 / math.sqrt(size.min())


def test_the_flow_state_solves_the_system_of_the_weighted_incidence_matrix(line):
    s = random_network(line, "meshed", seed=5)
    r = line.readouts(s, line.scaled(s))
    root = np.sqrt(np.diag(s["L"]))
    B = np.sqrt(s["y"])[:, None] * s["C"] / root
    flows = s["y"] * (s["C"] @ np.linalg.pinv(s["L"], 1e-10) @ s["p"])
    state = flows / np.sqrt(s["y"])  # flow times the square root of the reactance
    assert np.allclose(B.T @ state, s["p"] / root)
    assert np.allclose(np.linalg.pinv(B.T, 1e-10) @ (s["p"] / root), state)
    singular = np.linalg.svd(B, compute_uv=False)
    singular = singular[singular > 1e-10]
    assert math.isclose(r["worst"], singular.max() / singular.min(), rel_tol=1e-6)
    # its share on a line, measured along the line's own state, is the amplitude that is counted
    own = (B @ np.linalg.pinv(B, 1e-10))[r["line"]]
    amplitude = np.abs(own @ state) / norm(own, axis=1) / norm(state)
    assert np.allclose(np.abs(r["value"]) / r["length"][2], amplitude, rtol=1e-8)


def test_the_known_count_is_enough_for_simulated_amplitude_estimation(line):
    s = random_network(line, "meshed", seed=2)
    r = line.readouts(s, line.scaled(s))
    c = line.counts(r)
    best = int(np.argmin(c["uses"][2]))
    a = c["amplitude"][2, best]
    grover = 2.0 * math.pi * c["uses"][2, best]  # each step of the estimation uses the state twice
    qubits = math.ceil(math.log2(grover))
    runs = np.sqrt(qae.qae_run(qubits, a**2, runs=20_000, rng=np.random.default_rng(0)))
    error = line.ERROR * 2**-(qubits - math.log2(grover))  # the register is a power of two, so the error is smaller
    assert np.mean(np.abs(runs - a) <= 1.01 * error * a) >= 8.0 / math.pi**2
    wanted = line.ERROR * a
    queries = 2.0 * grover * r["worst"] * math.log(2.0 * math.sqrt(2.0) / wanted)
    assert math.isclose(c["known"][best], queries, rel_tol=1e-9)


def test_counts_for_plain_amplitudes(line):
    r = {"value": np.array([1.0, 0.5, 0.1]), "flow": np.array([1.0, 0.5, 0.0]), "walk": 3.0, "worst": 10.0,
         "length": np.array([[4.0, 4.0, 4.0], [2.0, 8.0, 8.0], [math.sqrt(2.0), 2.0, 2.0]])}
    c = line.counts(r)
    assert np.allclose(c["uses"][:, 0], [50.0 * math.sqrt(1 - 1 / 16) * 4, 50.0 * math.sqrt(3 / 4) * 2, 50.0])
    assert np.isinf(c["limit"][2])
    assert c["readout"][:2].tolist() == [2, 2]
    assert math.isclose(c["scaling"][0], 150.0) and math.isclose(c["limit"][0], 50.0)
    other = line.any_number(r)
    assert math.isclose(other["known"], c["known"][0]) and math.isclose(other["scaling"], 150.0)
    assert other["limit"] == 50.0
    assert np.allclose(line.counts(r, 0.1)["limit"][:2], c["limit"][:2] / 10)


def test_one_network_from_file_to_row(line, tmp_path):
    path = tmp_path / "pglib_opf_case5_k.m"
    path.write_text(CASE)
    h = line.one("case5_k", "Poland", path)["head"]
    assert (h["buses"], h["lines"], h["lines_counted"]) == (5, 6, 4)
    assert h["stored_row_s"] == 1e-8 and math.isclose(h["lookup_s"], math.log2(6) * 1e-6)
    for key in line.COUNTS:
        assert math.isclose(h[f"{key}_query_s"], h["sparse_lu_s"] / h[f"{key}_queries"])
        assert h[f"{key}_queries"] <= h[f"{key}_median_queries"]
    assert h["limit_queries"] <= h["scaling_queries"] <= h["known_queries"]
    table = line.verdicts([h, h | {"known_query_s": 2e-6}], {"case5_k": 3e-6 * h["known_queries"]})
    assert [r["at_least_one_cycle"] for r in table if r["count"] == "known"] == [1, 0, 0, 0, 1, 2]
    assert [r["at_least_one_lookup"] for r in table if r["count"] == "known"] == [0, 0, 0, 0, 1, 2]
    assert len(line.verdicts([h], {})) == 13
    gain = h["known_query_any_error_s"] / h["known_query_s"]
    assert 100.0 < gain < 1000.0  # 100 times fewer uses and a smaller logarithm


def test_the_archive_follows_from_its_counts(line):
    archive = ROOT / "benchmarks" / "one_line_flow"
    rows = line.study.read(archive / "networks.csv")
    hybrid = {r["system"]: r for r in line.study.read(ROOT / "benchmarks" / "krylov" / "pglib_networks.csv")}
    assert len(rows) == 44
    for r in rows:
        assert r["buses"] == hybrid[r["system"]]["unknowns"] + 1 and r["source"] == hybrid[r["system"]]["source"]
        assert math.isclose(r["sparse_lu_in_products"], hybrid[r["system"]]["sparse_lu_in_products"], rel_tol=1e-5)
        assert math.isclose(r["scaling_queries"], r["flow_uses"] * r["walk_steps"], rel_tol=1e-5)
        assert math.isclose(r["flow_uses"], 50.0 * math.sqrt(r["flow_amplitude"] ** -2 - 1.0), rel_tol=1e-2)
        assert r["limit_queries"] <= r["flow_uses"] and r["walk_steps"] < r["worst_steps"]
        for key in line.COUNTS:
            assert math.isclose(r[f"{key}_query_s"], r["sparse_lu_s"] / r[f"{key}_queries"], rel_tol=1e-5)
            assert math.isclose(r[f"{key}_query_again_s"], r["stored_row_s"] / r[f"{key}_queries"], rel_tol=1e-5)
    measured = {r["system"]: r["klu_s"] for r in line.study.read(archive / "lu_times.csv")}
    assert line.study.short(line.verdicts(rows, measured)) == line.study.read(archive / "verdicts.csv")
    for new, old in zip(line.fits(rows), line.study.read(archive / "fit.csv"), strict=True):
        assert new["quantity"] == old["quantity"] and new["points"] == old["points"]
        assert np.allclose([new[k] for k in ("slope", "low", "high")], [old[k] for k in ("slope", "low", "high")], atol=1e-5)
    answer = {(r["question"], r["count"]): r["at_least_one_cycle"] for r in line.study.read(archive / "verdicts.csv")}
    new_network = [answer["one line, new network", key] for key in line.COUNTS]
    assert new_network == [0, 0, 24] and answer["same line, new injections", "limit"] == 0
