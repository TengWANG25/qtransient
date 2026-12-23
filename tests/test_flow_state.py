"""The queries for the state of the line flows, examples/flow_state.py, against dense algebra."""

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
from numpy.linalg import norm
from test_one_line_flow import CASE, random_network

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def flow():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("flow_state")


def prepared(flow, kind: str, seed: int = 0) -> tuple:
    """A random network, its elements, its spectrum, the scaled injections and the state of the flows."""
    s = random_network(flow.line_study, kind, seed)
    e, q = flow.elements(s), flow.line_study.scaled(s)
    theta = flow.line_study.angles(q, e["p"][:, None])[:, 0]
    return s, e, q, e["p"] / e["root"], e["M"] @ (e["root"] * theta)


def test_one_query_applies_the_scaled_incidence_matrix(flow):
    s, e, *_ = prepared(flow, "meshed")
    U, V, lines = e["U"].toarray(), e["V"].toarray(), s["y"].size
    assert np.allclose(e["M"].toarray(), np.sqrt(s["y"])[:, None] * s["C"] / np.sqrt(np.diag(s["L"])))
    assert np.allclose(U.T @ U, np.eye(U.shape[1])) and np.allclose(V.T @ V, 2.0 * np.eye(lines))
    assert ((U != 0.0).sum(axis=1) == 1).all()  # every end of a line belongs to one bus
    assert np.array_equal(V, np.r_[np.eye(lines), -np.eye(lines)])  # nothing of the network but its size


@pytest.mark.parametrize("kind", ["meshed", "star point"])
def test_the_flows_are_the_minimum_norm_solution(flow, kind):
    s, e, q, b, g = prepared(flow, kind)
    M, line = e["M"].toarray(), e["line"]
    assert e["covered"] and e["groups"] == (kind == "star point")
    assert np.allclose(M.T @ M, q["S"].toarray())
    assert np.allclose(np.linalg.pinv(M.T, 1e-10) @ b, g)
    flows = s["y"] * (s["C"] @ np.linalg.pinv(s["L"], 1e-10) @ s["p"])
    assert np.allclose(g[:line.size], flows[line] / np.sqrt(s["y"][line]))  # flow times the root of the reactance
    sizes = np.linalg.svd(M, compute_uv=False)
    sizes = sizes[sizes > 1e-8]
    assert math.isclose(sizes.min(), math.sqrt(q["low"]), rel_tol=1e-6)
    assert math.isclose(sizes.max(), math.sqrt(q["high"]), rel_tol=1e-6)
    U = e["U"].toarray()
    assert np.allclose(U.T @ U, np.eye(U.shape[1]))
    assert math.isclose(norm(e["V"].toarray(), 2), e["norm"], rel_tol=1e-12) and e["norm"] >= math.sqrt(2.0)


def test_an_element_with_a_negative_eigenvalue_is_not_covered(flow):
    assert not flow.elements(random_network(flow.line_study, "series capacitor"))["covered"]
    s = random_network(flow.line_study, "star point")
    s["y"][-2] = -3.0  # a second winding with a negative reactance
    e = flow.elements(s)
    assert e["groups"] == 1 and not e["covered"]


@pytest.mark.parametrize("kind", ["meshed", "star point"])
def test_the_solver_against_dense_algebra(flow, kind):
    _, e, q, b, g = prepared(flow, kind, seed=1)
    r = flow.solve(e["M"], b, g, e["norm"], q["low"])
    gap = math.sqrt(q["low"]) / e["norm"]
    a = np.r_[b / norm(b), 1.0] / math.sqrt(2.0)
    G = np.zeros((b.size + 1, g.size + 1))
    G[:-1, :-1], G[-1, -1] = e["M"].toarray().T / e["norm"], norm(b) / (e["norm"] * norm(g))
    G -= np.outer(a, a @ G)
    _, sizes, Q = np.linalg.svd(G)
    sizes = np.r_[sizes, np.zeros(Q.shape[0] - sizes.size)]
    kernel, start = sizes < 1e-9, np.eye(g.size + 1)[-1]
    assert kernel.sum() > 1  # M' has a kernel of its own
    assert gap * (1.0 - 1e-9) <= sizes[~kernel].min() and sizes.max() <= 1.0 + 1e-12
    assert np.allclose(2.0 * Q[kernel].T @ (Q[kernel] @ start) - start, np.r_[g / norm(g), 0.0])

    degree, edge = r["uses_of_m"] // 2, (1.0 + gap**2) / (1.0 - gap**2)
    leak = 1.0 / math.cosh(degree * math.acosh(edge))

    def polynomial(x: np.ndarray) -> np.ndarray:
        value = np.emath.arccos(edge - 2.0 * x**2 / (1.0 - gap**2))
        return (2.0 * leak * np.cos(degree * value).real - 1.0 + leak) / (1.0 + leak)

    assert np.abs(polynomial(np.linspace(0.0, 1.0, 10_001))).max() <= 1.0 + 1e-12  # or no circuit could apply it
    z = (Q.T @ (polynomial(sizes) * (Q @ start)))[:-1]
    assert math.isclose(r["trace_distance"], math.sqrt(1.0 - (z @ g / norm(g)) ** 2 / (z @ z)), rel_tol=1e-6)
    assert math.isclose(r["failure_probability"], 1.0 - z @ z, rel_tol=1e-6)
    assert r["uses_of_m"] == flow.uses_of_m(1.0 / gap) and r["trace_distance"] <= flow.ERROR
    assert 0.8 * r["uses_of_m"] < r["fewest_uses"] <= r["uses_of_m"]


def test_one_network_from_file_to_row(flow, tmp_path):
    path = tmp_path / "pglib_opf_case5_k.m"
    path.write_text(CASE)
    r, counted = flow.one("case5_k", path), flow.line_study.one("case5_k", "Poland", path)["head"]
    assert (r["buses"], r["covered"], r["elements_eliminated"]) == (5, 1, 0)
    assert math.isclose(r["largest_eigenvalue"] / r["smallest_eigenvalue"], counted["kappa"], rel_tol=1e-6)
    assert r["trace_distance"] <= flow.ERROR and r["line_queries"] > counted["known_queries"]
    assert math.isclose(r["line_query_s"], counted["sparse_lu_s"] / r["line_queries"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(flow, "TINY", 0.0)
        with pytest.raises(RuntimeError, match="does not hold"):
            flow.one("case5_k", path)


def test_the_archive_supports_the_guide(flow, capsys):
    archive = ROOT / "benchmarks" / "one_line_flow"
    rows = flow.study.read(archive / "flow_state.csv")
    counted = {r["system"]: r for r in flow.study.read(archive / "networks.csv")}
    assert [r["system"] for r in rows] == list(counted) and len(rows) == 44
    good = [r for r in rows if r["covered"]]
    assert len(good) == 41 and sum(r["elements_eliminated"] == 0 for r in good) == 29
    for r in rows:
        c = counted[r["system"]]
        assert r["negative_reactances"] == c["negative_reactances"]
        assert bool(r["covered"]) == (c["negative_eigenvalues"] == 0)
        assert r["covered"] or c["known_query_s"] < 1e-6 / 46_000
    for r in good:
        c = counted[r["system"]]
        assert math.isclose(r["largest_eigenvalue"] / r["smallest_eigenvalue"], c["kappa"], rel_tol=1e-4)
        assert abs(r["uses_of_m"] - flow.uses_of_m(r["norm_of_v"] / math.sqrt(r["smallest_eigenvalue"]))) <= 2
        assert r["trace_distance"] < 0.00076 and r["failure_probability"] < 0.002
        assert 0.93 < r["fewest_uses"] / r["uses_of_m"] < 0.97
        assert math.isclose(r["line_query_s"], c["sparse_lu_s"] / r["line_queries"], rel_tol=1e-4)
        assert r["line_queries"] > c["known_queries"]
        # one use of the known count, for its own error, takes fewer queries than the proof gives
        proven = flow.uses_of_m(r["norm_of_v"] / math.sqrt(r["smallest_eigenvalue"]), 0.01 * c["flow_amplitude"])
        each = c["known_queries"] / (flow.line_study.CANONICAL * c["flow_uses"])
        assert each < proven * (2 if r["elements_eliminated"] else 1)
    flow.show(rows)
    printed = capsys.readouterr().out
    assert "covered: 41 of 44" in printed and "at least 587 times as long as sparse LU" in printed
    assert "sqrt(2) becomes at most 1.601" in printed
    assert "29 networks without negative reactances: 1.0001 to 1.0040 times" in printed
    guide = " ".join((ROOT / "docs" / "one_line_flow.md").read_text(encoding="utf-8").split())
    for text in ("at least 587 times as long as sparse LU", "\u221a2 in step 4 becomes at most 1.601",
                 "more than 46,000 times as long as sparse LU"):
        assert text in guide
