"""The test of the copy count on PGLib's networks, examples/hhl_krylov_pglib.py, against plain references."""

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.linalg import norm

from qtransient import powerflow as pf

ROOT = Path(__file__).resolve().parents[1]
CASE = """function mpc = small
mpc.version = '2';
mpc.baseMVA = 100.0;
mpc.bus = [
  1 3 10.0 0 0.0 0 1 1.0 0.0 230 1 1.1 0.9;
  2 2 60.0 0 0.0 0 1 1.0 0.0 230 1 1.1 0.9;
  3 1 90.0 0 5.0 0 1 1.0 0.0 230 1 1.1 0.9;
  4 1 35.0 0 0.0 0 1 1.0 0.0 230 1 1.1 0.9;
];
mpc.gen = [
  1 50.0 0 100 -100 1.0 100 1 100 0;
  2 30.0 0 100 -100 1.0 100 1 100 0;
  2 99.0 0 100 -100 1.0 100 0 100 0;
];
mpc.branch = [
  1 2 0.01  0.10 0 250 250 250 0.00 0.0 1 -30 30;
  2 3 0.01  0.20 0 250 250 250 0.98 3.0 1 -30 30;
  3 4 0.01  0.05 0 250 250 250 0.00 0.0 1 -30 30;
  1 4 0.01 -0.40 0 250 250 250 0.00 0.0 1 -30 30;
  1 3 0.01  0.00 0 250 250 250 0.00 0.0 0 -30 30;
];
"""


@pytest.fixture(scope="module")
def pglib():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        yield importlib.import_module("hhl_krylov_pglib")


@pytest.fixture(scope="module")
def small(pglib):
    return pglib.prepare("grid 9x9", *pglib.grid(9)[:2])


def test_the_system_is_the_dc_power_flow_at_balanced_generation(pglib, tmp_path):
    path = tmp_path / "pglib_opf_case4_k.m"
    path.write_text(CASE)
    A, b, negative = pglib.network(path)
    case = pf.load_matpower(path)
    case.gen[:, 1] *= 200.0 / 80.0  # loads of 195 MW and 5 MW of shunts against 80 MW in service
    angles = np.deg2rad(pf.dc_power_flow(case).va)
    assert negative == 1
    assert np.allclose(sp.linalg.spsolve(A.tocsc(), b), angles[1:], atol=1e-12)
    path.write_text(CASE.replace("0.05 0 250", "0.00 0 250"))
    with pytest.raises(ValueError, match="no reactance"):
        pglib.network(path)


def test_cases_and_their_sources(pglib, tmp_path):
    for name in ("9241_pegase", "2383wp_k", "118_ieee", "1888_rte", "10000_goc", "2853_sdet"):
        (tmp_path / f"pglib_opf_case{name}.m").touch()
    found = [(path.stem, pglib.source(path)) for path in pglib.cases(tmp_path)]
    assert found == [("pglib_opf_case1888_rte", "France"), ("pglib_opf_case2383wp_k", "Poland"),
                     ("pglib_opf_case2853_sdet", "synthetic"), ("pglib_opf_case9241_pegase", "Europe"),
                     ("pglib_opf_case10000_goc", "synthetic")]


def test_reorthogonalized_minres_counts_like_gmres(pglib):
    rng = np.random.default_rng(1)
    Q = np.linalg.qr(rng.standard_normal((120, 120)))[0]
    A = Q * np.r_[np.geomspace(1e-3, 1.0, 110), -np.geomspace(1e2, 1e5, 10)] @ Q.T
    A, b = (A + A.T) / 2, rng.standard_normal(120)
    count = pglib.study.gmres_products(A, b)
    goal, limit = 1e-8 * norm(b), np.array([2000])
    plain = pglib.study.minres_steps(A, b[:, None], limit, goal)[1][0]
    left, used = pglib.study.minres_steps(A, b[:, None], limit, goal, full=True)
    assert used[0] == count < plain
    assert norm(left) == pytest.approx(goal, rel=1.0) and norm(left) < 1.01 * goal


def test_the_readout_is_unbiased_with_the_stated_noise(pglib):
    x = np.array([0.7, -0.5, 0.1, 0.0, -0.2, 0.0, 0.3, -0.1])
    a = np.array([0.5, 0.6, 0.2, 0.1, 0.3, 0.1, 0.3, 0.1])
    x, a, rng = x / norm(x), a / norm(a), np.random.default_rng(1)
    for copies in (3, 50):
        z = np.array([pglib.readout(x, a, copies, rng) for _ in range(40_000)])
        noise = ((x / a) ** 2 + 1.0) / (2 * copies) - x**2 / copies
        assert np.allclose(np.var(z, axis=0), noise, rtol=0.06)
        assert (np.abs(z.mean(axis=0) - x) < 4 * np.sqrt(noise / 40_000)).all()
    even = np.full(8, math.sqrt(1 / 8))
    same = pglib.study.interference_readout(x[:, None], np.array([50]), np.random.default_rng(2))[:, 0]
    assert np.allclose(pglib.readout(x, even, 50, np.random.default_rng(2)), same)


@pytest.mark.parametrize("reference", ["uniform", "learned"])
def test_the_hybrid_is_the_solve_written_out(pglib, small, reference):
    A, b, n, copies, per_cycle = small["A"].toarray(), small["b"], small["n"], 2000, 3
    products, calls, done = pglib.solve(small, reference, per_cycle, copies, np.random.default_rng(4), 40)
    x, rng, shapes, spent, count = np.zeros(n), np.random.default_rng(4), [], 0, 0
    while True:
        r = b - A @ x
        exact = np.linalg.solve(A, r)
        learned = 0.5 / n + 0.5 * np.mean(shapes, axis=0) if shapes and reference == "learned" else np.full(n, 1 / n)
        better = x + norm(exact) * pglib.readout(exact / norm(exact), np.sqrt(learned), copies, rng)
        count, spent = count + 1, spent + 1
        r, V, y = b - A @ better, [], np.zeros(0)
        for _ in range(per_cycle):  # the smallest residual over a growing Krylov space
            v = r.copy() if not V else A @ V[-1]
            for q in V * 2:
                v = v - (q @ v) * q
            V.append(v / norm(v))
            spent += 1
            y = np.linalg.lstsq(A @ np.array(V).T, r, rcond=None)[0]
            if norm(r - A @ np.array(V).T @ y) <= 1e-8 * norm(b):
                break
        better = better + np.array(V).T @ y
        shapes.append((better - x) ** 2 / norm(better - x) ** 2)
        x = better
        if norm(b - A @ x) <= 1e-8 * norm(b):
            break
    assert done and (products, calls) == (spent, count)


def test_a_solve_stops_at_its_limit(pglib, small):
    products, calls, done = pglib.solve(small, "uniform", 3, 50, np.random.default_rng(0), 10)
    assert (products, done) == (10, False) and calls == 3
    r = pglib.measure(small, "uniform", 3, 50, 10, 0)
    assert not r["meets_target"] and r["solves"] == 2  # two misses in ten are too many
    r = pglib.measure(small, "learned", 3, 10**5, 10, 0)
    assert r["meets_target"] and r["solves"] == 10 and r["products"] <= small["gmres"] // 2


def test_the_smallest_number_of_copies_is_found_from_any_guess(pglib, small, monkeypatch):
    def fake(s, reference, k, copies, seeds, kind):
        return {"copies": copies, "meets_target": copies >= 700}

    monkeypatch.setattr(pglib, "measure", fake)
    for guess in (1.0, 500.0, 699.0, 750.0, 3e4, 1e12):
        tried, best = pglib.least_copies(small, "uniform", 3, guess)
        assert best["copies"] == 750 and 562 in [r["copies"] for r in tried]  # 10^(23/8) and 10^(22/8)
    monkeypatch.setattr(pglib, "measure", lambda *a: {"copies": a[3], "meets_target": False})
    assert pglib.least_copies(small, "uniform", 3, 100.0)[1] is None


def test_the_estimate_is_close_on_a_grid(pglib, small):
    modes: dict = {}
    for reference in pglib.REFERENCES:
        rows, best, expected = pglib.sweep(small, reference, modes)
        assert best["meets_target"] and best["solves"] == pglib.NEW_SEEDS and best["products"] <= small["gmres"] // 2
        assert best["copies"] == pytest.approx(expected, rel=0.5)
        assert all(1.0 <= m[f"price_{reference}"] < 1.3 for m in modes.values())  # slow modes of a grid are spread out
        assert len(rows) == len({(r["products_per_cycle"], r["copies_per_call"]) for r in rows})


def test_slow_modes_on_few_buses_raise_the_price_of_a_uniform_reference(pglib):
    d = np.r_[np.full(4, 1e-4), np.linspace(0.5, 1.0, 396)]  # four slow modes, each on one bus
    D = sp.dia_array((d, 0), (400, 400))
    s = {"n": 400, "A": D.tocsr(), "lu": sp.linalg.splu(D.tocsc())}
    modes = pglib.slow_modes(s, 12)
    assert modes["slow_modes"] == pytest.approx(4.0, rel=0.5)
    assert modes["price_uniform"] > 35 and modes["price_learned"] == pytest.approx(1.5, abs=0.02)


def test_eliminating_negative_diagonals_is_exact(pglib):
    rng = np.random.default_rng(3)
    lines = [(i, i + 1, 1.0) for i in range(19)] + [(0, 10, 1.0), (4, 15, 1.0), (7, 19, 1.0), (3, 3, 0.5)]
    A = np.zeros((20, 20))
    for i, j, y in [*lines, (5, 12, -8.0), (8, 17, -5.0)]:  # two branches with a negative reactance
        for p, q, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)) if i != j else ((i, i, 1),):
            A[p, q] += sign * y
    b, A = rng.standard_normal(20), sp.csr_array(A)
    keep = A.diagonal() > 0
    small, c = pglib.eliminate(A, b)
    assert pglib.negative_eigenvalues(A) == (np.linalg.eigvalsh(A.toarray()) < 0).sum() == 2
    assert pglib.negative_eigenvalues(small) == (np.linalg.eigvalsh(small.toarray()) < 0).sum() == 0
    x = sp.linalg.spsolve(A.tocsc(), b)
    assert (~keep).sum() == 4 and np.allclose(sp.linalg.spsolve(small.tocsc(), c), x[keep])


def test_the_fit(pglib):
    rng, rows = np.random.default_rng(0), []
    for i, n in enumerate(np.geomspace(1500, 60_000, 24)):
        kind = ("synthetic", "Europe")[i % 2]
        level = 4.0 if kind == "synthetic" else 3.7
        y = level + 0.3 * math.log10(n) + 0.02 * rng.standard_normal()
        rows.append({"source": kind, "unknowns": n, "uniform_copies": 10**y,
                     "learned_copies": 10 ** (y - 0.3 * math.log10(n))})
    rows += [dict(rows[1], unknowns=rows[1]["unknowns"] * f) for f in (1.01, 1.04)]  # snapshots of one grid
    rows.append(dict(rows[1], source="grid"))
    assert len(pglib.points(rows, "uniform_copies")) == 24
    keys = ("uniform_copies", "learned_copies")
    table = {(r["quantity"], r["points"]): r for r in pglib.fits(rows, "as given", keys)}
    r = table["uniform_copies", "all"]
    assert r["low"] < 0.3 < r["high"] and r["slope"] == pytest.approx(0.3, abs=0.03) and r["verdict"] == "grows"
    assert table["learned_copies", "all"]["verdict"] == "holds"
    assert [table["uniform_copies", group]["count"] for group in ("real", "synthetic")] == [12, 12]
    assert [pglib.verdict(*ends) for ends in ((0.1, 0.9), (-0.1, 0.4), (-0.1, 0.6))] == ["grows", "holds", "undecided"]


def test_the_archive_agrees_with_the_code(pglib):
    archive = ROOT / "benchmarks" / "krylov"
    kept = pglib.study.read(archive / "pglib_fit.csv")
    for old, new in zip(kept, pglib.summary(archive)):
        assert [old[k] for k in ("networks", "quantity", "points", "count", "verdict")] == [
            new[k] for k in ("networks", "quantity", "points", "count", "verdict")]
        assert old["slope"] == pytest.approx(new["slope"], abs=1e-4)
    rows = {r["system"]: r for r in pglib.study.read(archive / "pglib_networks.csv")}
    assert len(rows) == 49
    again = pglib.one("grid 16x16", "grid", None, 16)["head"]
    for key in ("unknowns", "gmres_products", "learned_products_per_cycle"):
        assert again[key] == rows["grid 16x16"][key]
    assert again["learned_copies"] == pytest.approx(rows["grid 16x16"]["learned_copies"], rel=0.35)
