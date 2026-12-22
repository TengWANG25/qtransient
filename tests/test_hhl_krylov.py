"""The hybrid of HHL and MINRES in examples/hhl_krylov.py against plain references."""

import inspect
import runpy
from pathlib import Path

import numpy as np
import pytest
from numpy.linalg import norm
from scipy.sparse.linalg import minres

ROOT = Path(__file__).resolve().parents[1]
RTOL = "rtol" if "rtol" in inspect.signature(minres).parameters else "tol"  # SciPy renamed it in 1.12


@pytest.fixture(scope="module")
def study():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        module = runpy.run_path(str(ROOT / "examples" / "hhl_krylov.py"))
    module["GRIDS"]["grid 5x5"] = 5
    return module


@pytest.fixture(scope="module")
def grid(study):
    return study["system"]("grid 5x5")


def indefinite(study) -> dict:
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.standard_normal((20, 20)))[0]
    A = Q * (np.linspace(1.0, 60.0, 20) * np.where(np.arange(20) % 2, 1.0, -1.0)) @ Q.T
    return study["prepare"]((A + A.T) / 2, rng.standard_normal(20)) | {"name": "indefinite", "part": "networks", "draw": 0}


def test_the_readout_is_unbiased_for_any_number_of_copies(study):
    x = np.array([0.7, -0.5, 0.1, 0.0, -0.2, 0.0, 0.3, -0.1])
    x /= norm(x)
    for copies in (1, 3, 50):
        z = study["interference_readout"](np.tile(x[:, None], 40_000), np.full(40_000, copies), np.random.default_rng(1))
        error = (x.size - 1) / copies  # its mean squared error in total
        assert np.mean(np.sum((z - x[:, None]) ** 2, axis=0)) == pytest.approx(error, rel=0.05)
        assert norm(z.mean(axis=1) - x) < 3 * np.sqrt(error / 40_000)


@pytest.mark.parametrize("which", ["grid", "indefinite"])
def test_the_gmres_count_is_the_smallest_krylov_space_that_holds_a_solution(study, grid, which):
    s = grid if which == "grid" else indefinite(study)
    A, b = s["A"].toarray(), s["b"]
    basis = [b]
    while True:  # least squares over b, A b, A^2 b, ..., orthonormalized
        Q = np.linalg.qr(np.array(basis).T)[0]
        r = b - A @ Q @ np.linalg.lstsq(A @ Q, b, rcond=None)[0]
        if norm(r) <= 1e-8 * norm(b):
            break
        basis = [*Q.T, A @ Q[:, -1]]
    assert s["classical"] == len(basis)


@pytest.mark.parametrize("which", ["grid", "indefinite"])
def test_minres_steps_give_the_residuals_of_scipy(study, grid, which):
    s = grid if which == "grid" else indefinite(study)
    b = s["b"]
    for k in (1, 2, 5, 9):
        r, used = study["minres_steps"](s["A"], np.column_stack([b, 3 * b]), np.array([k, k + 1]), 1e-14)
        x = minres(s["A"], b, maxiter=k, **{RTOL: 0.0})[0]
        assert np.allclose(r[:, 0], b - s["A"] @ x, atol=1e-9 * norm(b))
        assert list(used) == [k, k + 1] and norm(r[:, 1]) <= 3 * norm(r[:, 0]) * (1 + 1e-12)


def written_out(study, s, solver, before, per_cycle, runs, rng):
    """One hybrid solve with x in hand and every residual computed as b - A x."""
    A, b, goal, limit = s["A"], s["b"], 1e-8 * norm(s["b"]), s["classical"]
    x, products, calls = np.zeros_like(b), 0, 0

    def smooth(x, k):
        used = 0
        r = b - A @ x
        for used in range(1, k + 1):
            better = x + minres(A, r, maxiter=used, **{RTOL: 0.0})[0]
            if norm(b - A @ better) <= goal:
                return better, used
        return (better, used) if used else (x, 0)

    x, products = smooth(x, before)
    while norm(b - A @ x) > goal and products < limit and calls < 10 * limit:
        state, length, p = solver(s, (b - A @ x)[:, None])
        copies = rng.binomial(runs, p)
        z = study["interference_readout"](state, copies, rng)[:, 0]
        calls += 1
        if copies[0] > 0:
            x, products = x + length[0] * z, products + 1
        left = limit - products
        x, used = smooth(x, left if per_cycle is None else min(per_cycle, left))
        products += used
    residual = norm(b - A @ x)
    return (products if residual <= goal else limit), calls, residual


@pytest.mark.parametrize("before, per_cycle", [(0, 0), (0, 2), (4, 4), (4, None)])
@pytest.mark.parametrize("which", ["ideal_hhl", "never_fails"])
def test_the_hybrid_is_the_solve_written_out(study, grid, before, per_cycle, which):
    for runs in (300, 30_000, 3_000_000):
        for limit in (6, 11):  # later on, rounding errors reach the sampled counts
            s = grid | {"classical": limit}
            fast = study["solve"](s, study[which], before, per_cycle, runs, 1, np.random.default_rng(runs))
            products, calls, residual = written_out(study, s, study[which], before, per_cycle, runs,
                                                    np.random.default_rng(runs))
            assert (fast["products"][0], fast["calls"][0]) == (products, calls)
            assert fast["residual"][0] == pytest.approx(residual, rel=1e-6)
        fast = study["solve"](grid, study[which], before, per_cycle, runs, 1, np.random.default_rng(runs))
        if fast["converged"][0]:
            products, _, residual = written_out(study, grid, study[which], before, per_cycle, runs,
                                                np.random.default_rng(runs))
            assert residual <= 1e-8 * norm(grid["b"]) and abs(fast["products"][0] - products) <= 2


def test_an_indefinite_matrix(study):
    s = indefinite(study)
    r = study["measure"](s, "never fails", study["never_fails"], (0, 2), 10**6, 10, 0)
    assert r["converged"] == 1.0 and r["products"] < s["classical"]


def test_more_runs_per_call_save_products_and_cost_more(study, grid):
    rows = [study["measure"](grid, "HHL", study["ideal_hhl"], (0, 0), runs, 10, 0) for runs in (10**5, 10**7, 10**9)]
    products = [r["products"] for r in rows]
    assert products == sorted(products, reverse=True) and products[-1] < grid["classical"] / 3
    worth = [study["price"](grid, r)["break_even_run_s"] for r in rows]
    assert worth[-1] < worth[1] < 1e-9


def test_calls_without_a_copy_cost_runs_but_no_product(study, grid):
    def broken(s, R):
        X, length, _ = study["ideal_hhl"](s, R)
        return X, length, np.zeros(length.size)

    o = study["solve"](grid, broken, 0, 1, 7, 2, np.random.default_rng(0))
    assert not o["converged"].any() and (o["products"] == grid["classical"]).all() and (o["copies"] == 0).all()


def test_the_archive_agrees_with_the_code(study):
    pytest.importorskip("pypower")
    archive = ROOT / "benchmarks" / "krylov"
    networks = {r["system"]: r for r in study["read"](archive / "krylov_networks.csv")}
    chosen = {(r["system"], r["solver"], r["target"]): r for r in study["read"](archive / "krylov_targets.csv")}
    for name in ("9-bus", "IEEE 14"):
        s, kept = study["system"](name), networks[name]
        assert s["classical"] == kept["classical_products"]
        assert s["direct_s"] == pytest.approx(kept["direct_solve_s"], rel=0.1)  # SciPy's ordering may change
        r = chosen[name, "never fails", 0.75]
        again = study["measure"](s, "never fails", study["never_fails"], (int(r["products_before"]),
                                 int(r["products_per_cycle"])), int(r["runs_per_call"]), 20, 1)
        assert again["products"] == pytest.approx(r["products"], rel=0.05)
    assert not any(r["hhl_helps"] == "True" or r["never_fails_helps"] == "True" for r in networks.values())


def test_the_package_solver_gives_the_same_state_length_and_success_rate(study):
    pytest.importorskip("pypower")
    s = study["system"]("9-bus")
    solver, clock = study["package_hhl"]("9-bus")
    R = np.random.default_rng(2).standard_normal((s["n"], 3))
    X, length, p = solver(s, R)
    exact, exact_length, exact_p = study["ideal_hhl"](s, R)
    assert clock == 6
    assert np.allclose(np.sum(X * exact, axis=0), 1.0, atol=5e-3)
    assert np.allclose(length, exact_length, rtol=0.1)  # the finite clock register biases the success rate
    assert (p < exact_p * 1.1).all()
