"""The hybrid HHL and Krylov solver of examples/hhl_krylov.py against plain references."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from qtransient.linsolve.readout import tomography_rows

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def study():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "examples"))
        module = runpy.run_path(str(ROOT / "examples" / "hhl_krylov.py"))
    module["SIZES"]["random 5x5"] = 5
    return module


def written_out(s, uses_hhl, runs, rng, limit):
    """The same solve with the directions in a list and a least-squares fit at every step."""
    A, b, root = s["A"], s["b"], s["root"]
    Z, r, last, stalled = [], b, None, False
    for i in range(2 * limit):
        rhat = r / np.linalg.norm(r)
        if uses_hhl(i):
            x, p = s["hhl"](rhat[None])
            copies = rng.binomial(np.array([runs]), p)
            if copies[0] < 2:
                continue
            Z.append(tomography_rows(x, copies, rng)[0])
        else:
            Z.append(last if stalled else rhat)
        images = A @ np.array(Z).T
        fit = np.linalg.lstsq(images, b, rcond=None)[0]
        x = np.array(Z).T @ fit
        before, r = r, b - A @ x
        if uses_hhl(i):
            stalled = False
        else:
            last = np.linalg.qr(images)[0][:, -1]
            stalled = np.linalg.norm(r) > 0.9 * np.linalg.norm(before)
        if np.linalg.norm(root * r) <= 1e-8 * np.linalg.norm(root * b):
            return len(Z), x
    return limit, None


@pytest.mark.parametrize("scaled", [False, True])
def test_without_hhl_it_takes_the_products_of_gmres(study, scaled):
    s = study["system"]("random 5x5", scaled)
    s["root"] = np.ones(s["n"])  # GMRES measures the residual of the system it is given
    alone = study["solve"](s, study["never"], [0], None, 2 * s["n"])
    assert alone["converged"][0] and alone["hhl_runs"][0] == 0
    assert alone["products"][0] == study["scipy_gmres_products"](s["A"], s["b"])


@pytest.mark.parametrize("schedule", ["every direction", "once after 4", "every 2, HHL first", "every 4, products first"])
@pytest.mark.parametrize("scaled", [False, True])
def test_the_hybrid_solves_the_system_with_the_smallest_residual(study, schedule, scaled):
    s = study["system"]("random 5x5", scaled)
    uses_hhl = study["schedules"](s["classical"])[schedule]
    for runs in (300, 10_000, 1_000_000):
        fast = study["solve"](s, uses_hhl, [runs], np.random.default_rng(runs), s["classical"])
        products, x = written_out(s, uses_hhl, runs, np.random.default_rng(runs), s["classical"])
        assert fast["products"][0] == min(products, s["classical"])
        if fast["converged"][0]:
            assert products == fast["products"][0]
            unscaled = np.linalg.norm(s["root"] * (s["b"] - s["A"] @ x)) / np.linalg.norm(s["root"] * s["b"])
            assert unscaled <= 1e-8


def test_an_indefinite_matrix_whose_residual_stalls(study):
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.standard_normal((20, 20)))[0]
    lam = np.linspace(1.0, 60.0, 20) * np.where(np.arange(20) % 2, 1.0, -1.0)
    A = Q * lam @ Q.T
    s = study["prepare"]((A + A.T) / 2, rng.standard_normal(20)) | {"name": "indefinite", "scaled": False}
    alone = study["solve"](s, study["never"], [0], None, 40)
    assert alone["converged"][0] and alone["products"][0] == study["scipy_gmres_products"](s["A"], s["b"])
    first = study["schedules"](20)["every 4, products first"]
    for runs in (1000, 10**6):
        fast = study["solve"](s, first, [runs], np.random.default_rng(runs), 40)
        products, _ = written_out(s, first, runs, np.random.default_rng(runs), 40)
        assert fast["converged"][0] and fast["products"][0] == products


def test_a_better_readout_saves_products_and_costs_runs(study):
    s = study["system"]("random 5x5")
    every = study["schedules"](s["classical"])["every direction"]
    rows = study["measure"](s, every, [10**5, 10**7, 10**9], 10, np.random.default_rng(1))
    products = [r["products"] for r in rows]
    assert products == sorted(products, reverse=True) and products[-1] < s["classical"] / 3
    assert all(r["hhl_runs"] == pytest.approx(r["hhl_calls"] * r["runs_per_call"]) for r in rows)
    worth = [study["price"](s, r) for r in rows]
    assert worth[-1]["break_even_run_s"] < worth[0]["break_even_run_s"] < 1e-9


def test_failed_calls_cost_runs_but_no_product(study):
    s = study["system"]("random 5x5")
    s["hhl"] = lambda rhat: (rhat, np.zeros(len(rhat)))  # HHL never succeeds
    first = study["schedules"](s["classical"])["every 1, HHL first"]
    o = study["solve"](s, first, [7], np.random.default_rng(0), s["classical"])
    assert o["converged"][0] and o["products"][0] == s["classical"]
    assert o["hhl_runs"][0] == 7 * o["hhl_calls"][0] and o["copies"][0] == 0
