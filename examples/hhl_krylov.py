"""Can a few HHL solves cut the work of a classical solver?

Run from the repository root (needs pypower, and matplotlib for the figure):

    python examples/hhl_krylov.py [--out DIR] [--parts networks grids] [--jobs N]

It takes about 20 minutes on two cores.

The shot-budget studies (feedback_*.py) solve A x = b with HHL alone and refine
until the residual is small. This one shares the work with a classical Krylov
solver, whose cost is products with A, and counts what each HHL run saves.

First design. Its rules are in commit 3a21309, fixed before the first run. HHL
was the inner solver of a flexible GMRES: every direction was kept and the
residual made as small as possible over all of them. HHL helped on none of the
13 systems below, with or without diagonal scaling: one run would have had to
finish within 0.12 ns. That design wastes what HHL finds. The read-out error of
|x> is spread evenly over the unknowns, A turns it into a large residual, and
the smallest residual is then reached by hardly using the HHL direction.

Second design, written before its first run on the systems below:

* Cycle. HHL solves for the current residual r, the read-out z is added in full,
  x + ||A^-1 r|| z, even if the residual grows, and k products of MINRES on the
  new residual remove the part of the read-out error that A magnifies most.
  Then HHL is called again.
* Schedules. k = 0, 1, 2, 4, ... products per cycle, starting with HHL or with
  the products; and a single HHL call after 0, 1, 2, 4, ... products. On the
  grids only those that start with HHL.
* Read-out. Every copy of |x> interferes with the uniform state |u>, which gives
  outcome (0, i) with probability (x_i + u_i)^2 / 4 and (1, i) with probability
  (x_i - u_i)^2 / 4. So (n0_i - n1_i) / (N u_i) estimates x_i without bias from
  any number of copies N, with a mean squared error of (n - 1) / N in total. In
  the trial runs below it needed fewer copies than the package's tomography.
* Solvers. HHL as good as it can be, as in the first design: the exact inverse
  and a success rate of (lambda_min ||A^-1 r||)^2 per run for a unit residual r.
  And a solver that never fails, so that every run gives a copy. The length
  ||A^-1 r|| of the step is taken as known. New circuits and jobs cost nothing.
* Networks. The 13 systems of feedback_unseen.py with their right-hand sides,
  both solvers.
* Grids. 8, 16, 32, 64 and 128 buses a side, five draws of random injections
  each (normal, seeds 0 to 4), the solver that never fails.
* Task. From x = 0 to ||b - A x|| <= 1e-8 ||b||.
* Classical reference. The products of GMRES without restarts, the fewest of any
  Krylov method. A hybrid solve that has not converged by then is stopped and
  counted with that number, in HHL's favour.
* Budgets. 10^(j/2) runs per call, the same for every call of a solve: for HHL
  from about one expected copy in the first call to 1e15 runs, for the solver
  that never fails from 10 to 1e7, on the grids from 32 to 1e4. A schedule's
  sweep ends at the first budget that brings the products to a quarter of the
  classical count, on the grids to half.
* Seeds. 10 per setting. For each target (3/4, 1/2 and 1/4 of the classical
  products) the settings that met it are measured again with 20 new seeds,
  cheapest first, and the first that meets it again is reported.
* Price. Runs per product saved, and the break-even time per run: the time of the
  saved products divided by the runs. A product is counted with the vector
  updates of a conjugate gradient step, 2 nnz(A) + 10 n operations, at one
  operation per nanosecond. The best setting of the sweep that saves at least
  one product on average counts, a choice in HHL's favour.
* What counts as a yes. HHL helps on a network if its break-even time per run is
  at least 350 us, the time of one run in qt.TimeModel.ibm_estimate().
* Direct solve. One sparse LU factorization and solve is counted in the same
  operations. No hybrid can save more than that.
* Size. A solver that prepares |x> needs of the order of kappa queries to A
  (Costa et al. 2022), so copies times kappa is taken as the number of queries.
  The quantum solver gains on GMRES as networks grow if the break-even time per
  query at half the products, the geometric mean over the five draws, rises from
  each grid to the next.
* Check. The settings reported for half the products are run again with the
  package's HHLSolver and its finite clock register (the rule of
  feedback_unseen.py) on the 13 networks, 10 seeds.

Expected: no on the networks, yes on the growing grids. In a steady state a call
leaves an error of relative size sqrt(n / N), and k products remove its part
above about lambda_max / k^2, so on a grid the residual falls by about
sqrt(n / N) / k per cycle. With k a fixed share of the classical products, which
grow as sqrt(n), the copies per call then stay the same whatever n is (our
estimate). Trial runs on 7 x 7, 20 x 20 and 45 x 45 grids, which are not in the
study, halved the products with 1.4e4, 1.1e4 and 1.3e4 copies. The code was
debugged on IEEE 14 and the two-section line, where HHL did not help.

After the run, a check of what its result on the grids rests on:

* The best setting of the four smaller grids is run with three other injections
  (one load; five generators and five loads; a smooth profile), and with a step
  length that is wrong by 10 % or 30 % (standard deviation).

Writes krylov_networks.csv, krylov_sweep.csv (one row per setting),
krylov_targets.csv, krylov_grids.csv, krylov_check.csv, krylov_robustness.csv
and, when both parts were run, hhl_krylov.png to benchmarks/krylov, or into the
folder given with --out. The first design's prices are kept there in
first_design_networks.csv; the script of commit 3a21309 writes that file under
the name krylov_systems.csv.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from numpy.linalg import norm  # noqa: E402
from scipy.sparse.linalg import eigsh, splu  # noqa: E402

import qtransient as qt  # noqa: E402
from qtransient import powerflow as pf  # noqa: E402
from qtransient.powerflow.network import bus_types, make_bdc  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "krylov"
sys.path.insert(0, str(HERE))
import feedback_unseen as unseen  # noqa: E402
from feedback_refinement import write_csv  # noqa: E402

TOL = 1e-8
RUN_SECONDS = qt.TimeModel.ibm_estimate().run_seconds
OPERATIONS_PER_SECOND = 1e9
TARGETS = {"networks": (0.75, 0.5, 0.25), "grids": (0.75, 0.5)}
MOST = {("networks", "HHL"): 1e15, ("networks", "never fails"): 1e7, ("grids", "never fails"): 1e4}
PER_DECADE = 2
SEEDS, NEW_SEEDS, CHECK_SEEDS, DRAWS = 10, 20, 10, 5
NETWORKS = unseen.SETS["tuned"] + unseen.SETS["first"] + unseen.SETS["reserve"]
GRIDS = {f"grid {n}x{n}, random injections": n for n in (8, 16, 32, 64, 128)}


# ------------------------------------------------------------------- systems
def system(name: str, draw: int = 0) -> dict:
    if name in GRIDS:
        case = pf.grid_case(GRIDS[name], GRIDS[name])
        _, pv, pq = bus_types(case)
        free = np.r_[pv, pq]
        A = make_bdc(case)[0][free][:, free]
        b = np.random.default_rng(draw).standard_normal(free.size)
    else:
        A, b = unseen.matrix_and_rhs(name)
    return {"name": name, "part": "grids" if name in GRIDS else "networks", "draw": draw, **prepare(A, b)}


def prepare(A, b: np.ndarray) -> dict:
    """What the solves need: the matrix, its factors and spectrum, and the classical reference."""
    A = sp.csr_matrix(A)
    A.eliminate_zeros()
    n = b.size
    if n <= 1100:
        size = np.abs(np.linalg.eigvalsh(A.toarray()))
        low, high = size.min(), size.max()
    else:
        start = np.ones(n)
        high = eigsh(A, k=1, v0=start, return_eigenvectors=False)[0]
        low = eigsh(A, k=1, sigma=0.0, v0=start, return_eigenvectors=False)[0]
    s = {"A": A, "b": b, "n": n, "nnz": A.nnz, "low": float(low), "kappa": float(high / low),
         "lu": splu(sp.csc_matrix(A)), "product_s": (2 * A.nnz + 10 * n) / OPERATIONS_PER_SECOND,
         "direct_s": direct_solve_seconds(A), "classical": gmres_products(A, b)}
    return s | {"p_first": float(ideal_hhl(s, b[:, None])[2][0])}


def gmres_products(A, b: np.ndarray, most: int = 1500) -> int:
    """Products that GMRES without restarts takes to the relative residual TOL (Saad and Schultz, 1986)."""
    V = np.empty((min(b.size, most) + 1, b.size))  # orthonormal basis, one vector per row
    V[0] = b / norm(b)
    rotations: list[tuple[float, float]] = []
    residual = 1.0
    for k in range(len(V) - 1):
        w = A @ V[k]
        h = np.zeros(k + 1)
        for _ in range(2):  # Gram-Schmidt, twice
            d = V[: k + 1] @ w
            w -= d @ V[: k + 1]
            h += d
        column = h.tolist()
        for i, (c, t) in enumerate(rotations):
            column[i], column[i + 1] = c * column[i] + t * column[i + 1], c * column[i + 1] - t * column[i]
        tail = norm(w)
        length = math.hypot(column[k], tail)
        rotations.append((column[k] / length, tail / length))
        residual *= tail / length
        if residual <= TOL:
            return k + 1
        V[k + 1] = w / tail
    raise RuntimeError("GMRES did not converge")


def direct_solve_seconds(A) -> float:
    """One sparse LU factorization and solve, at the same speed as the products."""
    lu = splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    below = np.diff(lu.L.tocsc().indptr) - 1
    right = np.diff(lu.U.tocsr().indptr) - 1
    return float(np.sum(below + 2.0 * below * right) + 2 * (lu.L.nnz + lu.U.nnz)) / OPERATIONS_PER_SECOND


# ------------------------------------------------------------ quantum solvers
def ideal_hhl(s: dict, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solution states, their lengths and HHL's success rates for the residuals in the columns of R."""
    X = s["lu"].solve(R)
    length = norm(X, axis=0)
    return X / length, length, np.minimum((s["low"] * length / norm(R, axis=0)) ** 2, 1.0)


def never_fails(s: dict, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, length, _ = ideal_hhl(s, R)
    return X, length, np.ones(length.size)


def package_hhl(name: str):
    """The same three things from the package's HHLSolver, whose clock register is finite."""
    padded = unseen.build(name)
    hhl, state, dim = padded["hhl"], padded["state"], padded["dim"]

    def solver(s: dict, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        size = norm(R, axis=0)
        states, p = zip(*(state(np.r_[r, np.zeros(dim - r.size)]) for r in (R / size).T))
        return np.array(states).T[: s["n"]], np.sqrt(p) / hhl.inverse_gain * size, np.array(p)

    return solver, hhl.clock_qubits


def interference_readout(X: np.ndarray, copies: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Unbiased estimate of the real unit vectors in the columns of X, from ``copies`` copies of each."""
    n = X.shape[0]
    u = 1.0 / math.sqrt(n)
    q = np.concatenate([(X + u) ** 2, (X - u) ** 2]).T / 4.0
    counts = rng.multinomial(copies, q / q.sum(axis=1, keepdims=True))
    return ((counts[:, :n] - counts[:, n:]) / (np.maximum(copies, 1)[:, None] * u)).T


# ------------------------------------------------------------------ the hybrid
def minres_steps(A, R: np.ndarray, steps: np.ndarray, goal: float, full: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Residuals after MINRES on A x = r for every column r of R, and the products each took.

    A column takes at most its number of ``steps`` and stops when its residual is
    below ``goal``. These are the recurrences of Paige and Saunders (1975),
    applied to the residual instead of x. With ``full`` every basis vector is also
    orthogonalized against all earlier ones, so rounding costs no products and the
    count is that of GMRES.
    """
    out, used = R.copy(), np.zeros(R.shape[1], dtype=int)
    eta = norm(R, axis=0)
    col = np.flatnonzero((eta > goal) & (steps > 0))
    r, eta = R[:, col], eta[col]
    v, v_old = r / eta, np.zeros_like(r)
    w, w_old = np.zeros_like(r), np.zeros_like(r)  # A times the search directions
    gamma, c, c_old = np.zeros(col.size), np.ones(col.size), np.ones(col.size)
    t, t_old, k = np.zeros(col.size), np.zeros(col.size), 0
    if full and col.size:
        basis, row = np.empty((col.size, steps[col].max(), len(R))), np.arange(col.size)
    while col.size:
        k += 1
        Av = A @ v
        delta = np.sum(v * Av, axis=0)
        v_new = Av - delta * v - gamma * v_old
        if full:
            basis[row, k - 1] = v.T
            for i, u in enumerate(np.ascontiguousarray(v_new.T)):
                earlier = basis[row[i], :k]
                v_new[:, i] -= (earlier @ u) @ earlier
        gamma_new = norm(v_new, axis=0)
        a0, a2, a3 = c * delta - c_old * t * gamma, t * delta + c_old * c * gamma, t_old * gamma
        a1 = np.hypot(a0, gamma_new)
        c_old, c, t_old, t = c, a0 / a1, t, gamma_new / a1
        w_old, w = w, (Av - a3 * w_old - a2 * w) / a1
        r = r - (c * eta) * w
        eta = -t * eta
        v_old, v, gamma = v, v_new / np.where(gamma_new > 0.0, gamma_new, 1.0), gamma_new
        stop = (np.abs(eta) <= goal) | (k >= steps[col])
        if stop.any():
            out[:, col[stop]], used[col[stop]] = r[:, stop], k
            go = ~stop
            r, v, v_old, w, w_old = (M[:, go] for M in (r, v, v_old, w, w_old))
            col, eta, gamma, c, c_old, t, t_old = (q[go] for q in (col, eta, gamma, c, c_old, t, t_old))
            if full:
                row = row[go]
    return out, used


def solve(s: dict, solver, before: int, per_cycle: int | None, runs: int, seeds: int, rng) -> dict:
    """``seeds`` hybrid solves from x = 0: ``before`` products, then cycles of one call with ``runs`` runs
    and ``per_cycle`` products. With ``per_cycle`` None there is one call, and products until the end.
    """
    A, limit, goal = s["A"], s["classical"], TOL * norm(s["b"])
    out = {k: np.zeros(seeds, dtype=np.int64) for k in ("products", "calls", "copies")}
    out["residual"] = np.zeros(seeds)
    R, used = minres_steps(A, np.tile(s["b"][:, None], seeds), np.full(seeds, before), goal)
    out["products"] += used
    out["residual"] += norm(R, axis=0)
    converged = out["residual"] <= goal
    col = np.flatnonzero(~converged & (out["products"] < limit))
    R = R[:, col]
    for _ in range(10 * limit):  # calls: more than products, since a call may give no copy
        if col.size == 0:
            break
        X, length, p = solver(s, R)
        copies = rng.binomial(runs, p)
        out["calls"][col] += 1
        out["copies"][col] += copies
        out["products"][col] += copies > 0
        R = R - A @ (np.where(copies > 0, length, 0.0) * interference_readout(X, copies, rng))
        left = limit - out["products"][col]
        R, used = minres_steps(A, R, left if per_cycle is None else np.minimum(per_cycle, left), goal)
        out["products"][col] += used
        out["residual"][col] = size = norm(R, axis=0)
        converged[col[size <= goal]] = True
        go = (size > goal) & (size < 1e12 * norm(s["b"])) & (out["products"][col] < limit)
        col, R = col[go], R[:, go]
    out["products"][~converged] = limit
    return out | {"converged": converged}


# ------------------------------------------------------------------ the study
def schedules(s: dict) -> list[tuple[int, int | None]]:
    """Products before the first call and products per cycle (None: one call only)."""
    ks = [2**j for j in range(12) if 2**j < s["classical"]]
    if s["part"] == "grids":
        return [(0, k) for k in (0, *ks, None)]
    return [(0, 0), *((b, k) for k in ks for b in (0, k)), *((b, None) for b in (0, *ks))]


def budget(j: int) -> int:
    return round(10 ** (j / PER_DECADE))


def measure(s: dict, label: str, solver, schedule: tuple, runs: int, seeds: int, kind: int) -> dict:
    """Mean cost of one setting. Its random numbers depend on nothing but its own arguments."""
    before, per_cycle = schedule
    key = [zlib.crc32(f"{s['name']} {label}".encode()), s["draw"], kind, before,
           0 if per_cycle is None else per_cycle + 1, runs]
    o = solve(s, solver, before, per_cycle, runs, seeds, np.random.default_rng(key))
    return {"solver": label, "products_before": before, "products_per_cycle": per_cycle, "runs_per_call": runs,
            "products": o["products"].mean(), "products_sem": o["products"].std(ddof=1) / math.sqrt(seeds),
            "calls": o["calls"].mean(), "runs": o["calls"].mean() * runs, "copies": o["copies"].mean(),
            "converged": o["converged"].mean()}


def sweep(s: dict, label: str, solver) -> list[dict]:
    rows, enough = [], TARGETS[s["part"]][-1] * s["classical"]
    first = max(0, math.floor(PER_DECADE * math.log10(1.0 / s["p_first"])))
    if label == "never fails":
        first = 3 if s["part"] == "grids" else 2
    for schedule in schedules(s):
        for j in range(first, round(PER_DECADE * math.log10(MOST[s["part"], label])) + 1):
            rows.append(measure(s, label, solver, schedule, budget(j), SEEDS, 0))
            if rows[-1]["products"] <= enough:
                break
    return rows


def price(s: dict, r: dict) -> dict:
    """What the saved products are worth per run, and per query of a solver that needs kappa of them."""
    saved = s["classical"] - r["products"]
    seconds = saved * s["product_s"]
    return {"saved": saved, "runs_per_product_saved": r["runs"] / saved if saved > 0 else math.inf,
            "break_even_run_s": seconds / r["runs"], "break_even_query_s": seconds / (r["runs"] * s["kappa"])}


def targets(s: dict, solver, rows: list[dict]) -> list[dict]:
    """The cheapest setting for each target, measured again with new seeds."""
    again, out = {}, []
    for target in TARGETS[s["part"]]:
        limit = target * s["classical"]
        for r in sorted((r for r in rows if r["products"] <= limit), key=lambda r: r["runs"]):
            key = (r["products_before"], r["products_per_cycle"], r["runs_per_call"])
            if key not in again:
                again[key] = measure(s, r["solver"], solver, key[:2], key[2], NEW_SEEDS, 1)
            if again[key]["products"] <= limit:
                out.append({"system": s["name"], "draw": s["draw"], "target": target, **again[key],
                            **price(s, again[key])})
                break
    return out


def best_price(s: dict, rows: list[dict]) -> dict:
    saving = [r | price(s, r) for r in rows if s["classical"] - r["products"] >= 1.0]
    return min(saving, key=lambda r: r["runs_per_product_saved"], default={})


def check(s: dict, rows: list[dict]) -> list[dict]:
    """The HHL setting reported for half the products, with the package's HHLSolver."""
    out = []
    for r in (r for r in rows if r["target"] == 0.5 and r["solver"] == "HHL"):
        solver, clock = package_hhl(s["name"])
        m = measure(s, "HHLSolver", solver, (r["products_before"], r["products_per_cycle"]), r["runs_per_call"],
                    CHECK_SEEDS, 2)
        out.append({"system": s["name"], "clock_qubits": clock, "products_before": r["products_before"],
                    "products_per_cycle": r["products_per_cycle"], "runs_per_call": r["runs_per_call"],
                    "classical_products": s["classical"], "products_ideal": r["products"],
                    "products_package": m["products"], "products_package_sem": m["products_sem"],
                    "runs_ideal": r["runs"], "runs_package": m["runs"], "converged_package": m["converged"]})
    return out


def study(name: str, draw: int) -> dict:
    t0 = time.perf_counter()
    s = system(name, draw)
    head = {"system": name, "draw": draw, "unknowns": s["n"], "nonzeros": s["nnz"], "kappa": s["kappa"],
            "p_first": s["p_first"], "classical_products": s["classical"],
            "classical_s": s["classical"] * s["product_s"], "direct_solve_s": s["direct_s"],
            "direct_solve_in_products": s["direct_s"] / s["product_s"]}
    out = {"head": head, "sweep": [], "targets": [], "check": []}
    for label, solver in (("HHL", ideal_hhl), ("never fails", never_fails)):
        if (s["part"], label) not in MOST:
            continue
        rows = sweep(s, label, solver)
        chosen = targets(s, solver, rows)
        best = best_price(s, rows)
        prefix = label.replace(" ", "_").lower()
        head |= {f"{prefix}_{k}": best.get(k) for k in (
            "products_before", "products_per_cycle", "runs_per_call", "products", "runs", "runs_per_product_saved",
            "break_even_run_s")}
        head[f"{prefix}_helps"] = best.get("break_even_run_s", 0.0) >= RUN_SECONDS
        out["sweep"] += [{"system": name, "draw": draw, **r} for r in rows]
        out["targets"] += chosen
        out["check"] += check(s, chosen) if s["part"] == "networks" else []
    return out | {"seconds": time.perf_counter() - t0}


def by_size(results: list[dict]) -> list[dict]:
    """One row per grid and target: geometric means over the draws of the injections."""
    out = []
    for name in dict.fromkeys(r["head"]["system"] for r in results):
        same = [r for r in results if r["head"]["system"] == name]
        h = same[0]["head"]
        for target in TARGETS["grids"]:
            rows = [t for r in same for t in r["targets"] if t["target"] == target]
            mean = {k: float(np.exp(np.mean([math.log(t[k]) for t in rows])))
                    for k in ("runs", "runs_per_call", "break_even_run_s", "break_even_query_s")}
            out.append({"system": name, "unknowns": h["unknowns"], "kappa": h["kappa"], "target": target,
                        "draws": len(rows), "classical_products": np.mean([r["head"]["classical_products"] for r in same]),
                        "products": np.mean([t["products"] for t in rows]), "copies": mean["runs"],
                        "copies_least": min(t["runs"] for t in rows), "copies_most": max(t["runs"] for t in rows),
                        "copies_per_call": mean["runs_per_call"], "break_even_copy_s": mean["break_even_run_s"],
                        "break_even_query_s": mean["break_even_query_s"],
                        "classical_s": np.mean([r["head"]["classical_s"] for r in same]),
                        "direct_solve_s": h["direct_solve_s"]})
    return out


def robustness() -> list[dict]:
    """The best setting of each grid with other injections, and with a step length that is not known exactly."""
    out = []
    for name, per_cycle in zip(list(GRIDS)[:4], (2, 4, 8, 16)):
        base = system(name)
        n, rng = base["n"], np.random.default_rng(5)
        one, ten = np.zeros(n), np.zeros(n)
        one[n // 2] = 1.0
        ten[rng.choice(n, 10, replace=False)] = np.repeat([1.0, -1.0], 5) * rng.uniform(0.5, 1.5, 10)
        for injections, b in (("random", base["b"]), ("one load", one), ("five generators and five loads", ten),
                              ("smooth", np.sin(np.linspace(0.0, 3.0 * np.pi, n)))):
            s = base | {"b": b, "classical": gmres_products(base["A"], b)}
            for error in (0.0, 0.1, 0.3):
                label = f"{injections}, {error}"
                noise = np.random.default_rng([zlib.crc32(label.encode()), n])

                def solver(s: dict, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    X, length, p = never_fails(s, R)
                    return X, length * (1.0 + error * noise.standard_normal(length.size)), p

                r = measure(s, label, solver, (0, per_cycle), 1000, NEW_SEEDS, 3)
                out.append({"system": name.split(",")[0], "injections": injections, "length_error": error,
                            "products_per_cycle": per_cycle, "copies_per_call": 1000, "gmres_products": s["classical"],
                            "products": r["products"], "share_of_gmres": r["products"] / s["classical"],
                            "copies": r["copies"], "converged": r["converged"]})
    return out


def short(rows: list[dict]) -> list[dict]:
    """Rows for a file: six significant digits, and an empty cell for a missing value."""
    def cell(v):
        return "" if v is None else float(f"{v:.6g}") if isinstance(v, (float, np.floating)) else v

    return [{k: cell(v) for k, v in r.items()} for r in rows]


def read(path: Path) -> list[dict]:
    def value(text: str):
        try:
            return float(text)
        except ValueError:
            return text

    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def figure(out: Path, path: Path, close: bool = True):
    """(a) break-even times on the networks; (b) copies and (c) classical times as grids grow."""
    import matplotlib.pyplot as plt

    networks = sorted(read(out / "krylov_networks.csv"), key=lambda r: r["unknowns"])
    first = {r["system"]: r["break_even_run_s"] for r in read(OUT / "first_design_networks.csv") if r["scaled"] == "False"}
    grids = read(out / "krylov_grids.csv")
    half, three = ([r for r in grids if r["target"] == target] for target in (0.5, 0.75))
    n = [r["unknowns"] for r in half]
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    blue, orange, purple, gray, ink = "#0072B2", "#B34700", "#7a5195", "#6b6b6b", "#222222"
    small = {"fontsize": 8, "va": "center"}
    fig = plt.figure(figsize=(7.2, 5.4))
    a = fig.add_axes([0.155, 0.095, 0.375, 0.80])
    b = fig.add_axes([0.655, 0.59, 0.315, 0.305])
    c = fig.add_axes([0.655, 0.095, 0.315, 0.305])

    # (a) how long a run may take, how long it takes, and how long the whole direct solve takes
    names = {"RLC": "RLC circuit", "line, 2 sections": "2-section line", "line, 8 sections": "8-section line",
             "grid 8x8": "grid 8 x 8", "grid 16x16": "grid 16 x 16"}
    dot = {"color": blue, "marker": "o", "s": 22, "zorder": 4, "lw": 0}
    diamond = {"facecolor": "white", "edgecolor": orange, "marker": "D", "s": 24, "zorder": 3, "lw": 1.2}
    tick = {"color": ink, "marker": "|", "s": 60, "zorder": 3, "lw": 1.4}
    for y, r in enumerate(networks):
        hhl = max(first.get(r["system"]) or 0.0, r["hhl_break_even_run_s"] or 0.0)
        if hhl:
            a.plot([hhl, RUN_SECONDS], [y, y], color="#dddddd", lw=0.8, zorder=1)
            a.scatter([hhl], [y], **dot)
            a.scatter([r["never_fails_break_even_run_s"]], [y], **diamond)
        else:
            a.text(2e-15, y, "no product saved", color=gray, **small)
        a.scatter([r["direct_solve_s"]], [y], **tick)
    a.axvline(RUN_SECONDS, ymax=0.865, color=ink, lw=0.9, ls=(0, (4, 2)))
    a.text(RUN_SECONDS * 0.55, -0.75, "one HHL run: 350 \u00b5s", color=ink, ha="right", **small)
    for y, style, color, label in ((-2.9, dot, blue, "break-even time of an HHL run"),
                                   (-2.2, diamond, orange, "the same if no run fails"),
                                   (-1.5, tick, ink, "whole sparse LU solve")):
        a.scatter([2.2e-15], [y], **style)
        a.text(6e-15, y, label, color=color, **small)
    a.set_xscale("log")
    a.set_xlim(1e-15, 4e-3)
    a.set_xticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3], ["1 fs", "1 ps", "1 ns", "1 \u00b5s", "1 ms"])
    a.set_ylim(len(networks) - 0.4, -3.4)
    a.set_yticks(range(len(networks)), [names.get(r["system"], r["system"]) for r in networks])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_xlabel("Time")
    a.set_title("(a) No network comes near break-even")

    for ax in (b, c):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(45, 23_000)
        ax.set_xticks(n, [f"{int(v)}" for v in n])
        ax.set_xlabel("Unknowns of the grid")

    # (b) copies of |x> as the grid grows
    for rows, color, marker, label, at in ((half, orange, "D", "half", 2.1e4), (three, purple, "s", "three quarters", 2.2e3)):
        y = np.array([r["copies"] for r in rows])
        spread = np.array([[r["copies"] - r["copies_least"], r["copies_most"] - r["copies"]] for r in rows]).T
        b.errorbar(n, y, yerr=np.maximum(spread, 0.0), color=color, marker=marker, ms=4.5, lw=1.4, elinewidth=1.0)
        b.text(n[0], at, label, color=color, **small)
    b.plot(n, n, color=gray, lw=1.0, ls=(0, (4, 2)))
    b.text(420, 200, "one copy per unknown", color=gray, **small)
    b.set_ylim(50, 6e4)
    b.set_ylabel("Copies of |x\u27e9")
    b.set_title("(b) Copies to cut GMRES's products to")

    # (c) what the classical solvers take
    c.plot(n, [r["classical_s"] for r in half], color=blue, lw=1.4, marker=".", ms=5)
    c.plot(n, [r["classical_s"] * r["products"] / r["classical_products"] for r in half], color=orange,
           ls=(0, (5, 2)), lw=1.4, marker=".", ms=5)
    c.plot(n, [r["direct_solve_s"] for r in half], color=ink, lw=1.4, marker=".", ms=5)
    c.text(900, 1.5e-2, "GMRES", color=blue, ha="right", **small)
    c.text(23_000, 1.5e-5, "hybrid at half the products,\nHHL runs not counted", color=orange, ha="right", **small)
    c.annotate("", xy=(1300, 2.1e-3), xytext=(3600, 3.6e-5), arrowprops={"arrowstyle": "-", "color": orange, "lw": 0.8})
    c.text(6000, 3e-3, "sparse LU", color=ink, **small)
    c.set_ylim(2e-6, 0.6)
    c.set_yticks([1e-5, 1e-3, 1e-1], ["10 \u00b5s", "1 ms", "100 ms"])
    c.set_ylabel("Time of one solve")
    c.set_title("(c) Sparse LU needs the least work")
    for ax in (a, b, c):
        ax.minorticks_off()
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if close:
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--parts", nargs="+", choices=["networks", "grids"], default=["networks", "grids"])
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cases = {"networks": [(name, 0) for name in NETWORKS],
             "grids": [(name, draw) for name in GRIDS for draw in range(DRAWS)]}
    wanted = [c for part in args.parts for c in cases[part]]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = {c: pool.submit(study, *c) for c in sorted(wanted, key=lambda c: -GRIDS.get(c[0], 0))}  # large first
        results = {c: jobs[c].result() for c in wanted}
    for c in wanted:
        h = results[c]["head"]
        worth = [f"{label} {h[key] or 0:.2g} s" for label, key in (
            ("HHL", "hhl_break_even_run_s"), ("never fails", "never_fails_break_even_run_s")) if key in h]
        print(f"{c[0]:34s} {c[1]} n {h['unknowns']:5d}  kappa {h['kappa']:8.3g}  GMRES {h['classical_products']:3d} "
              f"products = {h['classical_s']:.2g} s, sparse LU {h['direct_solve_s']:.2g} s; best break-even per run: "
              f"{', '.join(worth)}  ({results[c]['seconds']:.0f} s)", flush=True)
    if "networks" in args.parts:
        write_csv(args.out / "krylov_networks.csv", short([results[c]["head"] for c in cases["networks"]]))
        write_csv(args.out / "krylov_check.csv", short([r for c in cases["networks"] for r in results[c]["check"]]))
    if "grids" in args.parts:
        rows = by_size([results[c] for c in cases["grids"]])
        write_csv(args.out / "krylov_grids.csv", short(rows))
        write_csv(args.out / "krylov_robustness.csv", short(robustness()))
        for r in rows:
            print(f"{r['system']:34s} {r['target']:.2f} of GMRES: {r['copies']:9.3g} copies ({r['copies_least']:.2g} to "
                  f"{r['copies_most']:.2g}), break-even {r['break_even_copy_s']:.2g} s per copy, "
                  f"{r['break_even_query_s']:.2g} s per query")
    for part in ("sweep", "targets"):
        write_csv(args.out / f"krylov_{part}.csv", short([row for c in wanted for row in results[c][part]]))
    if len(args.parts) == 2:
        figure(args.out, args.out / "hhl_krylov.png")


if __name__ == "__main__":
    main()
