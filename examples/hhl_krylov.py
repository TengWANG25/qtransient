"""Can a few HHL solves cut the work of a classical Krylov solver?

Run from the repository root (needs pypower, and matplotlib for the figure):

    python examples/hhl_krylov.py [--out DIR] [--systems NAME ...] [--jobs N]

The shot-budget studies (feedback_*.py) solve A x = b with HHL alone and refine
until the residual is small. This one puts HHL inside a classical solver and
counts what each HHL run saves. A flexible Krylov method builds the solution
from directions, and each direction costs one product with A. A direction is
either classical (the current residual) or the read-out HHL solution for the
current residual. With no HHL at all the method is GMRES.

Protocol, written before the first run on the systems below:

* Systems. The 13 systems of feedback_unseen.py with their right-hand sides,
  each as it is and with symmetric diagonal scaling, D^-1/2 A D^-1/2 with
  D = |diag(A)|. For the trend with size, square grids of 4, 8, 16 and 32
  buses a side with injections drawn at random (normal, seed 0).
* Task. From x = 0 to ||b - A x|| <= 1e-8 ||b||, measured on the unscaled
  system.
* Classical reference. The same code without HHL. It minimizes the residual
  over all directions so far, like GMRES, so on the unscaled systems no other
  Krylov method needs fewer products with A. SciPy's GMRES checks the count
  there.
* Hybrid. Every direction is kept and its image orthogonalized against all
  earlier ones (GMRESR, van der Vorst and Vuik 1994, with HHL as the inner
  solver). A classical direction is the residual, or the last image when the
  residual fell by less than 10 % (Jiranek and Rozloznik 2010). A solve that
  has not converged after the classical number of products is stopped and
  counted with that number, in HHL's favour.
* Schedules. HHL for every direction; HHL once, after 0, 1, 2, 4, ... products;
  HHL again after every k = 1, 2, 4, ... products, starting with HHL or with
  the products.
* Budgets. M = 10^(j/2) HHL runs per call, the same for every call of a solve,
  from about 4 expected copies in the first call up to the budget that brings
  the products to a quarter of the classical count, or 1e15.
* HHL, as good as it can be. The exact inverse with the largest rotation
  constant, so a run succeeds with probability (lambda_min ||A^-1 r||)^2 for a
  unit residual r. The copies are read out with qt.tomography. A call that
  yields fewer than two copies gives no direction and costs no product. New
  circuits and jobs cost nothing. The copies are counted too: they are the
  runs of a solver that never fails.
* Seeds. 10 per setting. For each target (products at 3/4, 1/2 and 1/4 of the
  classical count) the settings that met it are measured again with 20 new
  seeds, cheapest first, and the first that meets it again is reported, once
  for the fewest runs and once for the fewest copies.
* Price. HHL runs per product saved, and the break-even time per run: the time
  of the saved products divided by the HHL runs. A product is counted with the
  vector updates of a conjugate gradient step, 2 nnz(A) + 10 n operations, at
  one operation per nanosecond. The best setting of the sweep that saves at
  least one product on average counts, a choice in HHL's favour.
* What counts as a yes. HHL helps on a system if its break-even time per run is
  at least 350 us, the time of one run in qt.TimeModel.ibm_estimate().
* Trend with size. A solver that prepares |x> needs of the order of kappa
  queries to A (Costa et al. 2022), so copies times kappa is taken as the
  number of queries. HHL gains on the classical solver as networks grow if the
  break-even time per query, for half the products with the fewest copies,
  rises from each grid to the next.
* Check. The settings reported for half the products, in HHL runs, are run
  again with the package's HHLSolver and its finite clock register (the rule
  of feedback_unseen.py) on the 13 unscaled systems, 10 seeds.

What was known before the first run. The code was debugged on IEEE 14 and the
two-section line and timed on 7 x 7, 12 x 12 and 20 x 20 grids with random
injections, which are not in the study. On those grids the best setting cost
1.6e5, 2.4e5 and 1.3e6 HHL runs per product saved, and the break-even time per
query fell from grid to grid, so the expected answer to both questions is no.
On the smallest systems no run is needed to see it: at 350 us, one HHL run
takes longer than the whole classical solve of IEEE 14 (3 us). What the study
adds is how far HHL is from break-even on each network and what sets the
distance. An earlier quick test with another hybrid (MINRES restarted after
each HHL step) had been run on IEEE 14, 30, 57, 118 and 300 and the 8 x 8 grid.
One core of the machine used here does about 2 operations per nanosecond in
SciPy's sparse product.

Writes krylov_systems.csv, krylov_sweep.csv (one row per setting),
krylov_targets.csv, krylov_check.csv and hhl_krylov.png to benchmarks/krylov, or
into the folder given with --out.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse  # noqa: E402
import inspect  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import gmres, splu  # noqa: E402

import qtransient as qt  # noqa: E402
from qtransient import powerflow as pf  # noqa: E402
from qtransient.linsolve.readout import tomography_rows  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "krylov"
sys.path.insert(0, str(HERE))
import feedback_unseen as unseen  # noqa: E402
from feedback_refinement import write_csv  # noqa: E402

TOL = 1e-8
RUN_SECONDS = qt.TimeModel.ibm_estimate().run_seconds
OPERATIONS_PER_SECOND = 1e9
TARGETS = (0.75, 0.5, 0.25)
SEEDS, NEW_SEEDS, CHECK_SEEDS = 10, 20, 10
PER_DECADE, MOST_RUNS = 2, 1e15
STALL = 0.9
SYSTEMS = unseen.SETS["tuned"] + unseen.SETS["first"] + unseen.SETS["reserve"]
SIZES = {f"random {n}x{n}": n for n in (4, 8, 16, 32)}


# ------------------------------------------------------------------- systems
def system(name: str, scaled: bool = False) -> dict:
    if name in SIZES:
        A, b = unseen.dc_system(pf.grid_case(SIZES[name], SIZES[name]))
        b = np.random.default_rng(0).standard_normal(b.size)
    else:
        A, b = unseen.matrix_and_rhs(name)
    root = np.sqrt(np.abs(np.diag(A))) if scaled else np.ones(len(A))
    s = {"name": name, "scaled": scaled, **prepare(A / root / root[:, None], b / root), "root": root}
    alone = solve(s, never, [0], None, 2 * s["n"])
    if not alone["converged"][0]:
        raise RuntimeError(f"{name}: the classical solve did not converge")
    return s | {"classical": int(alone["products"][0])}


def prepare(A: np.ndarray, b: np.ndarray) -> dict:
    """What a solve needs: the matrix, its inverse and HHL's success rate for the first residual."""
    lam = np.abs(np.linalg.eigvalsh(A))
    n, nnz = len(A), int(np.count_nonzero(A))
    s = {"A": A, "b": b, "root": np.ones(n), "n": n, "nnz": nnz, "kappa": lam.max() / lam.min(),
         "product_s": (2 * nnz + 10 * n) / OPERATIONS_PER_SECOND}
    inverse, low = np.linalg.inv(A).T, lam.min()

    def ideal_hhl(rhat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Solution states and success rates, one per row of ``rhat``."""
        x = rhat @ inverse
        size = np.linalg.norm(x, axis=1)
        return x / size[:, None], np.minimum((low * size) ** 2, 1.0)

    return s | {"hhl": ideal_hhl, "p_first": float(ideal_hhl(b[None] / np.linalg.norm(b))[1][0])}


def direct_solve_seconds(A: np.ndarray) -> float:
    """One sparse LU factorization and solve, at the same speed as the products."""
    lu = splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    below = np.diff(lu.L.tocsc().indptr) - 1
    right = np.diff(lu.U.tocsr().indptr) - 1
    return float(np.sum(below + 2 * below * right) + 2 * (lu.L.nnz + lu.U.nnz)) / OPERATIONS_PER_SECOND


def scipy_gmres_products(A: np.ndarray, b: np.ndarray) -> int:
    """Products that SciPy's GMRES takes to the same relative residual, without restarts."""
    norms: list[float] = []
    tol = {"rtol" if "rtol" in inspect.signature(gmres).parameters else "tol": TOL}
    gmres(A, b, restart=len(A), maxiter=1, callback=norms.append, callback_type="pr_norm", **tol)
    return len(norms)


# ----------------------------------------------------------------- the solver
def never(i: int) -> bool:
    return False


def solve(s: dict, uses_hhl, runs, rng, limit: int) -> dict:
    """Solve ``s`` from x = 0 once per entry of ``runs``, the HHL runs per call of that solve.

    Direction i comes from HHL if ``uses_hhl(i)``. A solve stops when it has
    converged or has used ``limit`` products.
    """
    runs = np.asarray(runs, dtype=np.int64)
    A, root, most = s["A"].T, s["root"], 2 * limit
    R = np.tile(s["b"], (runs.size, 1))
    goal = TOL * np.linalg.norm(root * s["b"])
    out = {k: np.zeros(runs.size, dtype=np.int64) for k in ("products", "hhl_runs", "copies", "hhl_calls")}
    converged = np.zeros(runs.size, dtype=bool)
    row = np.arange(runs.size)  # the solve in each row of R, C, last and stalled
    C = np.zeros((runs.size, most, s["n"]))  # orthonormal images of the directions
    last, stalled = np.zeros_like(R), np.zeros(runs.size, dtype=bool)
    for i in range(most):
        size = np.linalg.norm(R, axis=1)
        rhat = R / size[:, None]
        new = np.ones(row.size, dtype=bool)
        if uses_hhl(i):
            x, p = s["hhl"](rhat)
            copies = rng.binomial(runs[row], p)
            out["hhl_runs"][row] += runs[row]
            out["copies"][row] += copies
            out["hhl_calls"][row] += 1
            new = copies >= 2
            z = np.zeros_like(R)
            if new.any():
                z[new] = tomography_rows(x[new], copies[new], rng)
        else:
            z = np.where(stalled[:, None], last, rhat)
        c = z @ A
        out["products"][row[new]] += 1
        before = np.linalg.norm(c, axis=1)
        for _ in range(2 if i else 0):  # Gram-Schmidt, twice
            c -= np.matmul(np.matmul(C[:, :i], c[:, :, None]).transpose(0, 2, 1), C[:, :i])[:, 0]
        length = np.linalg.norm(c, axis=1)
        useful = new & (length > 1e-10 * before)
        c = np.where(useful[:, None], c / np.where(useful, length, 1.0)[:, None], 0.0)
        R = R - np.sum(c * R, axis=1)[:, None] * c
        C[:, i] = c
        if uses_hhl(i):
            stalled &= ~new
        else:
            last = np.where(useful[:, None], c, last)
            stalled = np.linalg.norm(R, axis=1) > STALL * size
        done = np.linalg.norm(root * R, axis=1) <= goal
        converged[row[done]] = True
        stay = np.flatnonzero(~done & (out["products"][row] < limit))
        if stay.size < row.size:
            for a, k in enumerate(stay):  # move the used part of C up, in place
                if a != k:
                    C[a, : i + 1] = C[k, : i + 1]
            C, R, last, stalled, row = C[: stay.size], R[stay], last[stay], stalled[stay], row[stay]
            if row.size == 0:
                break
    out["products"][~converged] = limit
    return out | {"converged": converged}


# ------------------------------------------------------------------ the study
def schedules(classical: int) -> dict:
    out = {"every direction": lambda i: True, "once at the start": lambda i: i == 0}
    for k in (2**j for j in range(12)):
        if k < classical:
            out[f"once after {k}"] = lambda i, k=k: i == k
            out[f"every {k}, HHL first"] = lambda i, k=k: i % (k + 1) == 0
            out[f"every {k}, products first"] = lambda i, k=k: i % (k + 1) == k
    return out


def budget(j: int) -> int:
    return round(10 ** (j / PER_DECADE))


def short(rows: list[dict]) -> list[dict]:
    """Rows for a file: six significant digits, and an empty cell for a missing value."""
    def cell(v):
        return "" if v is None else float(f"{v:.6g}") if isinstance(v, (float, np.floating)) else v

    return [{k: cell(v) for k, v in r.items()} for r in rows]


def random_stream(s: dict, *key: int) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(s["name"].encode()), int(s["scaled"]), *key])


def measure(s: dict, uses_hhl, budgets: list[int], seeds: int, rng) -> list[dict]:
    """Mean cost of each budget over ``seeds`` solves."""
    o = solve(s, uses_hhl, np.repeat(budgets, seeds), rng, s["classical"])
    rows = []
    for t, M in enumerate(budgets):
        one = {k: v[t * seeds: (t + 1) * seeds].astype(float) for k, v in o.items()}
        sem = {k: float(one[k].std(ddof=1) / math.sqrt(seeds)) for k in ("products", "hhl_runs", "copies")}
        rows.append({"runs_per_call": M, "products": one["products"].mean(), "products_sem": sem["products"],
                     "hhl_runs": one["hhl_runs"].mean(), "hhl_runs_sem": sem["hhl_runs"],
                     "copies": one["copies"].mean(), "copies_sem": sem["copies"],
                     "hhl_calls": one["hhl_calls"].mean(), "converged": one["converged"].mean()})
    return rows


def sweep(s: dict) -> list[dict]:
    rows = []
    first = math.floor(PER_DECADE * math.log10(4 / s["p_first"]))
    top = round(PER_DECADE * math.log10(MOST_RUNS))
    for index, (label, uses_hhl) in enumerate(schedules(s["classical"]).items()):
        for j in range(first, top + 1, 8):
            group = [budget(i) for i in range(j, min(j + 8, top + 1))]
            for r in measure(s, uses_hhl, group, SEEDS, random_stream(s, 0, index, j)):
                rows.append({"system": s["name"], "scaled": s["scaled"], "schedule": label, **r})
                if r["products"] <= TARGETS[-1] * s["classical"]:
                    break
            else:
                continue
            break
    return rows


def price(s: dict, r: dict) -> dict:
    """What the saved products are worth per HHL run and per query."""
    saved = s["classical"] - r["products"]
    seconds = saved * s["product_s"]
    return {"saved": saved, "runs_per_product_saved": r["hhl_runs"] / saved if saved > 0 else math.inf,
            "break_even_run_s": seconds / r["hhl_runs"], "break_even_query_s": seconds / (r["copies"] * s["kappa"])}


def targets(s: dict, rows: list[dict]) -> list[dict]:
    """The cheapest setting for each target, measured again with new seeds."""
    make, again, out = schedules(s["classical"]), {}, []
    for target in TARGETS:
        limit = target * s["classical"]
        for unit in ("hhl_runs", "copies"):
            for r in sorted((r for r in rows if r["products"] <= limit), key=lambda r: r[unit]):
                key = (r["schedule"], r["runs_per_call"])
                if key not in again:
                    index = list(make).index(r["schedule"])
                    stream = random_stream(s, 1, index, r["runs_per_call"])
                    again[key] = measure(s, make[r["schedule"]], [r["runs_per_call"]], NEW_SEEDS, stream)[0]
                if again[key]["products"] <= limit:
                    out.append({"system": s["name"], "scaled": s["scaled"], "target": target, "fewest": unit,
                                "schedule": r["schedule"], **again[key], **price(s, again[key])})
                    break
    return out


def check(s: dict, rows: list[dict]) -> list[dict]:
    """The setting reported for half the products, with the package's HHLSolver."""
    chosen = [r for r in rows if r["target"] == 0.5 and r["fewest"] == "hhl_runs"]
    if s["scaled"] or s["name"] in SIZES or not chosen:
        return []
    padded = unseen.build(s["name"])
    hhl = padded["state"]

    def package_hhl(rhat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        states, p = zip(*(hhl(r) for r in rhat))
        return np.array(states), np.array(p)

    t = prepare(padded["A"], padded["b"]) | {"hhl": package_hhl, "classical": s["classical"], "name": s["name"],
                                             "scaled": False}
    r = chosen[0]
    m = measure(t, schedules(s["classical"])[r["schedule"]], [r["runs_per_call"]], CHECK_SEEDS,
                random_stream(s, 2))[0]
    return [{"system": s["name"], "schedule": r["schedule"], "runs_per_call": r["runs_per_call"],
             "clock_qubits": padded["hhl"].clock_qubits, "classical_products": s["classical"],
             "products_ideal": r["products"], "products_package": m["products"],
             "products_package_sem": m["products_sem"], "hhl_runs_ideal": r["hhl_runs"],
             "hhl_runs_package": m["hhl_runs"], "converged_package": m["converged"]}]


def study(name: str, scaled: bool) -> dict:
    t0 = time.perf_counter()
    s = system(name, scaled)
    rows = sweep(s)
    chosen = targets(s, rows)
    saving = [r | price(s, r) for r in rows if s["classical"] - r["products"] >= 1.0]
    best = min(saving, key=lambda r: r["runs_per_product_saved"], default=dict.fromkeys(
        ("schedule", "runs_per_call", "products", "products_sem", "hhl_runs", "runs_per_product_saved")))
    worth = best.get("break_even_run_s", 0.0)
    head = {"system": name, "scaled": scaled, "unknowns": s["n"], "nonzeros": s["nnz"], "kappa": s["kappa"],
            "p_first": s["p_first"], "classical_products": s["classical"],
            "scipy_gmres_products": None if scaled else scipy_gmres_products(s["A"], s["b"]),
            "classical_s": s["classical"] * s["product_s"], "direct_solve_s": direct_solve_seconds(s["A"]),
            "best_schedule": best["schedule"], "best_runs_per_call": best["runs_per_call"],
            "best_products": best["products"], "best_products_sem": best["products_sem"],
            "best_hhl_runs": best["hhl_runs"], "runs_per_product_saved": best["runs_per_product_saved"],
            "break_even_run_s": worth, "helps": worth >= RUN_SECONDS}
    return {"system": head, "sweep": rows, "targets": chosen, "check": check(s, chosen),
            "seconds": time.perf_counter() - t0}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--systems", nargs="+", default=SYSTEMS + list(SIZES))
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [(name, scaled) for name in args.systems for scaled in ((False,) if name in SIZES else (False, True))]
    heavy = sorted(cases, key=lambda c: c[0] not in ("random 32x32", "IEEE 300"))  # the long ones first
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = {c: pool.submit(study, *c) for c in heavy}
        results = {c: jobs[c].result() for c in cases}
    write_csv(args.out / "krylov_systems.csv", short([r["system"] for r in results.values()]))
    for part in ("sweep", "targets", "check"):
        rows = [row for r in results.values() for row in r[part]]
        if rows:
            write_csv(args.out / f"krylov_{part}.csv", short(rows))
    for (name, scaled), r in results.items():
        h = r["system"]
        print(f"{name:17s} {'scaled' if scaled else '':6s} n {h['unknowns']:4d}  kappa {h['kappa']:8.3g}  classical "
              f"{h['classical_products']:3d} products  best price {h['runs_per_product_saved'] or math.inf:8.3g} runs "
              f"per product  break-even {h['break_even_run_s']:8.2g} s per run  helps: {h['helps']}  "
              f"({r['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
