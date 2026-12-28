"""Does the constant copy count of hhl_krylov.py hold on transmission networks?

Run from the repository root with a copy of PGLib-OPF v23.07
(git clone https://github.com/power-grid-lib/pglib-opf) and matplotlib:

    python examples/hhl_krylov_pglib.py PGLIB_DIR [--out DIR] [--parts run checks] [--jobs N]

It takes about 70 minutes on two cores.

In hhl_krylov.py a quantum solver shares the work with a classical one. Every
cycle reads out copies of |x>, the normalized solution for the current residual,
and cleans the read-out error with a few products with A. On square grids of 63
to 16,383 unknowns about 11,000 copies halved GMRES's products, whatever the
size. Grids are regular and networks are not, so this script repeats the test on
the large networks of PGLib-OPF (arXiv:1908.02788).

Rules, written before the first hybrid solve on a network of the study:

* Networks. Every base case of PGLib-OPF v23.07 above 1000 buses whose DC matrix
  is defined: 44 cases with 1354 to 78,484 buses. case1803_snem is left out,
  because two of its branches in service have no reactance. By their file headers
  21 cases model the real grids of France (8), Poland (8) and Europe (5, with
  fictitious data) and have up to 13,659 buses. The other 23 are synthetic.
* System. The DC power flow. The generation of the file is scaled by one factor
  to meet the demand, because PGLib's set points are no dispatch. Matrix and
  right-hand side are scaled by the diagonal, D^-1/2 A D^-1/2 with
  D = |diag(A)|, the usual first step before a Krylov solver.
* Grids. 8, 16, 32, 64 and 128 buses a side with random injections (normal,
  seed 0), by the same rules, as the reference.
* Task. From x = 0 to ||b - A x|| <= 1e-8 ||b||.
* Classical reference. The products of GMRES without restarts.
* Cycle. One call of the quantum solver for the current residual r with N copies,
  the full step x + ||A^-1 r|| z with the read-out z, and k products of GMRES on
  the new residual. The solver is ideal, as before: it never fails, has no error
  of its own, and the length ||A^-1 r|| is known.
* Read-out. Every copy interferes with a known state of amplitudes a_i. Outcomes
  (0, i) and (1, i) have the probabilities (x_i + a_i)^2 / 4 and
  (x_i - a_i)^2 / 4, and (n0_i - n1_i) / (N a_i) estimates x_i without bias, with
  a variance of about (x_i^2 / a_i^2 + 1) / (2 N). Two references are tested:
  - uniform, a_i^2 = 1 / n, as in hhl_krylov.py;
  - learned, half uniform and half the mean shape of the corrections of the
    earlier cycles, a_i^2 = 1 / (2 n) + mean(d_i^2 / ||d||^2) / 2. The classical
    part knows these corrections d. The first call uses the uniform one.
* Target. Half of GMRES's products. A solve is stopped there, and a setting meets
  the target if at least 9 of 10 solves have reached the tolerance by then.
* Settings. k = m / 2^(j/2) products per cycle for j = 8 to 14, where m is GMRES's
  count, and further steps of j as long as the best setting lies at an end. For
  every k the smallest N = 10^(i/8) that meets the target is searched, starting
  from the estimate below. The settings found are measured again with 20 new
  seeds, the one with the fewest copies first. The first that meets the target
  again (18 of 20) is reported. One that misses it gets the next larger N and
  waits its turn.
* Estimate. A call leaves a solution error of about ||A^-1 r|| g / sqrt(N) with g
  random and white, and k products leave p(A) times that. S = E||p(A) g||^2 counts
  the slow modes that k products cannot remove, and T = E||A p(A) g||^2 is the
  residual that goes with them. Then c cycles reach the tolerance if
  N^c = (||A^-1 b|| / (1e-8 ||b||))^2 (P S)^(c - 1) T, and c N is smallest over k
  and c. P is the price of the reference state, (1 + n sum_i d_i^2) / 2 for the
  uniform one, where d_i is the share of the slow modes that sits on bus i, and
  at most 1.5 for the learned one. All of this comes from 10 random vectors and
  no hybrid solve. The estimate counts as good if it is within a factor of 2 of
  the copies measured on 9 of 10 systems.
* Points. Cases of one real source whose sizes differ by less than 5 % are
  snapshots of one grid and make one point (geometric mean). That leaves 12 real
  and 23 synthetic points.
* What counts as a yes. log(copies) is fitted by a line in log(unknowns), with
  one slope for all points and one intercept each for real and synthetic ones. The
  count holds if the 95 % confidence interval of the slope reaches down to 0 and
  stays below 1/2. It fails if the interval lies above 0. Otherwise the test is
  undecided. The slopes of the real and of the synthetic points alone are reported
  too.
* Direct solve. One sparse LU factorization and solve is counted in the same
  operations as the products (hhl_krylov.py).

What was known before the first run. Sizes, condition numbers, GMRES's counts and
the work of sparse LU had been computed for all 44 networks, but no hybrid solve
had been run on them. LU takes the work of 1.5 to 29 products, and half of GMRES's
products are 175 to 1883. So no answer makes this hybrid useful for one DC power
flow. The question is whether its copies depend on the size of the network.

Trial runs on systems outside the study: grids of 20, 45, 90 and 200 buses a side
and the PGLib cases with 300, 500, 588 and 793 buses. On the grids both references
took 5.8e3 to 1.0e4 copies. On the networks the uniform one took 0.98e4 to 2.3e4
copies, more than white noise explains, because their slow modes sit on few buses,
where a uniform reference is weak. The learned one was made for that and took
0.58e4 to 1.9e4. The estimate was 0.70 to 1.03 times the copies measured.

Expected: with the uniform reference the count grows, because the slow modes of a
larger network sit on a smaller share of its buses. With the learned one it holds,
within a factor of about three of the grids.

After the run. With the uniform reference the count grew. With the learned one it
held over all points, but on the 12 real ones alone the test was undecided: the
French networks needed 5e4 to 1.6e5 copies, more on the larger ones. They have 75
to 80 branches with a negative reactance, and the matrix has as many negative
eigenvalues. Two checks were added then, by the same procedure:

* The 15 networks with negative reactances again, after the buses with a negative
  diagonal entry (1 to 89 of them) were eliminated from the system, which is exact.
* Five networks with random injections (normal, seed 0) in place of their own.

Writes pglib_networks.csv (one row per system), pglib_sweep.csv (one row per
setting), pglib_checks.csv, pglib_fit.csv and pglib_copies.png to
benchmarks/krylov, or into the folder given with --out.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse  # noqa: E402
import heapq  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from numpy.linalg import norm  # noqa: E402
from scipy.sparse.linalg import eigsh, splu  # noqa: E402
from scipy.stats import t as student  # noqa: E402

from qtransient import powerflow as pf  # noqa: E402
from qtransient.powerflow.network import bus_types, make_bdc  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "krylov"
sys.path.insert(0, str(HERE))
import hhl_krylov as study  # noqa: E402
from feedback_refinement import write_csv  # noqa: E402

TOL = study.TOL
REFERENCES = ("uniform", "learned")
REAL = {"rte": "France", "k": "Poland", "pegase": "Europe"}
GRIDS = (8, 16, 32, 64, 128)
SEEDS, NEW_SEEDS = 10, 20  # one in ten may miss the target
PER_DECADE, MOST_COPIES = 8, 10**9
STEPS, MIDDLE = range(8, 15), 10  # products per cycle: m / 2^(j/2)
MOST_PRODUCTS = 6000  # for GMRES
DRAWS = 10
ELIMINATED, RANDOM = "negative diagonals eliminated", "random injections"  # the checks after the run
AS_GIVEN, DEFINITE = "as given", "without a negative reactance"
OTHER_INJECTIONS = ("case1354_pegase", "case2000_goc", "case2383wp_k", "case5658_epigrids", "case8387_pegase")


# ------------------------------------------------------------------- systems
def cases(folder: Path) -> list[Path]:
    """PGLib's base cases above 1000 buses, by size."""
    size = {path: int(re.search(r"case(\d+)", path.name)[1]) for path in folder.glob("pglib_opf_case*.m")}
    return sorted((path for path in size if size[path] > 1000), key=lambda path: (size[path], path.name))


def source(path: Path) -> str:
    return REAL.get(path.stem.rsplit("_", 1)[1], "synthetic")


def network(path: Path) -> tuple[sp.csr_array, np.ndarray, int]:
    """Matrix and injections of the DC power flow, and the number of branches with a negative reactance."""
    case = pf.load_matpower(path)
    live = case.branch[case.branch[:, 10] > 0]
    if (live[:, 3] == 0.0).any():
        raise ValueError(f"{path.name}: a branch in service has no reactance")
    _, pv, pq = bus_types(case)
    free, index = np.r_[pv, pq], case._bus_index()
    B, shift = make_bdc(case)
    demand = case.bus[:, 2] + case.bus[:, 4]  # loads and shunt conductances
    supply = np.zeros(case.n_bus)
    for g in case.gen[case.gen[:, 7] > 0]:
        supply[index[g[0]]] += g[1]
    p = (supply * demand.sum() / supply.sum() - demand) / case.base_mva - shift
    return B[free][:, free].tocsr(), p[free], int((live[:, 3] < 0.0).sum())


def grid(side: int) -> tuple[sp.csr_array, np.ndarray, int]:
    case = pf.grid_case(side, side)
    _, pv, pq = bus_types(case)
    free = np.r_[pv, pq]
    return make_bdc(case)[0][free][:, free].tocsr(), np.random.default_rng(0).standard_normal(free.size), 0


def eliminate(A: sp.csr_array, b: np.ndarray) -> tuple[sp.csr_array, np.ndarray]:
    """The same system without the buses whose diagonal entry is not positive (exact elimination)."""
    out = A.diagonal() <= 0.0
    factor = A[~out][:, out] @ sp.csr_array(np.linalg.inv(A[out][:, out].toarray()))
    return (A[~out][:, ~out] - factor @ A[out][:, ~out]).tocsr(), b[~out] - factor @ b[out]


def negative_eigenvalues(A: sp.csr_array) -> int:
    """Their number, by Sylvester's law of inertia: the negative pivots of a symmetric elimination."""
    lu = splu(sp.csc_array(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    if (lu.perm_r != lu.perm_c).any():
        raise RuntimeError("the elimination was not symmetric")
    return int((lu.U.diagonal() < 0.0).sum())


def prepare(name: str, A: sp.csr_array, b: np.ndarray) -> dict:
    """The system scaled by its diagonal, its factors and the products that GMRES takes."""
    A = A.copy()
    A.eliminate_zeros()
    d = 1.0 / np.sqrt(np.abs(A.diagonal()))
    D = sp.dia_array((d, 0), A.shape)
    A, b, n = (D @ A @ D).tocsr(), d * b, b.size
    left, used = study.minres_steps(A, b[:, None], np.array([min(n, MOST_PRODUCTS)]), TOL * norm(b), full=True)
    if norm(left) > 1.01 * TOL * norm(b):  # 1.01 for rounding
        raise RuntimeError(f"{name}: GMRES did not converge")
    return {"name": name, "A": A, "b": b, "n": n, "lu": splu(sp.csc_array(A)), "gmres": int(used[0]),
            "product_s": (2 * A.nnz + 10 * n) / study.OPERATIONS_PER_SECOND, "direct_s": study.direct_solve_seconds(A)}


def condition_number(A: sp.csr_array) -> float:
    start = np.random.default_rng(0).standard_normal(A.shape[0])
    high = eigsh(A, k=1, v0=start, tol=1e-6, return_eigenvectors=False)[0]
    low = eigsh(sp.csc_array(A), k=1, sigma=0.0, v0=start, tol=1e-6, return_eigenvectors=False)[0]
    return float(abs(high / low))


# ------------------------------------------------------------------ the hybrid
def readout(x: np.ndarray, a: np.ndarray, copies: int, rng: np.random.Generator) -> np.ndarray:
    """Unbiased estimate of the real unit vector x from its interference with the unit vector a."""
    q = np.concatenate([(x + a) ** 2, (x - a) ** 2]) / 4.0
    counts = rng.multinomial(copies, q / q.sum())
    return (counts[: x.size] - counts[x.size:]) / (copies * a)


def solve(s: dict, reference: str, k: int, copies: int, rng: np.random.Generator, limit: int) -> tuple:
    """Products and calls of one hybrid solve from x = 0, and whether it reached the tolerance within ``limit``."""
    A, lu, n, r = s["A"], s["lu"], s["n"], s["b"]
    start, products, calls, shape = norm(r), 0, 0, np.zeros(n)
    while products < limit:
        x = lu.solve(r)
        length = norm(x)
        known = shape / calls if reference == "learned" and calls else np.full(n, 1.0 / n)
        z = readout(x / length, np.sqrt(0.5 / n + 0.5 * known), copies, rng)
        steps = np.array([min(k, limit - products - 1)])
        left, used = study.minres_steps(A, (r - length * (A @ z))[:, None], steps, TOL * start, full=True)
        products, calls, before, r = products + 1 + int(used[0]), calls + 1, r, left[:, 0]
        if norm(r) <= TOL * start:
            return products, calls, True
        if norm(r) > 1e12 * start:
            break
        if reference == "learned":
            correction = lu.solve(before - r)  # in a real solve the classical part has it
            shape += (correction / norm(correction)) ** 2
    return limit, calls, False


def measure(s: dict, reference: str, k: int, copies: int, seeds: int, kind: int) -> dict:
    """Mean cost of one setting. It stops as soon as too many solves have missed the target.

    Every solve has random numbers of its own, which depend on nothing but the setting and its seed.
    """
    key = [zlib.crc32(f"{s['name']} {reference}".encode()), k, copies, kind]
    done, missed, may_miss = [], 0, seeds // 10
    while len(done) < seeds and missed <= may_miss:
        rng = np.random.default_rng([*key, len(done)])
        done.append(solve(s, reference, k, copies, rng, s["gmres"] // 2))
        missed += not done[-1][2]
    products, calls, converged = np.mean(done, axis=0)
    return {"reference": reference, "products_per_cycle": k, "copies_per_call": copies, "solves": len(done),
            "converged": converged, "meets_target": missed <= may_miss, "products": products, "calls": calls,
            "copies": calls * copies}


# ---------------------------------------------------------------- the estimate
def slow_modes(s: dict, k: int) -> dict:
    """What k products leave of a white error, and what each reference state makes of the read-out noise."""
    n, error, residual = s["n"], np.zeros(s["n"]), 0.0
    for draw in range(DRAWS):
        g = np.random.default_rng([7, draw]).standard_normal(n)
        left = study.minres_steps(s["A"], (s["A"] @ g)[:, None], np.array([k]), 0.0, full=True)[0][:, 0]
        error += s["lu"].solve(left) ** 2 / DRAWS
        residual += float(left @ left) / DRAWS
    share = error / error.sum()
    crowding = n * float(share @ share) / (1.0 + 2.0 / DRAWS)  # 1 if spread evenly; the last factor is for few draws
    return {"slow_modes": float(error.sum()), "residual": residual, "price_uniform": 0.5 * (1.0 + max(crowding, 1.0)),
            "price_learned": 0.5 * (1.0 + float(np.sum(share**2 / (0.5 / n + 0.5 * share))))}


def estimate(s: dict, k: int, modes: dict, reference: str) -> tuple[float, float]:
    """Copies per call and in total that should reach the target with k products per cycle."""
    start = (norm(s["lu"].solve(s["b"])) / (TOL * norm(s["b"]))) ** 2
    calls = np.arange(1, max(1, (s["gmres"] // 2) // (k + 1)) + 1)
    noise = modes[f"price_{reference}"] * modes["slow_modes"]
    per_call = np.exp((math.log(start) + (calls - 1) * math.log(noise) + math.log(modes["residual"])) / calls)
    best = int(np.argmin(calls * per_call))
    return float(per_call[best]), float(calls[best] * per_call[best])


# ------------------------------------------------------------------ the study
def least_copies(s: dict, reference: str, k: int, guess: float) -> tuple[list[dict], dict | None]:
    """The smallest N = 10^(i/8) that meets the target with k products per cycle, and every setting tried."""
    tried: dict[int, dict] = {}

    def meets(i: int) -> bool:
        if i not in tried:
            tried[i] = measure(s, reference, k, round(10 ** (i / PER_DECADE)), SEEDS, 0)
        return tried[i]["meets_target"]

    first, last = PER_DECADE, round(PER_DECADE * math.log10(MOST_COPIES))
    high = min(max(round(PER_DECADE * math.log10(guess)), first), last)
    low, step = high, 1
    while not meets(high):
        if high == last:
            return list(tried.values()), None
        low, high, step = high, min(high + step, last), 2 * step
    if low == high:  # the guess was enough
        low, step = high - 1, 1
        while low >= first and meets(low):
            low, high, step = low - step, low, 2 * step
        low = max(low, first - 1)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if meets(middle) else (middle, high)
    return list(tried.values()), tried[high]


def per_cycle(s: dict, j: int) -> int:
    return max(1, round(s["gmres"] / 2 ** (j / 2)))


def sweep(s: dict, reference: str, modes: dict[int, dict]) -> tuple[list[dict], dict, float]:
    """All settings tried, the reported one and the estimate of the copies."""
    rows, found, steps = [], {}, list(STEPS)

    def look(j: int) -> None:
        k = per_cycle(s, j)
        if k in found:
            return
        if k not in modes:
            modes[k] = slow_modes(s, k)
        per_call, total = estimate(s, k, modes[k], reference)
        tried, best = least_copies(s, reference, k, per_call)
        rows.extend(tried)
        found[k] = {"k": k, "estimate": total, "best": best, "copies": best["copies"] if best else math.inf}

    for j in steps:
        look(j)
    while True:
        at = min(found.values(), key=lambda f: f["copies"])["k"]
        if at == max(found) and steps[0] > 2:
            steps.insert(0, steps[0] - 1)
            look(steps[0])
        elif at == min(found) and at > 1:
            steps.append(steps[-1] + 1)
            look(steps[-1])
        else:
            break
    chosen = [(f["copies"], f["k"], f["best"]["calls"], f["best"]["copies_per_call"])
              for f in found.values() if f["best"]]
    heapq.heapify(chosen)
    while True:
        _, k, calls, copies = heapq.heappop(chosen)
        again = measure(s, reference, k, copies, NEW_SEEDS, 1)
        if again["meets_target"]:
            return rows, again, min(f["estimate"] for f in found.values())
        more = round(10 ** (round(PER_DECADE * math.log10(copies) + 1) / PER_DECADE))
        heapq.heappush(chosen, (calls * more, k, calls, more))


def one(name: str, origin: str, path: Path | None, side: int, check: str = "") -> dict:
    """One system by the rules. ``check`` names what is changed for a check after the run."""
    t0 = time.perf_counter()
    A, b, negative = network(path) if path else grid(side)
    changed: dict = {}
    if check:
        changed = {"check": check, "eliminated_buses": 0, "negative_eigenvalues_before": negative_eigenvalues(A)}
        if check == ELIMINATED:
            size = b.size
            A, b = eliminate(A, b)
            changed["eliminated_buses"] = size - b.size
        else:
            b = np.random.default_rng(0).standard_normal(b.size)
        changed["negative_eigenvalues"] = negative_eigenvalues(A)
    s = prepare(f"{name}, {check}" if check else name, A, b)
    kappa = condition_number(s["A"])
    head = {"system": name, **changed, "source": origin, "unknowns": s["n"], "nonzeros": s["A"].nnz,
            "negative_reactances": negative, "kappa": kappa, "gmres_products": s["gmres"],
            "sparse_lu_in_products": s["direct_s"] / s["product_s"]}
    modes, tried = {}, []
    for reference in REFERENCES:
        rows, best, expected = sweep(s, reference, modes)
        saved = (s["gmres"] - best["products"]) * s["product_s"]
        head |= {f"{reference}_{key}": value for key, value in (
            ("copies", best["copies"]), ("copies_per_call", best["copies_per_call"]), ("calls", best["calls"]),
            ("products_per_cycle", best["products_per_cycle"]), ("products", best["products"]),
            ("estimated_copies", expected), ("break_even_copy_s", saved / best["copies"]),
            ("break_even_query_s", saved / best["copies"] / kappa))}
        tried += [{"system": name, "unknowns": s["n"], **r} for r in rows]
    left = modes[per_cycle(s, MIDDLE)]
    head |= {key: left[key] for key in ("slow_modes", *(f"price_{reference}" for reference in REFERENCES))}
    return {"head": head, "sweep": tried, "seconds": time.perf_counter() - t0}


def points(rows: list[dict], key: str) -> list[tuple[str, float, float]]:
    """(real or synthetic, log10 unknowns, log10 of ``key``), with the snapshots of one grid merged."""
    groups: list[list[dict]] = []
    for r in sorted((r for r in rows if r["source"] != "grid"), key=lambda r: (r["source"], r["unknowns"])):
        same = groups and r["source"] != "synthetic" and r["source"] == groups[-1][0]["source"]
        if same and r["unknowns"] < 1.05 * groups[-1][0]["unknowns"]:
            groups[-1].append(r)
        else:
            groups.append([r])
    return [("synthetic" if g[0]["source"] == "synthetic" else "real",
             float(np.mean([math.log10(r["unknowns"]) for r in g])),
             float(np.mean([math.log10(r[key]) for r in g]))) for g in groups]


def slope(rows: list[tuple[str, float, float]]) -> tuple[float, float, float]:
    """Common slope of log copies in log unknowns with one intercept per group, and its 95 % interval."""
    kinds = sorted({kind for kind, _, _ in rows})
    X = np.array([[x, *(float(kind == other) for other in kinds)] for kind, x, _ in rows])
    y = np.array([y for *_, y in rows])
    fit = np.linalg.lstsq(X, y, rcond=None)[0]
    free = len(y) - X.shape[1]
    error = math.sqrt(float(np.sum((y - X @ fit) ** 2)) / free * np.linalg.inv(X.T @ X)[0, 0])
    half = student.ppf(0.975, free) * error
    return float(fit[0]), float(fit[0] - half), float(fit[0] + half)


def verdict(low: float, high: float) -> str:
    return "grows" if low > 0.0 else "holds" if high < 0.5 else "undecided"


def fits(rows: list[dict], networks: str, keys: tuple[str, ...]) -> list[dict]:
    out = []
    for key in keys:
        every = points(rows, key)
        for group in ("all", "real", "synthetic"):
            some = [p for p in every if group in ("all", p[0])]
            s, low, high = slope(some)
            y = np.array([p[2] for p in some])
            out.append({"networks": networks, "quantity": key, "points": group, "count": len(some), "slope": s,
                        "low": low, "high": high, "verdict": verdict(low, high) if key.endswith("copies") else "",
                        "mean": 10 ** y.mean(), "least": 10 ** y.min(), "most": 10 ** y.max()})
    return out


def summary(out: Path) -> list[dict]:
    """The slopes, from the files of the run and of the checks."""
    copies = tuple(f"{reference}_copies" for reference in REFERENCES)
    rows = study.read(out / "pglib_networks.csv")
    table = fits(rows, AS_GIVEN, copies)
    if (out / "pglib_checks.csv").exists():
        new = {r["system"]: r for r in study.read(out / "pglib_checks.csv") if r["check"] == ELIMINATED}
        table += fits([new.get(r["system"], r) for r in rows], ELIMINATED, copies)
        table += fits([r for r in rows if r["system"] not in new], DEFINITE, (*copies, "learned_break_even_query_s"))
    return table


def figure(out: Path, path: Path, close: bool = True):
    """Copies that halve GMRES's products with (a) the uniform and (b) the learned reference; (c) classical work."""
    import matplotlib.pyplot as plt

    rows = study.read(out / "pglib_networks.csv")
    grids, nets = [r for r in rows if r["source"] == "grid"], [r for r in rows if r["source"] != "grid"]
    new = {r["system"]: r for r in study.read(out / "pglib_checks.csv") if r["check"] == ELIMINATED}
    slopes = {r["quantity"]: r for r in study.read(out / "pglib_fit.csv")
              if r["networks"] == AS_GIVEN and r["points"] == "all"}
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    blue, orange, purple, gray, ink = "#0072B2", "#B34700", "#7a5195", "#6b6b6b", "#222222"
    small = {"fontsize": 8, "va": "center"}
    fig = plt.figure(figsize=(7.2, 3.3))
    a = fig.add_axes([0.075, 0.15, 0.255, 0.72])
    b = fig.add_axes([0.375, 0.15, 0.255, 0.72])
    c = fig.add_axes([0.735, 0.15, 0.255, 0.72])

    def dots(ax, some: list[dict], key: str, color: str, size: float = 16) -> None:
        for real in (False, True):
            r = [r for r in some if (r["source"] != "synthetic") == real]
            ax.scatter([q["unknowns"] for q in r], [q[key] for q in r], s=size, color=color, zorder=3,
                       facecolor=color if real else "white", linewidth=1.0)

    # (a) and (b) copies
    for ax, reference, color in ((a, "uniform", orange), (b, "learned", blue)):
        level = [r[f"{reference}_copies"] for r in grids]
        ax.axhspan(min(level), max(level), color="#dddddd", zorder=0, lw=0)
        ax.text(1.05e5, 7.9e3, "square grids", color=gray, ha="right", **small)
        ax.set_ylim(4.5e3, 1.3e6)
        ax.set_yscale("log")
        ax.set_yticks([1e4, 1e5, 1e6], ["10k", "100k", "1M"])
        r = slopes[f"{reference}_copies"]
        ax.text(1150, 6.8e5, f"copies $\\propto n^{{{r['slope']:.2f}}}$\n({r['low']:.2f} to {r['high']:.2f})".replace(
            "(-", "(\u2212"), color=color, **small)
    dots(a, nets, "uniform_copies", orange)
    for y, face, text in ((3.4e5, orange, "real grids"), (2.3e5, "white", "synthetic")):
        a.scatter(1300, y, s=16, facecolor=face, edgecolor=orange, linewidth=1.0)
        a.text(1600, y, text, color=ink, **small)
    dots(b, [r for r in nets if r["system"] not in new], "learned_copies", blue)
    for r in (r for r in nets if r["system"] in new):
        after = new[r["system"]]["learned_copies"]
        b.plot([r["unknowns"]] * 2, [r["learned_copies"], after], color=purple, lw=0.7, alpha=0.5, zorder=1)
        b.scatter(r["unknowns"], r["learned_copies"], marker="x", s=18, color=purple, linewidth=1.1, zorder=3)
        b.scatter(r["unknowns"], after, marker="_", s=30, color=purple, linewidth=1.3, zorder=4)
    for y, marker, size, text in ((3.0e5, "x", 18, "negative\nreactances"),
                                  (1.35e5, "_", 30, "their buses\neliminated")):
        b.scatter(1.3e4, y, marker=marker, s=size, color=purple, linewidth=1.2)
        b.text(1.65e4, y, text, color=purple, **small)
    a.set_ylabel("Copies of |x\u27e9 that halve\nGMRES's products")
    b.set_yticklabels([])
    a.set_title("(a) Uniform reference: grows")
    b.set_title("(b) Learned reference: level")

    # (c) classical work
    dots(c, nets, "gmres_products", gray, 12)
    dots(c, nets, "learned_products", blue, 12)
    dots(c, nets, "sparse_lu_in_products", ink, 12)
    c.set_yscale("log")
    c.set_ylim(1, 1e4)
    c.set_yticks([1, 10, 100, 1000, 10_000], ["1", "10", "100", "1k", "10k"])
    for x, y, text, color in ((1.05e5, 6.5e3, "GMRES", gray), (1.05e5, 1.1e2, "classical half\nof the hybrid", blue),
                              (1.05e5, 2.4, "sparse LU,\nwhole solve", ink)):
        c.text(x, y, text, color=color, ha="right", **small)
    c.set_ylabel("Work in products with A")
    c.set_title("(c) Sparse LU needs far less")
    for ax in (a, b, c):
        ax.set_xscale("log")
        ax.set_xlim(1000, 1.1e5)
        ax.set_xticks([1e3, 1e4, 1e5], ["1k", "10k", "100k"])
        ax.set_xlabel("Unknowns of the network")
        ax.minorticks_off()
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if close:
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pglib", type=Path, help="folder of PGLib-OPF v23.07 with the files pglib_opf_case*.m")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--parts", nargs="*", choices=["run", "checks"], default=["run", "checks"],
                        help="none: only the fits and the figure, from the files in --out")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    run = [(f"grid {side}x{side}", "grid", None, side) for side in GRIDS]
    checks = []
    for path in cases(args.pglib):
        name = path.stem.removeprefix("pglib_opf_")
        try:
            negative = network(path)[2]
        except ValueError as error:
            print(f"left out: {error}")
            continue
        run.append((name, source(path), path, 0))
        if negative:
            checks.append((name, source(path), path, 0, ELIMINATED))
        if name in OTHER_INJECTIONS:
            checks.append((name, source(path), path, 0, RANDOM))
    checks.sort(key=lambda job: job[4])
    wanted = (run if "run" in args.parts else []) + (checks if "checks" in args.parts else [])
    results = {}
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(one, *job): job for job in reversed(wanted)}  # large networks first
        for job in as_completed(jobs):
            results[jobs[job]] = job.result()
            h = results[jobs[job]]["head"]
            print(f"{h['system']:20s} n {h['unknowns']:6d}  GMRES {h['gmres_products']:5d} products, sparse LU "
                  f"{h['sparse_lu_in_products']:4.1f}; copies: uniform {h['uniform_copies']:9.3g} (estimate "
                  f"{h['uniform_estimated_copies']:.3g}), learned {h['learned_copies']:9.3g} (estimate "
                  f"{h['learned_estimated_copies']:.3g})  {h.get('check', '')} ({results[jobs[job]]['seconds']:.0f} s)",
                  flush=True)
    if "run" in args.parts:
        write_csv(args.out / "pglib_networks.csv", study.short([results[job]["head"] for job in run]))
        write_csv(args.out / "pglib_sweep.csv", study.short([r for job in run for r in results[job]["sweep"]]))
    if "checks" in args.parts:
        write_csv(args.out / "pglib_checks.csv", study.short([results[job]["head"] for job in checks]))
    table = summary(args.out)
    write_csv(args.out / "pglib_fit.csv", study.short(table))
    for r in table:
        print(f"{r['networks']:30s} {r['quantity']:26s} {r['points']:9s} {r['count']:2d} points: slope "
              f"{r['slope']:.2f} ({r['low']:.2f} to {r['high']:.2f}) {r['verdict']:9s} mean {r['mean']:.3g} "
              f"({r['least']:.3g} to {r['most']:.3g})")
    if (args.out / "pglib_checks.csv").exists():
        figure(args.out, args.out / "pglib_copies.png")


if __name__ == "__main__":
    main()
