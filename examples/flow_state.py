"""Does a quantum solver reach the state of the line flows in about sqrt(kappa) queries?

Run from the repository root with a copy of PGLib-OPF v23.07
(git clone https://github.com/power-grid-lib/pglib-opf):

    python examples/flow_state.py PGLIB_DIR [--out DIR] [--jobs N]

It takes about half a minute on two cores.

one_line_flow.py counts sqrt(kappa) ln(2 sqrt(2) / e) queries for the state of the flows, whose amplitude on a line is
the flow times the square root of the reactance. This script tests the reason for that count on the same 44 networks.

Reason. Wang (arXiv:1311.1851, Section 3.2) states that these flows solve a system with the square root of the
condition number of the Laplacian system. Here the system is also scaled by the diagonal D of the Laplacian L, and the
queries are counted. A is the incidence matrix, W holds the weights 1 / x and p the injections.

1. Kirchhoff's current law reads M'g = D^-1/2 p with M = W^1/2 A D^-1/2. The flows g = W^1/2 A theta lie in the range
   of M, so they are its minimum-norm solution.
2. M'M = D^-1/2 L D^-1/2 = S, so the singular values of M are the square roots of the eigenvalues of S.
3. Number the ends of a line 0 and 1. U takes bus i to the sum of |line, end> / sqrt(x d_i) over the line ends at i,
   which is one query. V takes a line to (|line, 0> - |line, 1>) / sqrt(2) and needs no data. Both are isometries,
   and V'U = M / sqrt(2).
4. The solver of Dalzell (arXiv:2406.12086, Section 2, Equations 6 and 22) takes a matrix B with a norm of at most 1
   and a right-hand side in its range. It reaches the minimum-norm solution to a trace distance e in
   2 ceil(c ln(2 sqrt(2) / e) / 2) queries, where 1 / c is the smallest nonzero singular value of B. For
   B = M' / sqrt(2) that is c = sqrt(2 / l) with the smallest nonzero eigenvalue l of S.

Negative reactances. Buses whose diagonal entry is not positive are eliminated, as in one_line_flow.py. Connected ones
form one element together with all their branches. If its block of the Laplacian has no negative eigenvalue, the block
is E'E and E takes the place of these lines in M. In step 3, sqrt(2) becomes the largest norm that an E has once its
columns are scaled to one, and V needs the data of the element, so every use of M takes a second query. A network with
an element that has a negative eigenvalue is not covered.

What is tested, with e = 0.001:

* The identities of steps 1 to 3. The run stops if one of them does not hold.
* The solver. Its polynomial is applied to the matrix itself, which gives the state that a quantum computer without
  noise would prepare. Reported are the trace distance after the uses of M in step 4, the probability that an attempt
  fails, and the fewest uses that would have been enough.
* The count for one line with an error of 1 %, if the line is read out directly and every use of the state takes the
  queries of step 4. The count of one_line_flow.py is lower, because it takes sqrt(kappa) and grants each line its
  best amplitude.

As there, the norm of the solution is taken as known and the state of the injections as given.

Writes flow_state.csv to benchmarks/one_line_flow, or into the folder given with --out.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from numpy.linalg import norm  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import one_line_flow as line_study  # noqa: E402
from feedback_refinement import write_csv  # noqa: E402
from one_line_flow import OUT, pglib, study  # noqa: E402

ERROR = 1e-3  # trace distance to the state of the flows
TINY = 1e-9  # an eigenvalue below this share of the largest one is rounding


def elements(s: dict) -> dict:
    """The network without the eliminated buses, as M = V' U with one block of rows per element.

    ``U`` takes a bus to the ends of the elements at it, and ``V`` takes a row of M to the ends of its element. The
    square root of 2 of step 3 stays with ``V``, whose norm is ``norm``. The lines come first, one row each.
    """
    n, i, j, y = s["p"].size, s["i"], s["j"], s["y"]
    out = np.bincount(i, y, n) + np.bincount(j, y, n) <= 0.0
    touch, inner = out[i] | out[j], out[i] & out[j]
    line, p = np.flatnonzero(~touch), s["p"].copy()
    m = line.size
    bus, size = [i[line], j[line]], [np.sqrt(np.abs(y[line]))] * 2
    rows, ends, values = [np.r_[:m, :m]], [np.arange(2 * m)], [np.repeat([1.0, -1.0], m)]
    graph = sp.coo_array((np.ones(inner.sum()), (i[inner], j[inner])), (n, n))
    group = connected_components(graph, directed=False)[1]
    owner = np.where(out[i], group[i], group[j])
    covered, groups, largest, row, end = bool((y[line] > 0.0).all()), 0, 2.0, m, 2 * m
    for k in np.unique(owner[touch]):
        some = np.flatnonzero(touch & (owner == k))
        buses, place = np.unique(np.r_[i[some], j[some]], return_inverse=True)
        C = np.zeros((some.size, buses.size))
        C[np.arange(some.size), place[:some.size]] = 1.0
        C[np.arange(some.size), place[some.size:]] = -1.0
        K, inside = C.T @ (y[some, None] * C), out[buses]
        F = K[np.ix_(~inside, inside)] @ np.linalg.inv(K[np.ix_(inside, inside)])
        K = K[np.ix_(~inside, ~inside)] - F @ K[np.ix_(inside, ~inside)]
        here = buses[~inside]
        p[here] -= F @ p[buses[inside]]
        w, Q = np.linalg.eigh((K + K.T) / 2.0)
        if here.size < 2 or np.abs(w).max() < TINY * np.abs(y[some]).max():
            continue  # nothing flows through a dead end
        covered &= w.min() > -TINY * np.abs(w).max()
        keep = w > TINY * np.abs(w).max()
        E = np.sqrt(w[keep])[:, None] * Q[:, keep].T
        length = norm(E, axis=0)
        largest = max(largest, norm(E / length, 2) ** 2)
        bus.append(here)
        size.append(length)
        rows.append(np.repeat(np.arange(row, row + E.shape[0]), here.size))
        ends.append(np.tile(np.arange(end, end + here.size), E.shape[0]))
        values.append((E / length).ravel())
        groups, row, end = groups + 1, row + E.shape[0], end + here.size
    bus, size = (np.cumsum(~out) - 1)[np.concatenate(bus)], np.concatenate(size)
    root = np.sqrt(np.bincount(bus, size**2))
    U = sp.csr_array((size / root[bus], (np.arange(end), bus)), (end, root.size))
    V = sp.csr_array((np.concatenate(values), (np.concatenate(ends), np.concatenate(rows))), (end, row))
    return {"U": U, "V": V, "M": (V.T @ U).tocsr(), "root": root, "p": p[~out], "kept": ~out, "line": line,
            "norm": math.sqrt(largest), "groups": groups, "covered": covered}


def uses_of_m(c: float, error: float = ERROR) -> int:
    """Those of step 4 for a smallest nonzero singular value of 1 / c."""
    return 2 * math.ceil(c * math.log(2.0 * math.sqrt(2.0) / error) / 2.0)


def solve(M, b: np.ndarray, g: np.ndarray, bound: float, low: float, error: float = ERROR) -> dict:
    """The solver of step 4 for (M' / bound) z = b, whose minimum-norm solution is proportional to g.

    With b and g of length one and t the norm of the solution, it reflects the vector (0, 1) about the kernel of
    G = (1 - a a') diag(M' / bound, 1 / t), a = (b, 1) / sqrt(2). The exact reflection gives (g, 0). The solver uses a
    polynomial in G'G in its place, and a Chebyshev recurrence follows it step by step. An attempt fails with the
    probability that is missing from the first part of the result.
    """
    t = bound * norm(g) / norm(b)
    b, g = b / norm(b), g / norm(g)
    B, gap = (M.T / bound).tocsr(), math.sqrt(low) / bound
    Bt, edge = B.T.tocsr(), (1.0 + gap**2) / (1.0 - gap**2)

    def step(z: np.ndarray, rest: float) -> tuple[np.ndarray, float]:  # uses M twice, in G and in G'
        u, v = B @ z, rest / t
        along = (b @ u + v) / 2.0
        scale = 2.0 / (1.0 - gap**2)
        return edge * z - scale * (Bt @ (u - along * b)), edge * rest - scale * (v - along) / t

    enough, fewest = uses_of_m(1.0 / gap, error), None
    old, new = (np.zeros(g.size), 1.0), step(np.zeros(g.size), 1.0)
    for degree in range(1, enough // 2 + 1):
        if degree > 1:
            z, rest = step(*new)
            old, new = new, (2.0 * z - old[0], 2.0 * rest - old[1])
        square = new[0] @ new[0]
        distance = math.sqrt(max(0.0, 1.0 - (new[0] @ g) ** 2 / square))
        if fewest is None and distance <= error:
            fewest = 2 * degree
    leak = 1.0 / math.cosh(degree * math.acosh(edge))  # the largest value of the filter away from the kernel
    return {"uses_of_m": enough, "fewest_uses": fewest, "trace_distance": distance,
            "failure_probability": 1.0 - (2.0 * leak / (1.0 + leak)) ** 2 * square}


def line_queries(s: dict, e: dict, theta: np.ndarray, length: float, c: float) -> float:
    """Queries for the flow on the cheapest line, read out directly, to an error of 1 % of itself."""
    place, line = np.cumsum(e["kept"]) - 1, e["line"]
    line = line[line_study.in_loops(s["p"].size, s["i"], s["j"])[line]]
    y = s["y"][line]
    value = np.sqrt(y) * (theta[place[s["i"][line]]] - theta[place[s["j"][line]]]) / length  # the amplitude
    wanted = line_study.ERROR * np.abs(value - np.sqrt(y) * s["shift"][line] / length)
    with np.errstate(divide="ignore", invalid="ignore"):
        uses = 2.0 * math.pi * np.sqrt(1.0 - np.minimum(value**2, 1.0)) / wanted
        return float(np.nanmin(uses * c * np.log(2.0 * math.sqrt(2.0) / wanted)))


def one(name: str, path: Path) -> dict:
    s = line_study.network(path)
    e = elements(s)
    out = {"system": name, "buses": s["p"].size, "negative_reactances": s["negative"],
           "elements_eliminated": e["groups"], "covered": int(e["covered"])}
    if not e["covered"]:
        return out
    q, M = line_study.scaled(s), e["M"]
    theta, b = line_study.angles(q, e["p"][:, None])[:, 0], e["p"] / e["root"]
    g, c = M @ (e["root"] * theta), e["norm"] / math.sqrt(q["low"])
    identity = sp.dia_array((np.ones(b.size), 0), (b.size, b.size))
    off = [np.abs(A).max() for A in (e["U"].T @ e["U"] - identity, M.T @ M - q["S"])]
    if max(*off, norm(M.T @ g - b) / norm(b)) > TINY:
        raise RuntimeError(f"{name}: an identity of steps 1 to 3 does not hold")
    r = solve(M, b, g, e["norm"], q["low"])
    per_line = line_queries(s, e, theta, norm(g), c) * (2 if e["groups"] else 1)
    return out | {"smallest_eigenvalue": q["low"], "largest_eigenvalue": q["high"], "norm_of_v": e["norm"], **r,
                  "counted_uses": math.sqrt(q["high"] / q["low"]) * math.log(2.0 * math.sqrt(2.0) / ERROR),
                  "line_queries": per_line, "line_query_s": study.direct_solve_seconds(s["A"]) / per_line}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pglib", type=Path, help="folder of PGLib-OPF v23.07 with the files pglib_opf_case*.m")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for path in pglib.cases(args.pglib):
        try:
            pglib.network(path)
        except ValueError as error:
            print(f"left out: {error}")
            continue
        jobs.append((path.stem.removeprefix("pglib_opf_"), path))
    done = {}
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        running = {pool.submit(one, *job): job for job in reversed(jobs)}  # large networks first
        for job in as_completed(running):
            done[running[job]] = job.result()
    rows = [done[job] for job in jobs]
    keys = max((list(r) for r in rows), key=len)
    write_csv(args.out / "flow_state.csv", study.short([{key: r.get(key) for key in keys} for r in rows]))
    show(rows)


def show(rows: list[dict]) -> None:
    good = [r for r in rows if r["covered"]]
    print(f"covered: {len(good)} of {len(rows)} networks; not covered:",
          ", ".join(r["system"] for r in rows if not r["covered"]) or "none")
    for key in ("uses_of_m", "trace_distance", "failure_probability"):
        print(f"{key:20s} {min(r[key] for r in good):.3g} to {max(r[key] for r in good):.3g}")
    share = [100.0 * r["fewest_uses"] / r["uses_of_m"] for r in good]
    print(f"needed: {min(share):.0f} to {max(share):.0f} % of the uses of M in step 4")
    for label, some in (("without", [r for r in good if not r["elements_eliminated"]]),
                        ("with", [r for r in good if r["elements_eliminated"]])):
        more = [r["uses_of_m"] / r["counted_uses"] for r in some] or [math.nan]
        print(f"{len(some)} networks {label} negative reactances: {min(more):.4f} to {max(more):.4f} times the uses "
              "that one_line_flow.py counts")
    print(f"with negative reactances sqrt(2) becomes at most {max(r['norm_of_v'] for r in good):.3f} in step 4")
    late = [line_study.CYCLE_S / r["line_query_s"] for r in good]
    print(f"one line with 1 % error: at least {math.floor(min(late))} times as long as sparse LU, at one cycle per "
          "query")


if __name__ == "__main__":
    main()
