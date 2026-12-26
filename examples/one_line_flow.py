"""Can a quantum solver beat sparse LU when only one line flow is wanted?

Run from the repository root with a copy of PGLib-OPF v23.07
(git clone https://github.com/power-grid-lib/pglib-opf) and matplotlib:

    python examples/one_line_flow.py PGLIB_DIR [--out DIR] [--parts run measure] [--jobs N]

It takes about 5 minutes on four cores.

hhl_krylov.py reads whole solutions out of a quantum solver and does not beat sparse
LU. One number is cheaper to read: with T uses of the circuit that prepares a state,
amplitude estimation finds one of its amplitudes with an error that falls as 1 / T
(Brassard et al., doi 10.1090/conm/305/05215), and sampling only as 1 / sqrt(T). This
script counts what the flow on one line of a DC power flow would take.

Rules, written before any count on a network of the study:

* System. The DC power flow L theta = p of hhl_krylov_pglib.py on the same 44 cases of
  PGLib-OPF v23.07, 1354 to 78,484 buses. Buses whose diagonal entry is not positive are
  eliminated first, which is exact. The system is scaled by its diagonal,
  S = D^-1/2 L D^-1/2, and kappa is the condition number of S without its zero.
* Number wanted. The flow on one line, with an error of 1 % of that flow.
* Lines. Every line or transformer in a loop, with parallel ones taken as one. A line in
  no loop carries the sum of the injections behind it and needs no solver. Lines at an
  eliminated bus are left out. Every count below is judged by the cheapest line of a
  network. The median over its lines is reported too.
* Read-outs. The flow is an inner product c L^-1 p, where c belongs to the line. A quantum
  computer reads it as the amplitude a = flow / (length x length) between two states. The
  solver can work on the injections (the state holds the angles), on the line (its PTDF
  row) or half on each. The third state holds the flows, each times the square root of its
  reactance. Three networks keep 2 to 4 negative eigenvalues, and there it is defined with
  their absolute values.
* Uses. T uses of a state leave a standard deviation of at least sqrt(1 - a^2) / (2 T) in
  a, the Heisenberg limit (Giovannetti et al., doi 10.1103/PhysRevLett.96.010401).
* Queries. One query reads the whole network once, in superposition. There are three
  counts, from what exists to what these read-outs cannot beat:
  - known: the state of the flows from the solver of Dalzell (arXiv:2406.12086) in
    sqrt(kappa) ln(2 sqrt(2) / e) queries for an error e of a. The square root is there
    because this state solves a system with the weighted incidence matrix. It is read by
    canonical amplitude estimation in 2 pi sqrt(1 - a^2) / e uses, which is right in at
    least 81 % of the runs.
  - scaling: the state of the flows at the Heisenberg limit in sqrt(ET) queries per use,
    where ET is the escape time of the flow. A quantum walk prepares the flow from one
    source in O(sqrt(ET) (1 / e + log)) steps (Apers and Piddock, arXiv:2211.16379,
    Theorem 2). Any injections are granted here, and constants, 1 / e and logarithms are
    set to one.
  - limit: the fewest uses of the three read-outs at the Heisenberg limit, with one query
    per use.
  All of them favour the quantum computer. The lengths, the state of the line and the
  loading of the injections cost nothing.
* Classical references. For a new network, one sparse LU factorization and solve in the
  operations of hhl_krylov.py, at one per nanosecond. It gives all flows. For the same
  line with new injections, a product with its stored PTDF row, 2 n operations.
* Break-even time. The classical time divided by the queries is what one query may take.
* Marks. One cycle of quantum error correction takes about 1 us (arXiv:2602.09696), and no
  query is faster. A look-up among m lines takes log2(m) layers of gates in the fastest
  circuits known (Jaques and Rattew, arXiv:2305.10310), so log2(m) cycles is a second mark.
* What counts as an answer. Yes, if the known count leaves at least 1 us per query on any
  of the 44 networks. No, if even the scaling leaves less on all of them. Otherwise it is
  open, and the networks that pass are named. The limit gives the size below which no
  better algorithm of this kind can help. The same is reported for the second mark, for
  the stored row, and for a number with a = 1 / sqrt(2) in place of a line flow, where 1 %
  takes 50 uses.
* Size. The queries and the break-even times are fitted over the number of buses as in
  hhl_krylov_pglib.py, with snapshots of one grid merged.

What was known before the first run. Sizes, condition numbers and the work of sparse LU
had been computed for the 44 networks, but no flow, amplitude or count.

Trial runs on ten systems outside the study, the PGLib cases with 118 to 793 buses. The
known count was 1.8e5 to 1.5e6 queries and left 3 to 66 ps per query. The scaling was 760
to 6700 and left 0.5 to 17 ns, the limit 119 to 286 and left 14 to 145 ns.

Expected: the known count stays short of 1 us by a factor of 100 or more on every network.
The scaling stays short on nearly all, and the largest network may come close, because the
work of LU grows faster than the queries. The limit passes above some thousand buses. With
the stored row nothing passes.

After the run. The scaling had been counted with sqrt(ET) times the square root of the norm
of S, in the trial runs too. That factor is 1.4 on most networks and not in the rules. It
was corrected and everything was run again. No answer changed. The square root in the known
count is a result of Wang (arXiv:1311.1851, Section 3.2), which this text did not say at
first. flow_state.py tests it. Three checks were added after the run:

* Low-fill LU does less than one operation per nanosecond, so --parts measure times KLU on
  one core, with its ordering.
* The known count is repeated with an error of 100 % of the flow.
* The marks are repeated for cycles of 1 ns. A cycle of 1.1 us has been measured
  (arXiv:2408.13687), and 1 us is the conservative case of arXiv:2602.09696. Its optimistic
  case is 1 ns.

Two results were added later. They follow from the same counts and need no new run:

* gap.csv holds the time of a quantum computer over that of sparse LU, at one cycle of
  1 us per query, for all networks, the models of real grids and the synthetic ones. The
  known count is taken as it is, with its uses at the Heisenberg limit, for a number with
  a = 1 / sqrt(2), and for one use alone. Several quantum computers can share the uses
  (arXiv:2405.14697), but the queries of one use run one after another.
* fit.csv also says at how many buses a time per query would reach 1 us if its trend went
  on: with the fitted slope, and the least within the interval of the slope. Both are left
  out if that interval includes zero.

Writes networks.csv (one row per network), lu_times.csv, verdicts.csv, gap.csv, fit.csv
and one_line_flow.png to benchmarks/one_line_flow, or into the folder given with --out.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from numpy.linalg import norm  # noqa: E402
from scipy.sparse.csgraph import breadth_first_order  # noqa: E402
from scipy.sparse.linalg import LinearOperator, eigsh, splu  # noqa: E402

from qtransient import powerflow as pf  # noqa: E402
from qtransient.powerflow.network import bus_types  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "one_line_flow"
sys.path.insert(0, str(HERE))
import hhl_krylov as study  # noqa: E402
import hhl_krylov_pglib as pglib  # noqa: E402
from feedback_refinement import write_csv  # noqa: E402

ERROR = 0.01  # of the line's own flow
CYCLE_S, FAST_CYCLE_S = 1e-6, 1e-9  # one cycle of quantum error correction, today and in an optimistic case
READOUTS = ("angles", "PTDF row", "flows")
COUNTS = ("known", "scaling", "limit")
CANONICAL = 4.0 * math.pi  # uses of canonical amplitude estimation for each one at the Heisenberg limit
BATCH = 64  # lines solved for at once


# ------------------------------------------------------------------- systems
def network(path: Path) -> dict:
    """The DC power flow A x = b of hhl_krylov_pglib.py, and L theta = p with its branches. Bus 0 is the reference."""
    A, b, negative = pglib.network(path)
    case = pf.load_matpower(path)
    ref, pv, pq = bus_types(case)
    place = np.full(case.n_bus, -1)
    place[np.r_[ref, pv, pq]] = np.arange(b.size + 1)
    live, index = case.branch[case.branch[:, 10] > 0], case._bus_index()
    i, j = (place[[index[int(bus)] for bus in live[:, end]]] for end in (0, 1))
    return {"A": A, "p": np.r_[-b.sum(), b], "negative": negative, "i": i, "j": j, "shift": np.deg2rad(live[:, 9]),
            "y": 1.0 / (live[:, 3] * np.where(live[:, 8] == 0.0, 1.0, live[:, 8])),
            "ends": [f"{int(a)}-{int(b)}" for a, b in live[:, :2]]}


def in_loops(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Which branches lie in a loop, with branches in parallel taken as one.

    Every pair of buses off a spanning tree gets a random label, and a pair on the tree the exclusive or of the
    labels whose loops run through it. A bridge of the network is left with zero.
    """
    pairs, which = np.unique(np.minimum(i, j) * n + np.maximum(i, j), return_inverse=True)
    u, v = pairs // n, pairs % n
    order, parent = breadth_first_order(sp.csr_array((np.ones(u.size), (u, v)), (n, n)), 0, directed=False)
    if order.size < n:
        raise ValueError("the network is not connected")
    child = np.where(parent[v] == u, v, np.where(parent[u] == v, u, -1))
    off = (child < 0) & (u != v)
    marks = np.random.default_rng(0).integers(1, 2**63, size=int(off.sum()))
    label = np.zeros(n, dtype=np.int64)
    np.bitwise_xor.at(label, u[off], marks)
    np.bitwise_xor.at(label, v[off], marks)
    for bus in order[:0:-1]:
        label[parent[bus]] ^= label[bus]
    return (off | ((child >= 0) & (label[child] != 0)))[which]


def scaled(s: dict) -> dict:
    """L theta = p with all buses, scaled by the diagonal: S (D^1/2 theta) = D^-1/2 p with S = D^-1/2 L D^-1/2.

    Buses whose diagonal entry is not positive are eliminated first.
    """
    n, m = s["p"].size, s["y"].size
    C = sp.csr_array((np.r_[np.ones(m), -np.ones(m)], (np.r_[:m, :m], np.r_[s["i"], s["j"]])), (m, n))
    L, p = (C.T @ sp.dia_array((s["y"], 0), (m, m)) @ C).tocsr(), s["p"]
    kept = L.diagonal() > 0.0
    if not kept.all():
        L, p = pglib.eliminate(L, p)
    root = np.sqrt(np.abs(L.diagonal()))
    grounded, D = L[1:, 1:].tocsc(), sp.dia_array((1.0 / root, 0), L.shape)
    q = {"kept": kept, "p": p, "root": root, "level": root / norm(root), "lu": splu(grounded),
         "S": (D @ L @ D).tocsr()}
    return q | spectrum(q, pglib.negative_eigenvalues(grounded))


def angles(q: dict, P: np.ndarray) -> np.ndarray:
    """L^-1 P for balanced injections P, with bus 0 at zero."""
    return np.concatenate([np.zeros_like(P[:1]), q["lu"].solve(P[1:])])


def centred(q: dict, X: np.ndarray) -> np.ndarray:
    """D^1/2 X without its part along the direction that S maps to zero (the same angle at every bus)."""
    X = q["root"][:, None] * X
    return X - q["level"][:, None] * (q["level"] @ X)


def spectrum(q: dict, negative: int) -> dict:
    """Largest and smallest absolute eigenvalue of S, leaving out the zero, and its negative eigenpairs."""
    n, root = q["root"].size, q["root"]
    start = np.random.default_rng(0).standard_normal(n)

    def inverse(x: np.ndarray) -> np.ndarray:
        x = x.ravel() - q["level"] * (q["level"] @ x.ravel())
        return centred(q, angles(q, (root * x)[:, None]))[:, 0]

    high = eigsh(q["S"], k=1, v0=start, tol=1e-8, return_eigenvectors=False)[0]
    low = 1.0 / eigsh(LinearOperator((n, n), matvec=inverse, dtype=float), k=1, v0=start, tol=1e-8,
                      return_eigenvectors=False)[0]
    values, vectors = np.empty(0), np.empty((n, 0))
    if negative:
        values, vectors = eigsh(q["S"], k=negative, which="SA", v0=start, tol=1e-10, maxiter=200 * n)
        if values.max() >= 0.0:
            raise RuntimeError("a negative eigenvalue was missed")
    return {"high": abs(high), "low": abs(low), "values": values, "vectors": vectors}


# ------------------------------------------------------------------ the counts
def readouts(s: dict, q: dict) -> dict:
    """The flow on every line that counts and, one row per read-out, the product of the lengths of the two vectors
    whose inner product it is. ``walk`` is the root of the escape time, ``worst`` that of the condition number."""
    use = q["kept"][s["i"]] & q["kept"][s["j"]] & in_loops(s["p"].size, s["i"], s["j"])
    place = np.cumsum(q["kept"]) - 1
    i, j, y = place[s["i"][use]], place[s["j"][use]], s["y"][use]
    root = q["root"]
    theta = angles(q, q["p"][:, None])
    x, load = norm(centred(q, theta)), q["p"] / root
    back = 2.0 / np.abs(q["values"])  # turns S^-1 into |S|^-1
    energy = float(q["p"] @ theta[:, 0] + (load @ q["vectors"]) ** 2 @ back)
    row, half = np.empty(y.size), np.empty(y.size)
    for a in range(0, y.size, BATCH):
        some = slice(a, a + BATCH)
        at = np.arange(y[some].size)
        c = np.zeros((root.size, at.size))
        c[i[some], at], c[j[some], at] = y[some], -y[some]
        w = angles(q, c)
        row[some] = norm(centred(q, w), axis=0)
        half[some] = y[some] * (w[i[some], at] - w[j[some], at]) + ((c / root[:, None]).T @ q["vectors"]) ** 2 @ back
    line = np.abs(y) * np.hypot(1.0 / root[i], 1.0 / root[j])
    value = y * (theta[i, 0] - theta[j, 0])
    return {"line": np.flatnonzero(use), "value": value, "flow": value - y * s["shift"][use],
            "length": np.array([line * x, row * norm(load), np.sqrt(half * energy)]),
            "walk": x / math.sqrt(energy), "worst": math.sqrt(q["high"] / q["low"])}


def counts(r: dict, error: float = ERROR) -> dict:
    """Queries that give the flow on each line to ``error`` of itself."""
    with np.errstate(divide="ignore", invalid="ignore"):
        wanted = error * np.abs(r["flow"]) / r["length"]  # error of the amplitude
        amplitude = np.minimum(np.abs(r["value"]) / r["length"], 1.0)
        uses = np.sqrt(1.0 - amplitude**2) / (2.0 * wanted)
        known = CANONICAL * uses[2] * r["worst"] * np.log(2.0 * math.sqrt(2.0) / wanted[2])
    return {"amplitude": amplitude, "uses": uses, "known": known, "scaling": uses[2] * r["walk"],
            "limit": uses.min(axis=0), "readout": uses.argmin(axis=0)}


def any_number(r: dict, error: float = ERROR) -> dict:
    """The same for a number whose amplitude in the flow state is 1 / sqrt(2)."""
    uses = 1.0 / (2.0 * error)
    return {"known": CANONICAL * uses * r["worst"] * math.log(4.0 / error), "scaling": uses * r["walk"],
            "limit": uses}


def one(name: str, origin: str, path: Path, keep: Path | None = None) -> dict:
    t0 = time.perf_counter()
    s = network(path)
    q = scaled(s)
    r = readouts(s, q)
    c, other = counts(r), any_number(r)
    if keep:
        np.savez(keep / f"{name}.npz", **r)
    n, m = s["p"].size, s["y"].size
    product = (2 * s["A"].nnz + 10 * (n - 1)) / study.OPERATIONS_PER_SECOND
    direct, again = study.direct_solve_seconds(s["A"]), 2 * n / study.OPERATIONS_PER_SECOND
    best, flows = int(np.argmin(c["limit"])), int(np.argmin(c["uses"][2]))
    out = {"system": name, "source": origin, "buses": n, "lines": m, "lines_counted": r["line"].size,
           "negative_reactances": s["negative"], "eliminated_buses": n - q["root"].size,
           "negative_eigenvalues": q["values"].size, "kappa": q["high"] / q["low"],
           "sparse_lu_in_products": direct / product, "sparse_lu_s": direct, "stored_row_s": again,
           "lookup_s": math.log2(m) * CYCLE_S, "limit_line": s["ends"][r["line"][best]],
           "limit_readout": READOUTS[c["readout"][best]], "limit_amplitude": c["amplitude"][c["readout"][best], best],
           "flow_line": s["ends"][r["line"][flows]], "flow_amplitude": c["amplitude"][2, flows],
           "flow_uses": c["uses"][2, flows], "walk_steps": r["walk"], "worst_steps": r["worst"]}
    for key in COUNTS:
        out |= {f"{key}_queries": c[key].min(), f"{key}_median_queries": np.median(c[key]),
                f"{key}_query_s": direct / c[key].min(), f"{key}_query_again_s": again / c[key].min(),
                f"{key}_query_any_number_s": direct / other[key]}
    out["known_query_any_error_s"] = direct / counts(r, 1.0)["known"].min()  # an error as large as the flow
    return {"head": out, "seconds": time.perf_counter() - t0}


def measured_lu(path: Path, repeats: int = 5) -> float:
    """Seconds that KLU takes on one core to order, factorize and solve: the shortest of a few runs."""
    from kvxopt import klu, matrix, spmatrix

    A, b, _ = pglib.network(path)
    A.eliminate_zeros()
    Z = A.tocoo()
    Z, b, times = spmatrix(Z.data.tolist(), Z.row.tolist(), Z.col.tolist(), Z.shape), matrix(b.tolist()), []
    for _ in range(repeats):
        x, t0 = +b, time.perf_counter()
        symbolic = klu.symbolic(Z)
        klu.solve(Z, symbolic, klu.numeric(Z, symbolic), x)
        times.append(time.perf_counter() - t0)
    return min(times)


def verdicts(rows: list[dict], measured: dict[str, float]) -> list[dict]:
    """On how many networks each count leaves at least the time of a cycle or of a look-up per query."""
    out = []
    for question, cycle, time_of in (
            ("one line, new network", CYCLE_S, lambda r, key: r[f"{key}_query_s"]),
            ("same line, new injections", CYCLE_S, lambda r, key: r[f"{key}_query_again_s"]),
            ("largest amplitude, new network", CYCLE_S, lambda r, key: r[f"{key}_query_any_number_s"]),
            ("one line, new network, error of 100 %", CYCLE_S, lambda r, key: r[f"{key}_query_any_error_s"]),
            ("one line, new network, cycles of 1 ns", FAST_CYCLE_S, lambda r, key: r[f"{key}_query_s"]),
            ("one line, new network, KLU measured", CYCLE_S,
             lambda r, key: measured[r["system"]] / r[f"{key}_queries"])):
        if "measured" in question and not measured:
            continue
        for key in COUNTS if "error" not in question else COUNTS[:1]:
            times = [time_of(r, key) for r in rows]
            lookups = [r["lookup_s"] * cycle / CYCLE_S for r in rows]
            out.append({"question": question, "count": key, "networks": len(rows),
                        "at_least_one_cycle": sum(t >= cycle for t in times),
                        "at_least_one_lookup": sum(t >= lookup for t, lookup in zip(times, lookups)),
                        "least_s": min(times), "most_s": max(times)})
    return out


def gaps(rows: list[dict], measured: dict[str, float]) -> list[dict]:
    """The time of the known method over that of sparse LU, if every query takes one cycle of 1 us.

    ``longer`` is the number of networks on which the quantum computer takes longer, and ``closest`` the one with the
    least factor.
    """
    out = []
    for count, queries in (
            ("known", lambda r: r["known_queries"]),
            ("known, Heisenberg limit", lambda r: r["known_queries"] / CANONICAL),
            ("known, largest amplitude", lambda r: r["sparse_lu_s"] / r["known_query_any_number_s"]),
            ("known, one use alone", lambda r: r["known_queries"] / (CANONICAL * r["flow_uses"]))):
        for reference in ("LU counted", "KLU measured") if measured else ("LU counted",):
            for grids in ("all", "real", "synthetic"):
                factor = {r["system"]: CYCLE_S * queries(r) / (
                    r["sparse_lu_s"] if reference == "LU counted" else measured[r["system"]])
                    for r in rows if grids in ("all", "synthetic" if r["source"] == "synthetic" else "real")}
                if factor:
                    closest = min(factor, key=factor.get)
                    out.append({"count": count, "reference": reference, "grids": grids, "networks": len(factor),
                                "longer": sum(f > 1.0 for f in factor.values()), "least": factor[closest],
                                "most": max(factor.values()), "closest": closest})
    return out


def fits(rows: list[dict]) -> list[dict]:
    """The fits of hhl_krylov_pglib.py over the number of buses, and the size at which a time per query reaches 1 us.

    Each fitted line runs through ``mean`` at ``mean_buses``. Where the slope is above zero in its whole interval,
    ``one_cycle_buses`` is the size with the fitted slope and ``one_cycle_buses_least`` the least in the interval.
    """
    keys = ["sparse_lu_s", "worst_steps", "walk_steps", "flow_uses", *(f"{key}_queries" for key in COUNTS),
            *(f"{key}_query_s" for key in COUNTS)]
    rows = [r | {"unknowns": r["buses"]} for r in rows]
    sizes, out = pglib.points(rows, "unknowns"), []
    for r in pglib.fits(rows, "", tuple(keys)):
        buses = 10 ** np.mean([size for kind, size, _ in sizes if r["points"] in ("all", kind)])
        r = {key: value for key, value in r.items() if key not in ("networks", "verdict")} | {
            "mean_buses": buses, "one_cycle_buses": None, "one_cycle_buses_least": None}
        if r["quantity"].endswith("_query_s") and r["points"] != "all" and r["low"] > 0.0:
            best = "high" if r["mean"] < CYCLE_S else "low"
            for key, slope in (("one_cycle_buses", r["slope"]), ("one_cycle_buses_least", r[best])):
                r[key] = buses * (CYCLE_S / r["mean"]) ** (1.0 / slope)
        out.append(r)
    return out


def figure(out: Path, path: Path, close: bool = True):
    """(a) Queries for one line flow; the time each may take (b) on a new network and (c) for new injections."""
    import matplotlib.pyplot as plt

    rows = study.read(out / "networks.csv")
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    orange, blue, gray, ink = "#B34700", "#0072B2", "#6b6b6b", "#222222"
    looks = dict(zip(COUNTS, ((orange, "o"), (blue, "s"), (gray, "^"))))
    small = {"fontsize": 8, "va": "center"}
    fig = plt.figure(figsize=(7.2, 3.3))
    a = fig.add_axes([0.075, 0.15, 0.262, 0.72])
    b = fig.add_axes([0.425, 0.15, 0.262, 0.72])
    c = fig.add_axes([0.728, 0.15, 0.262, 0.72])
    for ax in (a, b, c):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1000, 1.1e5)
        ax.set_xticks([1e3, 1e4, 1e5], ["1k", "10k", "100k"])
        ax.set_xlabel("Buses of the network")

    def dots(ax, key: str, color: str, marker: str) -> None:
        for real in (False, True):
            r = [r for r in rows if (r["source"] != "synthetic") == real]
            ax.scatter([q["buses"] for q in r], [q[key] for q in r], s=14, marker=marker, color=color, zorder=3,
                       facecolor=color if real else "white", linewidth=0.9)

    for key, look in looks.items():
        dots(a, f"{key}_queries", *look)
        dots(b, f"{key}_query_s", *look)
        dots(c, f"{key}_query_again_s", *look)
    dots(a, "sparse_lu_in_products", ink, "D")
    a.set_ylim(1, 2e9)
    a.set_yticks([1, 1e3, 1e6, 1e9], ["1", "1k", "1M", "1B"])
    a.set_ylabel("Queries, or products for sparse LU")
    a.set_title("(a) One line flow to 1 %")
    for y, text, color in ((1.4e8, "known method", orange), (1.1e5, "best scaling known", blue),
                           (1.05e3, "one query per use", gray), (50, "sparse LU", ink)):
        a.text(1080, y, text, color=color, **small)
    for x, face, text in ((1300, ink, "real grid"), (1.05e4, "white", "synthetic")):
        a.scatter(x, 8e8, s=14, facecolor=face, edgecolor=ink, linewidth=0.9)
        a.text(1.25 * x, 8e8, text, color=ink, **small)
    lookup = sorted((r["buses"], r["lookup_s"]) for r in rows)
    for ax, title in ((b, "(b) New network, against LU"), (c, "(c) New injections, stored row")):
        ax.axhline(CYCLE_S, color=ink, lw=0.9, zorder=1)
        ax.plot(*zip(*lookup), color=ink, lw=0.9, ls=(0, (4, 2)), zorder=1)
        ax.set_ylim(1e-13, 1e-3)
        ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3], ["1 ps", "1 ns", "1 \u00b5s", "1 ms"])
        ax.set_title(title)
    c.text(1080, 2.0e-6, "one error-correction cycle", color=ink, **small)
    c.text(1080, 2.6e-5, "one look-up", color=ink, **small)
    b.set_ylabel("Time that one query may take")
    c.set_yticklabels([])
    for ax in (a, b, c):
        ax.minorticks_off()
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if close:
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pglib", type=Path, help="folder of PGLib-OPF v23.07 with the files pglib_opf_case*.m")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--parts", nargs="*", choices=["run", "measure"], default=["run"],
                        help="measure: time KLU, which needs kvxopt; none: only the tables and the figure")
    parser.add_argument("--lines", type=Path, help="also write one .npz per network with the values of every line")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    for folder in filter(None, (args.out, args.lines)):
        folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for path in pglib.cases(args.pglib) if args.parts else []:
        try:
            pglib.network(path)
        except ValueError as error:
            print(f"left out: {error}")
            continue
        jobs.append((path.stem.removeprefix("pglib_opf_"), pglib.source(path), path, args.lines))
    if "run" in args.parts:
        done = {}
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            running = {pool.submit(one, *job): job for job in reversed(jobs)}  # large networks first
            for job in as_completed(running):
                done[running[job]] = job.result()
                show(done[running[job]])
        write_csv(args.out / "networks.csv", study.short([done[job]["head"] for job in jobs]))
    if "measure" in args.parts:
        write_csv(args.out / "lu_times.csv", study.short([
            {"system": name, "klu_s": measured_lu(path)} for name, _, path, _ in jobs]))
    rows, timed = study.read(args.out / "networks.csv"), args.out / "lu_times.csv"
    measured = {r["system"]: r["klu_s"] for r in study.read(timed)} if timed.exists() else {}
    table, slopes, gap = verdicts(rows, measured), fits(rows), gaps(rows, measured)
    write_csv(args.out / "verdicts.csv", study.short(table))
    write_csv(args.out / "gap.csv", study.short(gap))
    write_csv(args.out / "fit.csv", study.short(slopes))
    for r in table:
        print(f"{r['question']:37s} {r['count']:8s} at least a cycle per query on {r['at_least_one_cycle']:2d}, a "
              f"look-up on {r['at_least_one_lookup']:2d} of {r['networks']} networks, "
              f"{r['least_s']:.2g} to {r['most_s']:.2g} s")
    for r in gap:
        print(f"{r['count']:24s} against {r['reference']:12s} on {r['grids']:9s} networks: {r['least']:.4g} to "
              f"{r['most']:.4g} times as long, longer on {r['longer']} of {r['networks']}")
    for r in slopes:
        print(f"{r['quantity']:16s} {r['points']:9s} {r['count']:2d} points: slope {r['slope']:.2f} "
              f"({r['low']:.2f} to {r['high']:.2f}), {r['least']:.3g} to {r['most']:.3g}"
              + (f", 1 us at {r['one_cycle_buses']:.2g} buses ({r['one_cycle_buses_least']:.2g} at best)"
                 if r["one_cycle_buses"] else ""))
    figure(args.out, args.out / "one_line_flow.png")


def show(result: dict) -> None:
    h = result["head"]
    print(f"{h['system']:16s} {h['buses']:6d} buses, sparse LU {1e6 * h['sparse_lu_s']:8.1f} us; queries: "
          f"known {h['known_queries']:.2g}, scaling {h['scaling_queries']:.2g}, limit {h['limit_queries']:.3g}; "
          f"time per query: {1e9 * h['known_query_s']:.2g}, {1e9 * h['scaling_query_s']:.2g}, "
          f"{1e9 * h['limit_query_s']:.3g} ns ({result['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
