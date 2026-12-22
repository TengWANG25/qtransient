"""Shot controllers on networks they were not tuned on.

Run from the repository root (needs pypower, and matplotlib for the figure):

    python examples/feedback_unseen.py [--out DIR] [--sets first reserve tuned] [--jobs N]

DeadlineShots was tuned and tested on the same two systems, the two-section
line and the IEEE 118 DC power flow (feedback_deadline.py). This study keeps
every controller setting as it was there and changes only the network.

Protocol, written before the first run:

* Systems. First set: the DC power flow of IEEE 14, 30, 57 and 300, an 8 x 8
  synthetic grid and a series RLC circuit. Reserve set: the DC power flow of
  the 9, 24 and 39-bus cases, a 16 x 16 synthetic grid and an 8-section line.
  The reserve set runs only after the first set has shown whether a controller
  has to change, so a changed controller still meets networks it has not seen.
* HHL. The clock register is the smallest with 2^m - 1 >= kappa, at least 5
  qubits. That rule gives the 5 and 12 qubits of the two tuned systems. IEEE
  300 is indefinite and uses SignedHHLSolver, which needs one more qubit.
* Solves. From x = 0 to a relative residual of 1e-8 in at most 3000 steps, 50
  seeds (20 for systems padded to more than 64 unknowns, whose solves take
  longer and vary less). The right-hand side is the scheduled injections, or
  the middle time step of the EMT run.
* Costs. HHL runs with steps free, and time at the IBM estimate (2 s per step
  and 350 us per run).
* Reference. The cheapest fixed run budget whose solves all converge, for each
  cost. The sweep has 5 budgets per decade and widens on both sides until both
  costs are above twice their best, or until solves stop converging. The cost
  of the chosen budget is then measured again with as many new seeds, so that
  a lucky draw in the sweep does not set the reference.
* Pass mark for DeadlineShots. On every system and for both costs, all solves
  converge and the mean cost is at most 1.25 times the reference.
* Whole EMT runs. The RLC circuit (500 steps of 10 us) and the 8-section line
  (1000 steps of 20 us) with FeedbackSolver, 5 seeds, same reference rule and
  pass mark.
* For comparison, the two tuned systems go through the same protocol. They do
  not count as a test.

Second round, written before the reserve set was run:

* On the first set DeadlineShots missed the pass mark on IEEE 300 and the 8 x 8
  grid, so a new controller, RehearsedShots, was developed on the first set and
  the tuned systems. Those eight are therefore no test of it.
* Its code and default settings were committed before the reserve set was run.
  The reserve set runs once, with the same protocol and pass mark, and its
  result stands whatever it is.

Writes unseen_systems.csv, unseen_solves.csv (one row per solve),
unseen_summary.csv, unseen_emt_runs.csv (one row per run) and
unseen_emt_summary.csv to benchmarks/feedback, or into the folder given with
--out.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse  # noqa: E402
import importlib  # noqa: E402
import inspect  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.sparse.linalg import minres  # noqa: E402

import qtransient as qt  # noqa: E402
from qtransient import powerflow as pf  # noqa: E402
from qtransient.emt import _compile  # noqa: E402
from qtransient.linsolve.feedback import budget_with_step_cost, solver_state  # noqa: E402
from qtransient.linsolve.readout import exact  # noqa: E402
from qtransient.powerflow.network import bus_types, make_bdc, make_sbus  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "feedback"
sys.path.insert(0, str(HERE))
from feedback_deadline import EMT_SEEDS, MAX_STEPS, STEP_COSTS, T_RUN, controllers  # noqa: E402
from feedback_refinement import TOL, Recorder, write_csv  # noqa: E402

PASS_MARK = 1.25
PER_DECADE = 5
STOP = 2.0
NEW_SEEDS = 1000  # added to a seed when the reference is measured again
SETS = {
    "first": ["IEEE 14", "IEEE 30", "IEEE 57", "IEEE 300", "grid 8x8", "RLC"],
    "reserve": ["9-bus", "24-bus RTS", "39-bus", "grid 16x16", "line, 8 sections"],
    "tuned": ["line, 2 sections", "IEEE 118"],
}
CASES = {"IEEE 14": "case14", "IEEE 30": "case30", "IEEE 57": "case57", "IEEE 300": "case300",
         "9-bus": "case9", "24-bus RTS": "case24_ieee_rts", "39-bus": "case39", "IEEE 118": "case118"}
GRIDS = {"grid 8x8": (8, 8), "grid 16x16": (16, 16)}


# ------------------------------------------------------------------- systems
def rlc_circuit() -> qt.Circuit:
    ckt = qt.Circuit("series RLC")
    ckt.add_voltage_source("Vs", "src", "0", qt.step(1.0))
    ckt.add_resistor("R1", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 1e-3)
    ckt.add_capacitor("C1", "n2", "0", 100e-6)
    return ckt


def long_line(sections: int = 8) -> qt.Circuit:
    """The two-section line of feedback_refinement.py with more of the same sections."""
    ckt = qt.Circuit(f"{sections}-section line energization")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=90.0))
    ckt.add_resistor("Rs", "src", "a1", 1.0)
    for k in range(1, sections + 1):
        ckt.add_inductor(f"L{k}", f"a{k}", f"b{k}", 5e-3)
        ckt.add_capacitor(f"C{k}", f"b{k}", "0", 20e-6)
        if k < sections:
            ckt.add_resistor(f"R{k + 1}", f"b{k}", f"a{k + 1}", 2.0)
    ckt.add_resistor("Rload", f"b{sections}", "0", 50.0)
    return ckt


CIRCUITS = {"RLC": (rlc_circuit, 10e-6, 5e-3), "line, 8 sections": (long_line, 20e-6, 20e-3),
            "line, 2 sections": (lambda: long_line(2), 20e-6, 20e-3)}


def dc_system(case: pf.Case) -> tuple[np.ndarray, np.ndarray]:
    """Matrix and right-hand side of the DC power flow at the non-reference buses."""
    ref, pv, pq = bus_types(case)
    free = np.r_[pv, pq]
    Bbus, p_shift = make_bdc(case)
    GS, VA = 4, 8  # MATPOWER bus columns
    p = make_sbus(case).real - p_shift - case.bus[:, GS] / case.base_mva
    va = np.deg2rad(case.bus[:, VA])
    return Bbus[free][:, free].toarray(), p[free] - Bbus[free][:, ref] @ va[ref]


def matrix_and_rhs(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name in CASES:
        module = importlib.import_module(f"pypower.{CASES[name]}")
        return dc_system(pf.from_ppc(getattr(module, CASES[name])(), CASES[name]))
    if name in GRIDS:
        return dc_system(pf.grid_case(*GRIDS[name]))
    make, dt, t_end = CIRCUITS[name]
    rec = Recorder()
    qt.simulate(make(), dt, t_end, solver=rec)
    return _compile(make(), dt).g_uu.toarray(), rec.bs[len(rec.bs) // 2]


def make_solver(A: np.ndarray) -> qt.HHLSolver:
    """HHL with the clock rule of the protocol (module docstring)."""
    w = np.linalg.eigvalsh(0.5 * (A + A.T))
    mag = np.abs(w)
    clock = max(5, math.ceil(math.log2(mag.max() / mag.min() + 1.0)))
    qubits = max(1, math.ceil(math.log2(A.shape[0])))
    if w[0] > 0.0:
        return qt.HHLSolver(clock_qubits=clock, max_qubits=qubits)
    return qt.SignedHHLSolver(clock_qubits=clock + 1, max_qubits=qubits)


def minres_products(A: np.ndarray, b: np.ndarray) -> int:
    """Products with A that MINRES (no preconditioner) takes to the same relative residual."""
    class Done(Exception):
        pass

    count = 0

    def look(x):
        nonlocal count
        count += 1
        if np.linalg.norm(b - A @ x) <= TOL * np.linalg.norm(b):
            raise Done

    tol = {"rtol" if "rtol" in inspect.signature(minres).parameters else "tol": 1e-16}
    try:
        minres(A, b, maxiter=100 * A.shape[0], callback=look, **tol)
    except Done:
        return count
    raise RuntimeError("MINRES did not reach the tolerance")


def build(name: str) -> dict:
    A, b = matrix_and_rhs(name)
    hhl = make_solver(A)
    hhl.prepare(A)
    enc = hhl.encoding
    bp = np.zeros(enc.dim)
    bp[: enc.n] = b
    state = solver_state(hhl)
    o = qt.refine(enc.matrix, bp, state, qt.FixedShots(2), tol=1e-300, max_steps=6, readout=exact)
    rho = o.rel_residual[1:] / o.rel_residual[:-1]
    return {"name": name, "A": enc.matrix, "b": bp, "hhl": hhl, "state": state, "n": enc.n, "dim": enc.dim,
            "kappa": enc.kappa, "p_first": state(bp / np.linalg.norm(bp))[1], "contraction": float(rho[3:].mean()),
            "minres": minres_products(A, b)}


# ----------------------------------------------------------------- reference
def sweep(run, k0: int, k_min: int = 2) -> dict:
    """Fixed budgets ``10^(k / 5)`` around ``k0`` until both costs are bracketed.

    ``run(k)`` returns the mean cost for each step cost, or None if a solve did
    not converge.
    """
    cost: dict[int, tuple | None] = {}

    def expensive(k: int) -> bool:
        ok = [c for c in cost.values() if c]
        return cost[k] is not None and all(cost[k][i] > STOP * min(c[i] for c in ok) for i in range(len(STEP_COSTS)))

    k, failed = k0, 0
    while k >= k_min and failed < 2:
        cost[k] = run(k)
        failed = failed + 1 if cost[k] is None else 0
        if expensive(k):
            break
        k -= 1
    k = k0 + 1
    while True:
        cost[k] = run(k)
        if expensive(k):
            return cost
        k += 1


def budget(k: int) -> int:
    return max(2, round(10 ** (k / PER_DECADE)))


def fixed(M: int):
    return lambda hhl: qt.FixedShots(M, unit="runs", copies_max=10**17)


def all_controllers(dim: int, c: float) -> dict:
    """Controllers to compare, each made for the solver it will control: the four of
    feedback_deadline.py as they are there, and RehearsedShots with its defaults and the same first budget."""
    first = round(budget_with_step_cost(math.e * dim, c))
    out = {label: (lambda hhl, make=make: make()) for label, make in controllers(dim, c).items()}
    out["rehearsed"] = lambda hhl: qt.RehearsedShots(first, hhl, unit="runs", step_cost=c)
    return out


def seconds(rows: list[dict], c: float) -> np.ndarray:
    return np.array([(r["steps"] * c + r["hhl_runs"]) * T_RUN for r in rows])


def compare(one, seeds, k0: int, dim: int) -> list[dict]:
    """Sweep, reference and controllers for one problem.

    ``one(make, seed)`` runs the problem with the controller ``make(solver)``
    and returns its measured columns, among them ``converged``, ``steps`` and
    ``hhl_runs``.
    """
    rows: list[dict] = []

    def batch(label: str, kind: str, M: int, c: float, make, shift: int = 0, stop_on_failure: bool = True) -> list[dict]:
        sub = []
        for seed in seeds:
            sub.append({"strategy": label, "kind": kind, "budget_per_step": M, "step_cost": c, "seed": seed + shift,
                        **one(make, seed + shift)})
            if stop_on_failure and not sub[-1]["converged"]:
                break
        rows.extend(sub)
        return sub

    swept: dict[int, list[dict]] = {}

    def run(k: int):
        M = budget(k)
        sub = batch(f"fixed {M}", "fixed", M, 0.0, fixed(M))
        if not all(r["converged"] for r in sub):
            return None
        swept[M] = sub
        return tuple(float(seconds(sub, c).mean()) for c in STEP_COSTS.values())

    sweep(run, k0)
    measured: dict[int, bool] = {}
    for c in STEP_COSTS.values():
        for M in sorted(swept, key=lambda M: seconds(swept[M], c).mean()):
            if M not in measured:
                again = batch(f"reference {M}", "reference", M, 0.0, fixed(M), shift=NEW_SEEDS)
                measured[M] = all(r["converged"] for r in again)
            if measured[M]:
                break
    for c in STEP_COSTS.values():
        for label, make in all_controllers(dim, c).items():
            batch(label, label, -1, c, make, stop_on_failure=False)
    return rows


# ------------------------------------------------------------- single solves
def seeds_for(dim: int) -> range:
    return range(50) if dim <= 64 else range(20)


def single_solves(s: dict) -> list[dict]:
    x_true = np.linalg.solve(s["A"], s["b"])

    def one(make, seed: int) -> dict:
        ctl = make(s["hhl"])
        o = qt.refine(s["A"], s["b"], s["state"], ctl, tol=TOL, max_steps=MAX_STEPS, rng=seed)
        plan = getattr(ctl, "plan", None)
        return {"converged": bool(o.converged), "steps": o.steps, "hhl_runs": o.total_runs, "copies": o.total_copies,
                "rel_error": np.linalg.norm(o.x - x_true) / np.linalg.norm(x_true),
                "planned_budget": plan.budget if plan else "", "rehearsal_products": ctl.products if plan else "",
                "restarted_after": "" if o.restarted_after is None else o.restarted_after}

    k0 = round(PER_DECADE * math.log10(math.e * s["dim"] / s["p_first"]))
    return [{"system": s["name"], **r} for r in compare(one, seeds_for(s["dim"]), k0, s["dim"])]


# ------------------------------------------------------------ whole EMT runs
def emt_runs(name: str, k0: int, dim: int) -> list[dict]:
    make_circuit, dt, t_end = CIRCUITS[name]
    ref = qt.simulate(make_circuit(), dt, t_end)
    A = _compile(make_circuit(), dt).g_uu.toarray()

    def one(make, seed: int) -> dict:
        hhl = make_solver(A)
        fb = qt.FeedbackSolver(hhl, make(hhl), tol=TOL, seed=seed, max_steps=MAX_STEPS)
        res = qt.simulate(make_circuit(), dt, t_end, solver=fb)
        info = res.solver
        return {"converged": info["unconverged"] == 0, "steps": info["quantum_calls"], "hhl_runs": info["hhl_runs"],
                "steps_per_solve": info["steps_mean"], "max_error_V": res.max_error(ref),
                "planned_budget": info.get("planned_budget", ""), "rehearsal_products": info.get("rehearsal_products", "")}

    return [{"system": name, **r} for r in compare(one, EMT_SEEDS, k0, dim)]


# ------------------------------------------------------------------- summary
def ratio_interval(a: np.ndarray, b: np.ndarray, draws: int = 10_000) -> tuple[float, float]:
    """95 % bootstrap interval of mean(a) / mean(b), resampling the seeds of each group."""
    rng = np.random.default_rng(0)
    q = (a[rng.integers(0, a.size, (draws, a.size))].mean(axis=1)
         / b[rng.integers(0, b.size, (draws, b.size))].mean(axis=1))
    return float(np.quantile(q, 0.025)), float(np.quantile(q, 0.975))


def summarize(rows: list[dict]) -> list[dict]:
    """One row per system, cost and strategy; ratios are over the re-measured reference."""
    out = []
    for name in dict.fromkeys(r["system"] for r in rows):
        mine = [r for r in rows if r["system"] == name]
        for cost_name, c in STEP_COSTS.items():
            groups: dict[str, list[dict]] = {}
            for r in mine:
                if r["kind"] in ("fixed", "reference") or math.isclose(r["step_cost"], c):
                    groups.setdefault(r["strategy"], []).append(r)
            sec = {k: seconds(v, c) for k, v in groups.items()}
            done = {k: all(r["converged"] for r in v) for k, v in groups.items()}
            swept = sorted((k for k, v in groups.items() if v[0]["kind"] == "fixed" and done[k]),
                           key=lambda k: sec[k].mean())
            best = next(f"reference {groups[k][0]['budget_per_step']}" for k in swept
                        if done.get(f"reference {groups[k][0]['budget_per_step']}", False))
            for k, v in groups.items():
                lo, hi = ratio_interval(sec[k], sec[best]) if done[k] and k != best else (math.nan, math.nan)
                row = {"system": name, "step_cost": cost_name, "strategy": k, "kind": v[0]["kind"],
                       "budget_per_step": v[0]["budget_per_step"], "solves": len(v),
                       "converged": float(np.mean([r["converged"] for r in v])),
                       "steps_mean": float(np.mean([r["steps"] for r in v])),
                       "hhl_runs_mean": float(np.mean([r["hhl_runs"] for r in v])), "seconds_mean": sec[k].mean(),
                       "seconds_sd": sec[k].std(ddof=1) if len(v) > 1 else math.nan,
                       "vs_best_fixed": sec[k].mean() / sec[best].mean() if done[k] else math.nan,
                       "ratio_low": lo, "ratio_high": hi, "best_fixed_budget": groups[best][0]["budget_per_step"]}
                for extra in ("rel_error", "max_error_V"):
                    if extra in v[0]:
                        row[f"{extra}_max"] = max(r[extra] for r in v)
                planned = [r for r in v if r["planned_budget"] != ""]
                row["planned_budget_median"] = float(np.median([r["planned_budget"] for r in planned])) if planned else ""
                row["rehearsal_products_mean"] = float(np.mean([r["rehearsal_products"] for r in planned])) if planned else ""
                out.append(row)
    return out


def verdict(summary: list[dict], kind: str) -> list[tuple]:
    return [(r["system"], r["step_cost"], r["vs_best_fixed"], r["converged"] == 1.0 and r["vs_best_fixed"] <= PASS_MARK)
            for r in summary if r["kind"] == kind]


# ---------------------------------------------------------------------- main
def study(name: str) -> tuple[dict, list[dict], list[dict], float]:
    """Everything for one system; runs in its own process."""
    t0 = time.perf_counter()
    s = build(name)
    which = next(k for k, v in SETS.items() if name in v)
    about = {"system": name, "set": which, "unknowns": s["n"], "padded": s["dim"], "kappa": s["kappa"],
             "solver": s["hhl"].name, "clock_qubits": s["hhl"].clock_qubits,
             "exact_readout_contraction": s["contraction"], "first_success_rate": s["p_first"],
             "minres_products": s["minres"]}
    solves = single_solves(s)
    emt: list[dict] = []
    if name in CIRCUITS:
        best = next(r for r in summarize(solves) if r["step_cost"] == "steps free")["best_fixed_budget"]
        emt = emt_runs(name, round(PER_DECADE * math.log10(best)), s["dim"])
    return about, solves, emt, time.perf_counter() - t0


def report(summary: list[dict], what: str) -> None:
    print(f"\n{what}: cost over the best fixed budget (HHL runs with steps free | time at 2 s per step)")
    kinds = ["rehearsed", "deadline", "integral", "seeking", "kalman"]
    print(f"{'system':18s}" + "".join(f"{k:>18s}" for k in kinds))
    for name in dict.fromkeys(r["system"] for r in summary):
        cells = []
        for k in kinds:
            v = [r["vs_best_fixed"] for r in summary if r["system"] == name and r["kind"] == k]
            cells.append(" | ".join("none" if math.isnan(x) else f"{x:.3f}" for x in v))
        print(f"{name:18s}" + "".join(f"{c:>18s}" for c in cells))
    for kind in ("rehearsed", "deadline"):
        marks = verdict(summary, kind)
        bad = [v for v in marks if not v[3]]
        print(f"{kind}: {len(marks) - len(bad)} of {len(marks)} within {PASS_MARK}"
              + "".join(f"; {n}, {c}: {x:.3f}" for n, c, x, _ in bad))


def main(out: Path = OUT, sets=tuple(SETS), jobs: int | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = [n for k in sets for n in SETS[k]]
    with ProcessPoolExecutor(max_workers=jobs or os.cpu_count(), mp_context=get_context("spawn")) as pool:
        # the large systems first, so that no worker is left alone with one of them
        order = sorted(names, key=lambda n: n not in ("IEEE 300", "grid 16x16", "IEEE 118", "line, 8 sections"))
        done = dict(zip(order, pool.map(study, order)))
    about = [done[n][0] for n in names]
    solves = [r for n in names for r in done[n][1]]
    emt = [r for n in names for r in done[n][2]]
    write_csv(out / "unseen_systems.csv", about)
    write_csv(out / "unseen_solves.csv", solves)
    summary = summarize(solves)
    write_csv(out / "unseen_summary.csv", summary)
    for r in about:
        print(f"{r['system']:18s} {r['unknowns']:4d} unknowns  kappa {r['kappa']:10.1f}  {r['solver']}, "
              f"{r['clock_qubits']} clock qubits  ({done[r['system']][3]:.0f} s)")
    report(summary, "One solve")
    if emt:
        write_csv(out / "unseen_emt_runs.csv", emt)
        emt_summary = summarize(emt)
        write_csv(out / "unseen_emt_summary.csv", emt_summary)
        report(emt_summary, "Whole EMT run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS), help="which systems to run")
    parser.add_argument("--jobs", type=int, default=None, help="worker processes (default: one per core)")
    args = parser.parse_args()
    main(args.out, args.sets, args.jobs)
