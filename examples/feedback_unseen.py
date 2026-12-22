"""Shot controllers on networks they were not tuned on.

Run from the repository root (needs pypower, and matplotlib for the figure):

    python examples/feedback_unseen.py [--out DIR] [--sets first reserve tuned grids loose] [--jobs N]

It takes about half an hour on two cores.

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
  grid, so a new controller, PredictiveShots, was developed on the first set and
  the tuned systems. Those eight are therefore no test of it.
* Its code and default settings were committed before the reserve set was run
  (commit 32a6ca7, where it is called RehearsedShots). The reserve set runs
  once, with the same protocol and pass mark, and its result stands whatever it
  is.

After the test, looking for a case where PredictiveShots fails:

* On small grids the cost of a fixed budget falls again below a certain budget,
  so there can be a second minimum at thousands of steps. PredictiveShots looks
  for its budget outwards from the present one and stops when the cost is 1.5
  times the lowest seen, so it cannot see past a higher ridge.
* Set "grids": four grids, 4 x 4 to 7 x 7, same protocol. Set "loose": the 5 x 5
  and 6 x 6 grids with 10,000 steps allowed instead of 3000. In both, the sweep
  goes down until two budgets in a row do not converge.

Writes unseen_systems.csv, unseen_solves.csv (one row per solve),
unseen_summary.csv, unseen_emt_runs.csv (one row per run),
unseen_emt_summary.csv and, when all sets were run, feedback_unseen.png to
benchmarks/feedback, or into the folder given with --out.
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
    "grids": ["grid 4x4", "grid 5x5", "grid 6x6", "grid 7x7"],
    "loose": ["grid 5x5, 10000 steps", "grid 6x6, 10000 steps"],
}
CASES = {"IEEE 14": "case14", "IEEE 30": "case30", "IEEE 57": "case57", "IEEE 300": "case300",
         "9-bus": "case9", "24-bus RTS": "case24_ieee_rts", "39-bus": "case39", "IEEE 118": "case118"}
GRIDS = {f"grid {n}x{n}": (n, n) for n in (4, 5, 6, 7, 8, 16)}
GRIDS |= {name: GRIDS[name.split(",")[0]] for name in SETS["loose"]}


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
            "minres": minres_products(A, b), "limit": 10_000 if name in SETS["loose"] else MAX_STEPS}


# ----------------------------------------------------------------- reference
def sweep(run, k0: int, k_min: int = 2, to_the_end: bool = False) -> dict:
    """Fixed budgets ``10^(k / 5)`` around ``k0`` until both costs are bracketed.

    ``run(k)`` returns the mean cost for each step cost, or None if a solve did
    not converge. ``to_the_end`` sweeps down until two budgets in a row did not.
    """
    cost: dict[int, tuple | None] = {}

    def expensive(k: int) -> bool:
        ok = [c for c in cost.values() if c]
        return cost[k] is not None and all(cost[k][i] > STOP * min(c[i] for c in ok) for i in range(len(STEP_COSTS)))

    k, failed = k0, 0
    while k >= k_min and failed < 2:
        cost[k] = run(k)
        failed = failed + 1 if cost[k] is None else 0
        if expensive(k) and not to_the_end:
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
    feedback_deadline.py as they are there, and PredictiveShots with its defaults and the same first budget."""
    first = round(budget_with_step_cost(math.e * dim, c))
    out = {label: (lambda hhl, make=make: make()) for label, make in controllers(dim, c).items()}
    out["predictive"] = lambda hhl: qt.PredictiveShots(first, hhl, unit="runs", step_cost=c)
    return out


def seconds(rows: list[dict], c: float) -> np.ndarray:
    return np.array([(r["steps"] * c + r["hhl_runs"]) * T_RUN for r in rows])


def compare(one, seeds, k0: int, dim: int, to_the_end: bool = False) -> list[dict]:
    """Sweep, reference and controllers for one problem.

    ``one(make, seed)`` runs the problem with the controller ``make(solver)``
    and returns its measured columns, among them ``converged``, ``steps`` and
    ``hhl_runs``.
    """
    rows: list[dict] = []

    def batch(label: str, kind: str, M: int, c: float, make, shift: int = 0,
              stop_on_failure: bool = True) -> list[dict]:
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

    sweep(run, k0, to_the_end=to_the_end)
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
        o = qt.refine(s["A"], s["b"], s["state"], ctl, tol=TOL, max_steps=s["limit"], rng=seed)
        plan = getattr(ctl, "plan", None)
        return {"converged": bool(o.converged), "steps": o.steps, "hhl_runs": o.total_runs, "copies": o.total_copies,
                "rel_error": np.linalg.norm(o.x - x_true) / np.linalg.norm(x_true),
                "planned_budget": plan.budget if plan else "", "simulation_products": ctl.products if plan else "",
                "restarted_after": "" if o.restarted_after is None else o.restarted_after}

    k0 = round(PER_DECADE * math.log10(math.e * s["dim"] / s["p_first"]))
    rows = compare(one, seeds_for(s["dim"]), k0, s["dim"], to_the_end=s["name"] in SETS["grids"] + SETS["loose"])
    return [{"system": s["name"], **r} for r in rows]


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
                "planned_budget": info.get("planned_budget", ""),
                "simulation_products": info.get("simulation_products", "")}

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
                for key, average in (("planned_budget", np.median), ("simulation_products", np.mean)):
                    planned = [r[key] for r in v if r[key] != ""]
                    row[f"{key}_{average.__name__}"] = float(average(planned)) if planned else ""
                out.append(row)
    return out


def verdict(summary: list[dict], kind: str) -> list[tuple]:
    return [(r["system"], r["step_cost"], r["vs_best_fixed"], r["converged"] == 1.0 and r["vs_best_fixed"] <= PASS_MARK)
            for r in summary if r["kind"] == kind]


# -------------------------------------------------------------------- figure
def figure(summary: list[dict], emt_summary: list[dict], path: Path, close: bool = True):
    """(a) fixed budgets by the steps they take; (b), (c) both controllers over the best fixed budget."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    })
    styles = {"deadline": ("#c0392b", "D", "DeadlineShots"), "predictive": ("#5b3a9e", "o", "PredictiveShots")}
    c_txt = "#444444"
    fig = plt.figure(figsize=(7.2, 7.4))
    top = fig.add_axes([0.2, 0.735, 0.77, 0.205])
    axr = fig.add_axes([0.2, 0.07, 0.375, 0.55])
    axt = fig.add_axes([0.595, 0.07, 0.375, 0.55])

    # (a) cost of the fixed budgets against the steps they take, and where DeadlineShots ends up
    free = [r for r in summary if r["step_cost"] == "steps free"]
    for name, gray, dash in (("grid 8x8", "#9a9a9a", (0, (1, 1.2))), ("IEEE 300", "#6b6b6b", (0, (5, 2))),
                             ("IEEE 118", "#222222", "-")):
        mine = [r for r in free if r["system"] == name]
        line = sorted((r["steps_mean"], r["vs_best_fixed"]) for r in mine
                      if r["kind"] == "fixed" and r["converged"] == 1.0)
        top.plot(*zip(*line), color=gray, ls=dash, lw=1.5, marker=".", ms=4, zorder=2)
        end = next(r for r in mine if r["kind"] == "deadline")
        top.scatter([end["steps_mean"]], [end["vs_best_fixed"]], color=styles["deadline"][0], marker="D", s=30,
                    zorder=4, lw=0)
        top.text(end["steps_mean"] * 1.13, end["vs_best_fixed"] + (0.09 if name == "IEEE 118" else 0.0),
                 name.replace("8x8", "8 x 8"), color="#444444", fontsize=8, va="center")
    top.text(18, 2.12, "grid 8 x 8", color="#6b6b6b", fontsize=8, ha="center", va="bottom")
    top.text(47, 2.38, "IEEE 300", color="#6b6b6b", fontsize=8, ha="center", va="bottom")
    top.text(232, 2.36, "IEEE 118", color="#222222", fontsize=8, ha="center", va="bottom")
    top.text(2150, 2.0, "DeadlineShots", color=styles["deadline"][0], fontsize=8, ha="right", va="center")
    top.set_xscale("log")
    top.set_xlim(9, 5600)
    top.set_ylim(0.85, 2.6)
    top.set_xticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1000", "3000"])
    top.minorticks_off()
    top.axhline(1.0, color="#cccccc", lw=0.8, zorder=1)
    top.set_xlabel("Refinement steps per solve (a larger budget per step takes fewer)")
    top.set_ylabel("HHL runs over the\nbest fixed budget")
    top.set_title("DeadlineShots uses most of the 3000 steps allowed, which suits IEEE 118 but not the grid")

    # (b), (c) every system, both costs, 95 % interval of the ratio
    dev = [(n, "solve") for n in SETS["first"] + SETS["tuned"]] + [("RLC", "run"), ("line, 2 sections", "run")]
    new = [(n, "solve") for n in SETS["reserve"]] + [("line, 8 sections", "run")]
    rows = {key: i for i, key in enumerate(dev)} | {key: len(dev) + 1.6 + i for i, key in enumerate(new)}
    names = {"grid 8x8": "grid 8 x 8", "grid 16x16": "grid 16 x 16", "RLC": "RLC circuit",
             "line, 2 sections": "2-section line", "line, 8 sections": "8-section line"}
    for ax, cost in ((axr, "steps free"), (axt, "IBM estimate")):
        for (name, what), y in rows.items():
            for r in (summary if what == "solve" else emt_summary):
                if r["system"] == name and r["step_cost"] == cost and r["kind"] in styles:
                    col, mk, _ = styles[r["kind"]]
                    dy = 0.17 if r["kind"] == "predictive" else -0.17
                    ax.plot([r["ratio_low"], r["ratio_high"]], [y + dy] * 2, color=col, lw=1.0, zorder=3)
                    ax.scatter([r["vs_best_fixed"]], [y + dy], color=col, marker=mk, s=20, zorder=4, lw=0)
        ax.axvline(1.0, color="#cccccc", lw=0.8, zorder=1)
        ax.axvline(PASS_MARK, color=c_txt, lw=0.9, ls=(0, (4, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.72, 5.6)
        ax.set_xticks([1, PASS_MARK, 2, 3, 4, 5], ["1", "1.25", "2", "3", "4", "5"])
        ax.minorticks_off()
        ax.set_ylim(max(rows.values()) + 0.7, -1.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
    axr.set_yticks(list(rows.values()),
                   [names.get(n, n) + (", whole run" if what == "run" else "") for n, what in rows])
    for y, text in ((-0.95, "Used to develop PredictiveShots"), (len(dev) + 0.65, "Reserve set, run once at the end")):
        axr.text(-0.52, y, text, transform=axr.get_yaxis_transform(), fontsize=8, fontweight="bold", va="center")
    axt.text(PASS_MARK * 1.04, -0.95, "pass mark", fontsize=8, color=c_txt, va="center")
    axr.set_xlabel("HHL runs over the best fixed budget")
    axt.set_xlabel("Time over the best fixed budget")
    axr.set_title("HHL runs, steps free")
    axt.set_title("Time at 2 s per step and 350 \u00b5s per run")
    for kind, y in (("deadline", 14.6), ("predictive", 15.6)):
        col, mk, label = styles[kind]
        axt.scatter([2.05], [y], color=col, marker=mk, s=20, lw=0)
        axt.text(2.2, y, label, color=col, fontsize=8, va="center")
    for ax, letter, dx in ((top, "a", -0.135), (axr, "b", -0.52), (axt, "c", -0.06)):
        ax.text(dx, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if close:
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------- main
def study(name: str) -> tuple[dict, list[dict], list[dict], float]:
    """Everything for one system; runs in its own process."""
    t0 = time.perf_counter()
    s = build(name)
    which = next(k for k, v in SETS.items() if name in v)
    about = {"system": name, "set": which, "unknowns": s["n"], "padded": s["dim"], "kappa": s["kappa"],
             "solver": s["hhl"].name, "clock_qubits": s["hhl"].clock_qubits,
             "exact_readout_contraction": s["contraction"], "first_success_rate": s["p_first"],
             "minres_products": s["minres"], "step_limit": s["limit"]}
    solves = single_solves(s)
    emt: list[dict] = []
    if name in CIRCUITS:
        best = next(r for r in summarize(solves) if r["step_cost"] == "steps free")["best_fixed_budget"]
        emt = emt_runs(name, round(PER_DECADE * math.log10(best)), s["dim"])
    return about, solves, emt, time.perf_counter() - t0


def report(summary: list[dict], what: str) -> None:
    print(f"\n{what}: cost over the best fixed budget (HHL runs with steps free | time at 2 s per step)")
    kinds = ["predictive", "deadline", "integral", "seeking", "kalman"]
    print(f"{'system':24s}" + "".join(f"{k:>18s}" for k in kinds))
    for name in dict.fromkeys(r["system"] for r in summary):
        cells = []
        for k in kinds:
            v = [r["vs_best_fixed"] for r in summary if r["system"] == name and r["kind"] == k]
            cells.append(" | ".join("none" if math.isnan(x) else f"{x:.3f}" for x in v))
        print(f"{name:24s}" + "".join(f"{c:>18s}" for c in cells))
    for kind in ("predictive", "deadline"):
        marks = verdict(summary, kind)
        bad = [v for v in marks if not v[3]]
        print(f"{kind}: {len(marks) - len(bad)} of {len(marks)} within {PASS_MARK}"
              + "".join(f"; {n}, {c}: {x:.3f}" for n, c, x, _ in bad))


def main(out: Path = OUT, sets=tuple(SETS), jobs: int | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = [n for k in sets for n in SETS[k]]
    with ProcessPoolExecutor(max_workers=jobs or os.cpu_count(), mp_context=get_context("spawn")) as pool:
        # the longest first, so that no worker is left alone with one of them
        slow = ["line, 8 sections", *SETS["loose"], "IEEE 300", "IEEE 57", "IEEE 118"]
        order = [n for n in slow if n in names] + [n for n in names if n not in slow]
        done = dict(zip(order, pool.map(study, order)))
    about = [done[n][0] for n in names]
    solves = [r for n in names for r in done[n][1]]
    emt = [r for n in names for r in done[n][2]]
    write_csv(out / "unseen_systems.csv", about)
    write_csv(out / "unseen_solves.csv", solves)
    summary = summarize(solves)
    write_csv(out / "unseen_summary.csv", summary)
    for r in about:
        print(f"{r['system']:24s} {r['unknowns']:4d} unknowns  kappa {r['kappa']:10.1f}  {r['solver']}, "
              f"{r['clock_qubits']} clock qubits  ({done[r['system']][3]:.0f} s)")
    report(summary, "One solve")
    if emt:
        write_csv(out / "unseen_emt_runs.csv", emt)
        emt_summary = summarize(emt)
        write_csv(out / "unseen_emt_summary.csv", emt_summary)
        report(emt_summary, "Whole EMT run")
    if set(sets) == set(SETS):
        figure(summary, emt_summary, out / "feedback_unseen.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS), help="which systems to run")
    parser.add_argument("--jobs", type=int, default=None, help="worker processes (default: one per core)")
    args = parser.parse_args()
    main(args.out, args.sets, args.jobs)
