"""Iterative refinement as a feedback loop: how many copies of |x> does HHL need?

Run from the repository root (needs pypower for IEEE 118 and matplotlib):

    python examples/feedback_refinement.py [--out DIR]

Each refinement step solves A d = r with HHL and reads |d> out by sampling
tomography from N copies. The script compares fixed N (swept) with two
controllers that pick N from the measured residual contraction:

1. one solve each of a two-section line (4 nodes, HHL with 5 clock qubits)
   and the IEEE 118 DC power flow (117 buses, 12 clock qubits), from x = 0 to
   a relative residual of 1e-8, 20 seeded runs per setting;
2. the whole 20 ms line energization (1000 solves to 1e-8 each), 5 seeded runs
   per strategy.

3. both again counting HHL runs (failed post-selections included), with
   copy-based and run-based budgets.

Writes feedback_systems.csv, feedback_sweep_summary.csv,
feedback_emt_summary.csv, feedback_refinement.png,
feedback_hhl_runs_summary.csv, feedback_emt_hhl_runs_summary.csv and
feedback_hhl_runs.png to benchmarks/feedback,
or into the folder given with --out. Takes about two minutes.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf
from qtransient.emt import _compile
from qtransient.linsolve.feedback import solver_state
from qtransient.linsolve.readout import exact
from qtransient.powerflow.network import bus_types, make_bdc, make_sbus

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "feedback"
DT, T_END, TOL = 20e-6, 20e-3, 1e-8
SEEDS = range(20)
EMT_SEEDS = range(5)


def line_circuit() -> qt.Circuit:
    ckt = qt.Circuit("two-section line energization")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=90.0))
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    ckt.add_resistor("R2", "n2", "n3", 2.0)
    ckt.add_inductor("L2", "n3", "n4", 5e-3)
    ckt.add_capacitor("C2", "n4", "0", 20e-6)
    ckt.add_resistor("Rload", "n4", "0", 50.0)
    return ckt


class Recorder(qt.LUSolver):
    """Sparse LU that keeps every right-hand side it is given."""

    def prepare(self, A):
        self.bs = []
        super().prepare(A)

    def solve(self, b):
        self.bs.append(np.array(b, dtype=float))
        return super().solve(b)


def systems() -> tuple[dict, qt.SimulationResult]:
    rec = Recorder()
    ref = qt.simulate(line_circuit(), DT, T_END, solver=rec)
    hhl_line = qt.HHLSolver(clock_qubits=5)
    hhl_line.prepare(_compile(line_circuit(), DT).g_uu)

    from pypower.api import case118

    case = pf.from_ppc(case118(), "case118")
    ref_bus, pv, pq = bus_types(case)
    pvpq = np.r_[pv, pq]
    Bbus, p_shift = make_bdc(case)
    GS, VA = 4, 8  # MATPOWER bus columns
    p = make_sbus(case).real - p_shift - case.bus[:, GS] / case.base_mva
    va = np.deg2rad(case.bus[:, VA])
    b_118 = p[pvpq] - Bbus[pvpq][:, ref_bus] @ va[ref_bus]
    hhl_118 = qt.HHLSolver(clock_qubits=12, max_qubits=7)
    hhl_118.prepare(Bbus[pvpq][:, pvpq])

    out = {}
    for name, hhl, b in (("line", hhl_line, rec.bs[500]), ("ieee118", hhl_118, b_118)):
        enc = hhl.encoding
        bp = np.zeros(enc.dim)
        bp[: enc.n] = b
        out[name] = {"A": enc.matrix, "b": bp, "hhl": hhl, "n": enc.n, "dim": enc.dim, "kappa": enc.kappa}
    return out, ref


def solver_floor(sys_: dict) -> list[dict]:
    """Contraction per step with exact readout: HHL's own error (theta1 = rho^2)."""
    rows = []
    for name, s in sys_.items():
        o = qt.refine(s["A"], s["b"], solver_state(s["hhl"]), qt.FixedShots(2), tol=1e-300, max_steps=6,
                      readout=exact)
        rho = o.rel_residual[1:] / o.rel_residual[:-1]
        rows.append({"system": name, "unknowns": s["n"], "padded": s["dim"], "kappa": s["kappa"],
                     "clock_qubits": s["hhl"].clock_qubits, "exact_readout_contraction": rho[3:].mean(),
                     "theta1": (rho[3:] ** 2).mean()})
    return rows


def sweep(sys_: dict) -> list[dict]:
    grids = {
        "line": np.unique(np.round(np.geomspace(2, 200, 15)).astype(int)).tolist() + [500, 2000, 6042, 10000],
        "ieee118": np.unique(np.round(np.geomspace(1500, 1e6, 15)).astype(int)).tolist() + [10, 500, 10**7, 10**8],
    }
    rows = []
    for name, grid in grids.items():
        s = sys_[name]
        x_true = np.linalg.solve(s["A"], s["b"])
        dim = s["dim"]
        cfgs = [(f"fixed {N}", N, (lambda N=N: qt.FixedShots(N))) for N in grid]
        cfgs += [("integral", -1, lambda: qt.IntegralShots(first=round(math.e * dim))),
                 ("kalman", -1, lambda: qt.KalmanShots(dim=dim))]
        for label, N, make in cfgs:
            runs, rho2 = [], []
            for seed in SEEDS:
                o = qt.refine(s["A"], s["b"], solver_state(s["hhl"]), make(), tol=TOL, max_steps=3000, rng=seed)
                err = np.linalg.norm(o.x - x_true) / np.linalg.norm(x_true)
                runs.append((o.converged, o.total_copies, o.expected_shots, o.steps, err))
                rho2.append((o.rel_residual[1:] / o.rel_residual[:-1])[2:] ** 2)
            conv, cop, shots, steps, err = (np.array(c) for c in zip(*runs))
            rho2 = np.concatenate(rho2)
            rows.append({"system": name, "label": label, "copies_per_step": N, "runs": len(runs),
                         "converged": conv.mean(), "copies_mean": cop.mean(), "copies_sd": cop.std(ddof=1),
                         "shots_mean": shots.mean(), "steps_mean": steps.mean(), "rel_error_max": err.max(),
                         "rho2_mean": rho2.mean(), "rho2_steps": rho2.size})
    for name in grids:
        sub = [r for r in rows if r["system"] == name]
        best = min((r for r in sub if r["copies_per_step"] > 0 and r["converged"] == 1), key=lambda r: r["copies_mean"])
        for r in sub:
            r["vs_best_fixed"] = r["copies_mean"] / best["copies_mean"] if r["converged"] == 1 else float("nan")
    return rows


RUN_GRIDS = {
    "line": np.unique(np.round(np.geomspace(5, 2e4, 15)).astype(int)).tolist(),
    "ieee118": np.unique(np.round(np.geomspace(1e5, 1e10, 16)).astype(int)).tolist(),
}
COPY_GRIDS = {
    "line": np.unique(np.round(np.geomspace(2, 200, 15)).astype(int)).tolist(),
    "ieee118": np.unique(np.round(np.geomspace(1500, 1e6, 15)).astype(int)).tolist(),
}


def sweep_runs(sys_: dict) -> list[dict]:
    """HHL runs (failed post-selections included) to reach TOL, for copy- and run-based budgets."""
    rows = []
    for name in RUN_GRIDS:
        s = sys_[name]
        x_true = np.linalg.solve(s["A"], s["b"])
        dim = s["dim"]
        first = round(math.e * dim)
        cfgs = [(f"fixed {N} copies", "copies", N, (lambda N=N: qt.FixedShots(N))) for N in COPY_GRIDS[name]]
        cfgs += [(f"fixed {M} runs", "runs", M, (lambda M=M: qt.FixedShots(M, unit="runs"))) for M in RUN_GRIDS[name]]
        cfgs += [("integral (copies)", "copies", -1, lambda: qt.IntegralShots(first=first)),
                 ("kalman (copies)", "copies", -1, lambda: qt.KalmanShots(dim=dim)),
                 ("integral (runs)", "runs", -1, lambda: qt.IntegralShots(first=first, unit="runs")),
                 ("kalman (runs)", "runs", -1, lambda: qt.KalmanShots(dim=dim, unit="runs")),
                 ("seeking (runs)", "runs", -1, lambda: qt.SeekingShots(first=first, unit="runs"))]
        for label, unit, budget, make in cfgs:
            runs = []
            for seed in SEEDS:
                o = qt.refine(s["A"], s["b"], solver_state(s["hhl"]), make(), tol=TOL, max_steps=3000, rng=seed)
                err = np.linalg.norm(o.x - x_true) / np.linalg.norm(x_true)
                runs.append((o.converged, o.total_runs, o.total_copies, o.steps, err))
            conv, hhl, cop, steps, err = (np.array(c, dtype=float) for c in zip(*runs))
            rows.append({"system": name, "label": label, "unit": unit, "budget_per_step": budget, "runs": len(runs),
                         "converged": conv.mean(), "hhl_runs_mean": hhl.mean(), "hhl_runs_sd": hhl.std(ddof=1),
                         "copies_mean": cop.mean(), "steps_mean": steps.mean(), "rel_error_max": err.max(),
                         "success_rate": cop.sum() / hhl.sum()})
    for name in RUN_GRIDS:
        sub = [r for r in rows if r["system"] == name]
        best = min((r for r in sub if r["budget_per_step"] > 0 and r["converged"] == 1),
                   key=lambda r: r["hhl_runs_mean"])
        for r in sub:
            r["vs_best_fixed"] = r["hhl_runs_mean"] / best["hhl_runs_mean"] if r["converged"] == 1 else float("nan")
    return rows


def emt(ref: qt.SimulationResult) -> list[dict]:
    strategies = {
        "fixed 10 (best on the line alone)": (lambda: qt.FixedShots(10), True),
        "fixed 500": (lambda: qt.FixedShots(500), True),
        "fixed 6042 (best on IEEE 118)": (lambda: qt.FixedShots(6042), True),
        "integral": (lambda: qt.IntegralShots(first=round(math.e * 4)), True),
        "kalman": (lambda: qt.KalmanShots(dim=4), True),
        "integral, no warm start": (lambda: qt.IntegralShots(first=round(math.e * 4)), False),
    }
    rows = []
    for label, (make, warm) in strategies.items():
        for seed in EMT_SEEDS:
            fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), make(), tol=TOL, seed=seed, warm_start=warm,
                                   max_steps=3000)
            res = qt.simulate(line_circuit(), DT, T_END, solver=fb)
            info = res.solver
            rows.append({"strategy": label, "seed": seed, "copies": info["copies"], "shots": info["expected_shots"],
                         "steps_per_solve": info["steps_mean"], "unconverged": info["unconverged"],
                         "max_error_V": res.max_error(ref)})
    return rows


def emt_runs(ref: qt.SimulationResult) -> list[dict]:
    """Whole line run, counting HHL runs: copy-based against run-based budgets."""
    strategies = {
        "integral (copies)": lambda: qt.IntegralShots(first=round(math.e * 4)),
        "fixed 10 copies": lambda: qt.FixedShots(10),
        "integral (runs)": lambda: qt.IntegralShots(first=round(math.e * 4), unit="runs"),
        "kalman (runs)": lambda: qt.KalmanShots(dim=4, unit="runs"),
        "seeking (runs)": lambda: qt.SeekingShots(first=round(math.e * 4), unit="runs"),
        "fixed 30 runs": lambda: qt.FixedShots(30, unit="runs"),
    }
    rows = []
    for label, make in strategies.items():
        for seed in EMT_SEEDS:
            fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), make(), tol=TOL, seed=seed, max_steps=3000)
            res = qt.simulate(line_circuit(), DT, T_END, solver=fb)
            info = res.solver
            rows.append({"strategy": label, "seed": seed, "hhl_runs": info["hhl_runs"], "copies": info["copies"],
                         "steps_per_solve": info["steps_mean"], "unconverged": info["unconverged"],
                         "max_error_V": res.max_error(ref)})
    return rows


def summarize_emt_runs(rows: list[dict]) -> list[dict]:
    out = []
    for label in dict.fromkeys(r["strategy"] for r in rows):
        sub = [r for r in rows if r["strategy"] == label]
        runs = np.array([r["hhl_runs"] for r in sub], dtype=float)
        out.append({"strategy": label, "hhl_runs_mean": runs.mean(), "hhl_runs_sd": runs.std(ddof=1),
                    "copies_mean": np.mean([r["copies"] for r in sub]),
                    "steps_per_solve": np.mean([r["steps_per_solve"] for r in sub]),
                    "unconverged": int(sum(r["unconverged"] for r in sub)),
                    "max_error_V": max(r["max_error_V"] for r in sub)})
    base = next(r["hhl_runs_mean"] for r in out if r["strategy"] == "integral (copies)")
    for r in out:
        r["vs_integral_copies"] = r["hhl_runs_mean"] / base
    return out


def summarize_emt(rows: list[dict]) -> list[dict]:
    out = []
    for label in dict.fromkeys(r["strategy"] for r in rows):
        sub = [r for r in rows if r["strategy"] == label]
        cop = np.array([r["copies"] for r in sub], dtype=float)
        out.append({"strategy": label, "copies_mean": cop.mean(), "copies_sd": cop.std(ddof=1),
                    "shots_mean": np.mean([r["shots"] for r in sub]),
                    "steps_per_solve": np.mean([r["steps_per_solve"] for r in sub]),
                    "unconverged": int(sum(r["unconverged"] for r in sub)),
                    "max_error_V": max(r["max_error_V"] for r in sub)})
    base = next(r["copies_mean"] for r in out if r["strategy"] == "integral")
    for r in out:
        r["vs_integral"] = r["copies_mean"] / base
    return out


def _cell(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([_cell(v) for v in r.values()])


def figure(summary: list[dict], emt_rows: list[dict], path: Path, close: bool = True):
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    c_int, c_kal, c_fix, c_txt = "#1f5fbf", "#b25f17", "#808080", "#444444"
    ylab = "Copies to reach residual $10^{-8}$\n(mean and SD of 20 runs)"
    fig = plt.figure(figsize=(7.2, 6.2))
    gt = fig.add_gridspec(1, 2, left=0.115, right=0.985, top=0.895, bottom=0.565, wspace=0.36)
    gb = fig.add_gridspec(1, 1, left=0.335, right=0.985, top=0.385, bottom=0.085)
    axa, axb, axc = fig.add_subplot(gt[0, 0]), fig.add_subplot(gt[0, 1]), fig.add_subplot(gb[0, 0])

    def panel(ax, name):
        s = [r for r in summary if r["system"] == name]
        fx = sorted((r for r in s if r["copies_per_step"] > 0), key=lambda r: r["copies_per_step"])
        ok = [r for r in fx if r["converged"] == 1]
        ax.errorbar([r["copies_per_step"] for r in ok], [r["copies_mean"] for r in ok],
                    yerr=[r["copies_sd"] for r in ok], color=c_fix, marker="o", ms=3.2, lw=1.0, elinewidth=0.8,
                    capsize=0, zorder=2)
        v = {r["label"]: r["copies_mean"] for r in s if r["copies_per_step"] < 0}
        ax.axhline(v["integral"], color=c_int, lw=1.6, zorder=3)
        ax.axhline(v["kalman"], color=c_kal, lw=1.6, ls=(0, (4, 2)), zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Copies per refinement step (fixed)")
        ax.set_ylabel(ylab)
        best = min(ok, key=lambda r: r["copies_mean"])
        return fx, best, v

    fx, best, v = panel(axa, "line")
    axa.set_xlim(1.4, 3e4)
    axa.set_ylim(80, 2e5)
    axa.set_title("Line, 4 nodes: both controllers\nnear the best fixed count")
    axa.annotate(f"best fixed: {best['copies_per_step']} per step",
                 xy=(best["copies_per_step"], best["copies_mean"] * 0.78), xytext=(2.0, 120), fontsize=7,
                 color=c_txt, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    o = next(r for r in fx if r["copies_per_step"] == 6042)
    axa.annotate(f"count tuned on IEEE 118:\n{o['copies_mean'] / best['copies_mean']:.0f}x the best",
                 xy=(6042 * 0.8, o["copies_mean"]), xytext=(25, 1.8e4), fontsize=7, color=c_txt,
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    axa.text(2.6e4, v["integral"] / 1.55, "integral control", color=c_int, fontsize=8, ha="right")
    axa.text(2.6e4, v["kalman"] * 1.25, "Kalman self-tuner", color=c_kal, fontsize=8, ha="right")

    fx, best, v = panel(axb, "ieee118")
    axb.set_xlim(5, 4e8)
    axb.set_ylim(2.5e4, 2e9)
    axb.set_title("IEEE 118, 117 buses: same\ncontrollers, no retuning")
    bad_max = max(r["copies_per_step"] for r in fx if r["converged"] < 1)
    axb.axvspan(5, bad_max * 1.2, color="#e6e6e6", zorder=0, lw=0)
    axb.text(7, 1.1e9, f"{bad_max} or fewer per step,\nthe line's best (10)\nincluded: no\nconvergence in\n3000 steps",
             fontsize=7, color=c_txt, va="top")
    axb.annotate(f"best fixed: {best['copies_per_step']}", xy=(best["copies_per_step"], best["copies_mean"] * 0.8),
                 xytext=(9e3, 3.6e4), fontsize=7, color=c_txt, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    axb.text(3.5e8, v["integral"] / 1.6, "integral control", color=c_int, fontsize=8, ha="right")
    axb.text(3.5e8, v["kalman"] * 1.3, "Kalman self-tuner", color=c_kal, fontsize=8, ha="right")

    order = ["integral", "kalman", "integral, no warm start", "fixed 10 (best on the line alone)", "fixed 500",
             "fixed 6042 (best on IEEE 118)"]
    names = {"integral": "integral control", "kalman": "Kalman self-tuner",
             "integral, no warm start": "integral control, cold start",
             "fixed 10 (best on the line alone)": "fixed 10 (best for one line solve)",
             "fixed 500": "fixed 500", "fixed 6042 (best on IEEE 118)": "fixed 6042 (best for IEEE 118)"}
    cols = {"integral": c_int, "kalman": c_kal, "integral, no warm start": c_int}
    for i, lab in enumerate(order):
        pts = np.array([r["copies"] for r in emt_rows if r["strategy"] == lab], dtype=float)
        col = cols.get(lab, c_fix)
        mk = "s" if lab == "integral, no warm start" else ("D" if lab == "kalman" else "o")
        axc.scatter(pts, i + np.linspace(-0.14, 0.14, pts.size), s=13, color=col, marker=mk, zorder=3, lw=0)
        axc.plot([pts.mean()] * 2, [i - 0.32, i + 0.32], color=col, lw=1.8, zorder=4)
    axc.set_yticks(range(len(order)), [names[k] for k in order])
    axc.set_ylim(len(order) - 0.45, -0.55)
    axc.set_xscale("log")
    axc.set_xlim(1e5, 4e7)
    axc.set_xlabel("Copies for the whole run (5 runs each; bar = mean)")
    mi = np.mean([r["copies"] for r in emt_rows if r["strategy"] == "integral"])
    mf = np.mean([r["copies"] for r in emt_rows if r["strategy"] == "fixed 10 (best on the line alone)"])
    axc.set_title(f"Whole 20 ms line simulation, 1000 solves: integral control {mi / mf:.2f}x the line's best fixed count",
                  x=-0.43)
    for ax, letter, dx in ((axa, "a", -0.25), (axb, "b", -0.25), (axc, "c", -0.49)):
        ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, dpi=300)
    if close:
        plt.close(fig)
    return fig


def figure_runs(rows: list[dict], emt_rows: list[dict], path: Path, close: bool = True):
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    c_run, c_cop, c_seek, c_fix, c_txt = "#1f5fbf", "#808080", "#1b7f5a", "#303030", "#444444"
    fig = plt.figure(figsize=(7.2, 6.7))
    gt = fig.add_gridspec(1, 2, left=0.115, right=0.97, top=0.905, bottom=0.6, wspace=0.36)
    gb = fig.add_gridspec(1, 2, left=0.115, right=0.97, top=0.43, bottom=0.11, wspace=0.95, width_ratios=[1.0, 1.05])
    axa, axb = fig.add_subplot(gt[0, 0]), fig.add_subplot(gt[0, 1])
    axc, axd = fig.add_subplot(gb[0, 0]), fig.add_subplot(gb[0, 1])

    def panel(ax, name):
        s = [r for r in rows if r["system"] == name]
        fx = sorted((r for r in s if r["unit"] == "runs" and r["budget_per_step"] > 0), key=lambda r: r["budget_per_step"])
        ok = [r for r in fx if r["converged"] == 1]
        ax.errorbar([r["budget_per_step"] for r in ok], [r["hhl_runs_mean"] for r in ok],
                    yerr=[r["hhl_runs_sd"] for r in ok], color=c_fix, marker="o", ms=3.0, lw=1.0, elinewidth=0.8,
                    capsize=0, zorder=2)
        v = {r["label"]: r for r in s if r["budget_per_step"] < 0}
        ax.axhline(v["integral (copies)"]["hhl_runs_mean"], color=c_cop, lw=1.5, ls=(0, (4, 2)), zorder=3)
        ax.axhline(v["integral (runs)"]["hhl_runs_mean"], color=c_run, lw=1.6, zorder=3)
        if v["seeking (runs)"]["converged"] == 1:
            ax.axhline(v["seeking (runs)"]["hhl_runs_mean"], color=c_seek, lw=1.6, ls=(0, (6, 1.5, 1, 1.5)), zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("HHL runs per refinement step (fixed)")
        ax.set_ylabel("HHL runs to reach residual $10^{-8}$\n(mean and SD of 20 runs)")
        best = min(ok, key=lambda r: r["hhl_runs_mean"])
        return fx, best, v

    fx, best, v = panel(axa, "line")
    axa.set_xlim(3, 4e4)
    axa.set_ylim(300, 3e5)
    axa.set_title("Line, 4 nodes: run budgets beat\ncopy budgets")
    axa.annotate(f"best fixed: {best['budget_per_step']} runs per step", xy=(best["budget_per_step"], best["hhl_runs_mean"] * 0.8),
                 xytext=(4, 420), fontsize=7, color=c_txt, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    x_lab = 3.6e4
    axa.text(x_lab, v["integral (copies)"]["hhl_runs_mean"] * 1.3, "integral, copies", color=c_cop, fontsize=7,
             ha="right", va="bottom")
    axa.text(x_lab, v["integral (runs)"]["hhl_runs_mean"] * 1.12, "integral, runs", color=c_run, fontsize=7, ha="right",
             va="bottom")
    axa.text(x_lab, v["seeking (runs)"]["hhl_runs_mean"] / 1.3, "seeking, runs", color=c_seek, fontsize=7, ha="right",
             va="top")

    fx, best, v = panel(axb, "ieee118")
    axb.set_xlim(5e4, 2e10)
    axb.set_ylim(3e8, 3e11)
    axb.set_title(f"IEEE 118: the cheapest fixed budget\ntakes about {round(best['steps_mean'], -2):.0f} small steps")
    bad_max = max(r["budget_per_step"] for r in fx if r["converged"] < 1)
    axb.axvspan(5e4, bad_max * 1.3, color="#e6e6e6", zorder=0, lw=0)
    axb.text(6e4, 2.3e11, f"{bad_max:.0e} or fewer:\nno convergence\nin 3000 steps".replace("e+0", "e"), fontsize=7,
             color=c_txt, va="top")
    axb.annotate(f"best fixed: {best['budget_per_step']:.1e} runs\nper step, {best['steps_mean']:.0f} steps".replace("e+0", "e"),
                 xy=(best["budget_per_step"], best["hhl_runs_mean"] * 0.85), xytext=(1.3e6, 4.2e8), fontsize=7, color=c_txt,
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    x_lab = 4.5e5
    axb.text(x_lab, v["integral (copies)"]["hhl_runs_mean"] * 1.3, "integral, copies", color=c_cop, fontsize=7,
             va="bottom")
    axb.text(x_lab, v["integral (runs)"]["hhl_runs_mean"] / 1.3, "integral, runs", color=c_run, fontsize=7, va="top")
    axb.text(3e6, 1.6e11, "seeking, runs: no\nconvergence in 3000 steps", color=c_seek, fontsize=7, va="top")

    for name, col, mk in (("line", "#9a5b0d", "s"), ("ieee118", c_fix, "o")):
        fx = sorted((r for r in rows if r["system"] == name and r["unit"] == "runs" and r["budget_per_step"] > 0
                     and r["converged"] == 1), key=lambda r: r["budget_per_step"])
        axc.plot([r["budget_per_step"] for r in fx], [r["success_rate"] for r in fx], color=col, marker=mk, ms=3.2, lw=1.0)
        last = fx[-1]
        axc.text(last["budget_per_step"] * 1.4, last["success_rate"], "line" if name == "line" else "IEEE 118", color=col,
                 fontsize=8, va="center")
    axc.set_xscale("log")
    axc.set_yscale("log")
    axc.set_xlim(2, 1e12)
    axc.set_xlabel("HHL runs per refinement step (fixed)")
    axc.set_ylabel("Copies per HHL run\n(post-selection success rate)")
    sr = [r["success_rate"] for r in rows if r["system"] == "ieee118" and r["unit"] == "runs" and r["budget_per_step"] > 0
          and r["converged"] == 1]
    axc.set_title(f"The success rate changes {max(sr) / min(sr):.0f}-fold\nwith the budget on IEEE 118")

    order = ["integral (copies)", "fixed 10 copies", "integral (runs)", "kalman (runs)", "seeking (runs)", "fixed 30 runs"]
    names = {"integral (copies)": "integral, copies", "fixed 10 copies": "fixed 10 copies",
             "integral (runs)": "integral, runs", "kalman (runs)": "Kalman, runs", "seeking (runs)": "seeking, runs",
             "fixed 30 runs": "fixed 30 runs"}
    cols = {"integral (copies)": c_cop, "fixed 10 copies": c_cop, "integral (runs)": c_run, "kalman (runs)": "#b25f17",
            "seeking (runs)": c_seek, "fixed 30 runs": c_fix}
    marks = {"integral (copies)": "o", "fixed 10 copies": "s", "integral (runs)": "o", "kalman (runs)": "D",
             "seeking (runs)": "^", "fixed 30 runs": "s"}
    for i, lab in enumerate(order):
        pts = np.array([r["hhl_runs"] for r in emt_rows if r["strategy"] == lab], dtype=float)
        axd.scatter(pts, i + np.linspace(-0.14, 0.14, pts.size), s=13, color=cols[lab], marker=marks[lab], zorder=3, lw=0)
        axd.plot([pts.mean()] * 2, [i - 0.32, i + 0.32], color=cols[lab], lw=1.8, zorder=4)
    axd.set_yticks(range(len(order)), [names[k] for k in order])
    axd.set_ylim(len(order) - 0.45, -0.55)
    axd.set_xscale("log")
    axd.set_xlim(6e5, 4e6)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    axd.xaxis.set_major_locator(FixedLocator([6e5, 1e6, 2e6, 4e6]))
    axd.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))
    axd.xaxis.set_minor_formatter(NullFormatter())
    axd.set_xlabel("HHL runs for the whole run\n(5 runs each; bar = mean)")
    mi = np.mean([r["hhl_runs"] for r in emt_rows if r["strategy"] == "integral (copies)"])
    mr = np.mean([r["hhl_runs"] for r in emt_rows if r["strategy"] == "integral (runs)"])
    axd.set_title(f"20 ms line simulation: run budgets\nneed {mi / mr:.1f}x fewer HHL runs", x=-0.62)
    for ax, letter, dx in ((axa, "a", -0.25), (axb, "b", -0.25), (axc, "c", -0.25), (axd, "d", -0.78)):
        ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, dpi=300)
    if close:
        plt.close(fig)
    return fig


def main(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sys_, ref = systems()
    floor = solver_floor(sys_)
    write_csv(out / "feedback_systems.csv", floor)
    for r in floor:
        print(f"{r['system']}: {r['unknowns']} unknowns ({r['padded']} after padding), kappa = {r['kappa']:.1f}, "
              f"HHL with {r['clock_qubits']} clock qubits and exact readout contracts the residual by "
              f"{r['exact_readout_contraction']:.4f} per step")
    summary = sweep(sys_)
    write_csv(out / "feedback_sweep_summary.csv", summary)
    print(f"\n{'system':8s} {'strategy':12s} {'copies/step':>11s} {'converged':>9s} {'copies':>10s} {'vs best fixed':>13s}")
    for r in summary:
        if r["copies_per_step"] < 0 or r["vs_best_fixed"] == 1.0:
            print(f"{r['system']:8s} {r['label']:12s} {r['copies_per_step']:>11d} {r['converged']:>9.2f} "
                  f"{r['copies_mean']:>10.4g} {r['vs_best_fixed']:>13.3f}")
    emt_rows = emt(ref)
    emt_summary = summarize_emt(emt_rows)
    write_csv(out / "feedback_emt_summary.csv", emt_summary)
    print(f"\n{'EMT run strategy':36s} {'copies':>10s} {'HHL runs':>10s} {'steps/solve':>11s} {'max error (V)':>13s}")
    for r in emt_summary:
        print(f"{r['strategy']:36s} {r['copies_mean']:>10.4g} {r['shots_mean']:>10.4g} {r['steps_per_solve']:>11.1f} "
              f"{r['max_error_V']:>13.2e}")
    figure(summary, emt_rows, out / "feedback_refinement.png")
    run_rows = sweep_runs(sys_)
    write_csv(out / "feedback_hhl_runs_summary.csv", run_rows)
    print(f"\n{'system':8s} {'strategy':18s} {'HHL runs':>10s} {'vs best fixed':>13s}")
    for r in run_rows:
        if r["budget_per_step"] < 0 or r["vs_best_fixed"] == 1.0:
            conv = f"{r['vs_best_fixed']:>13.3f}" if r["converged"] == 1 else "  no converge"
            print(f"{r['system']:8s} {r['label']:18s} {r['hhl_runs_mean']:>10.4g} {conv}")
    emt_run_rows = emt_runs(ref)
    write_csv(out / "feedback_emt_hhl_runs_summary.csv", summarize_emt_runs(emt_run_rows))
    for r in summarize_emt_runs(emt_run_rows):
        print(f"EMT {r['strategy']:20s} HHL runs {r['hhl_runs_mean']:.4g}  copies {r['copies_mean']:.4g}  "
              f"steps/solve {r['steps_per_solve']:.1f}  max error {r['max_error_V']:.2e} V")
    figure_runs(run_rows, emt_run_rows, out / "feedback_hhl_runs.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
