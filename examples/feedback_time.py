"""Wall-clock time of feedback-controlled refinement: HHL runs against a cost per step.

Run from the repository root (needs pypower for IEEE 118 and matplotlib):

    python examples/feedback_time.py [--out DIR]

On hardware each refinement step costs ``t_step`` whatever its budget (a new
state-preparation circuit for r / ||r||, a new job) plus ``t_run`` per HHL run.
The defaults are IBM Quantum's job-time estimate (``TimeModel.ibm_estimate``):
2 s per step and 250 us + 100 us per run. In HHL runs a step then costs
``c = t_step / t_run = 5714`` runs.

1. one solve each of the line and IEEE 118 (as in feedback_refinement.py),
   from x = 0 to a relative residual of 1e-8, 20 seeded runs per setting:
   fixed run budgets (swept), and the integral, seeking and Kalman
   controllers given step costs from 0 to 57143 runs
   (t_step = 0 to 20 s);
2. the whole 20 ms line energization (1000 solves) at the IBM estimate,
   5 seeded runs per strategy.

Writes time_single_solve_runs.csv (one row per solve), time_single_solve_summary.csv,
time_emt_runs.csv (one row per run), time_emt_summary.csv and feedback_time.png to
benchmarks/feedback, or into the folder given with --out. Takes about a minute.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.linsolve.feedback import budget_with_step_cost, solver_state

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "feedback"
sys.path.insert(0, str(HERE))
from feedback_refinement import DT, T_END, TOL, line_circuit, systems, write_csv  # noqa: E402

IBM = qt.TimeModel.ibm_estimate()
T_RUN = IBM.run_seconds
STEP_TIMES = [0.0, 0.002, 0.02, 0.2, 2.0, 20.0]
SEEDS = range(20)
EMT_SEEDS = range(5)
MAX_STEPS = 3000
FIXED_GRIDS = {
    "line": np.unique(np.round(np.geomspace(5, 1e5, 22)).astype(int)).tolist(),
    "ieee118": np.unique(np.round(np.geomspace(1e5, 1e10, 16)).astype(int)).tolist(),
}
EMT_FIXED = [30, 100, 300, 1000, 3000, 10000]


def controllers(dim: int, c: float) -> dict:
    """The three controllers with step cost c (runs); c = 0 gives them no step cost."""
    first = budget_with_step_cost(math.e * dim, c)
    return {
        "integral": lambda: qt.IntegralShots(first=round(first), unit="runs", step_cost=c),
        "seeking": lambda: qt.SeekingShots(first=round(first), unit="runs", step_cost=c),
        "kalman": lambda: qt.KalmanShots(dim=dim, first=round(first), unit="runs", step_cost=c),
    }


def single_solves(sys_: dict) -> list[dict]:
    """One row per solve: steps and HHL runs, so the time follows for any t_step."""
    rows = []
    for name, s in sys_.items():
        x_true = np.linalg.solve(s["A"], s["b"])
        cfgs = [(f"fixed {M}", "fixed", M, 0.0, (lambda M=M: qt.FixedShots(M, unit="runs")))
                for M in FIXED_GRIDS[name]]
        for t_step in STEP_TIMES:
            c = t_step / T_RUN
            for kind, make in controllers(s["dim"], c).items():
                cfgs.append((f"{kind}, c={c:.6g}", kind, -1, c, make))
        for label, kind, budget, c, make in cfgs:
            for seed in SEEDS:
                ctl = make()
                o = qt.refine(s["A"], s["b"], solver_state(s["hhl"]), ctl, tol=TOL, max_steps=MAX_STEPS, rng=seed)
                err = np.linalg.norm(o.x - x_true) / np.linalg.norm(x_true)
                rows.append({"system": name, "label": label, "kind": kind, "budget_per_step": budget, "step_cost": c,
                             "seed": seed, "converged": bool(o.converged), "steps": o.steps,
                             "hhl_runs": o.total_runs, "copies": o.total_copies, "rel_error": err,
                             "budget_end": ctl.describe().get("budget_now", budget)})
    return rows


def summarize_single(rows: list[dict]) -> list[dict]:
    """Time per solve at each t_step. Fixed budgets and controllers given c = 0 are
    timed at every t_step; a controller given c > 0 only at its own t_step."""
    out = []
    for name in dict.fromkeys(r["system"] for r in rows):
        for t_step in STEP_TIMES:
            c_here = t_step / T_RUN
            groups = {}
            for r in rows:
                if r["system"] != name:
                    continue
                if r["kind"] == "fixed":
                    key = (r["label"], "fixed")
                elif r["step_cost"] == 0.0:
                    key = (f"{r['kind']} (no step cost)", r["kind"])
                elif math.isclose(r["step_cost"], c_here):
                    key = (f"{r['kind']} (step cost)", r["kind"])
                else:
                    continue
                groups.setdefault(key, []).append(r)
            if t_step == 0.0:  # step cost 0: the two controller groups are the same runs
                groups = {k: v for k, v in groups.items() if "(step cost)" not in k[0]}
            block = []
            for (label, kind), sub in groups.items():
                steps = np.array([r["steps"] for r in sub], dtype=float)
                runs = np.array([r["hhl_runs"] for r in sub], dtype=float)
                sec = steps * t_step + runs * T_RUN
                block.append({"system": name, "step_seconds": t_step, "step_cost_runs": c_here, "strategy": label,
                              "kind": kind, "budget_per_step": sub[0]["budget_per_step"], "solves": len(sub),
                              "converged": float(np.mean([r["converged"] for r in sub])),
                              "steps_mean": steps.mean(), "hhl_runs_mean": runs.mean(), "seconds_mean": sec.mean(),
                              "seconds_sd": sec.std(ddof=1),
                              "budget_end_geomean": float(np.exp(np.mean(np.log([r["budget_end"] for r in sub])))),
                              "rel_error_max": max(r["rel_error"] for r in sub)})
            best = min((b for b in block if b["kind"] == "fixed" and b["converged"] == 1.0),
                       key=lambda b: b["seconds_mean"])
            for b in block:
                b["vs_best_fixed"] = b["seconds_mean"] / best["seconds_mean"] if b["converged"] == 1.0 else float("nan")
                b["best_fixed_budget"] = best["budget_per_step"]
            out.extend(block)
    return out


def emt(ref: qt.SimulationResult, model: qt.TimeModel = IBM) -> list[dict]:
    """The whole line run, one row per seeded run."""
    c = model.step_cost
    strategies = {}
    for kind, make in controllers(4, 0.0).items():
        strategies[f"{kind} (no step cost)"] = make
    for kind, make in controllers(4, c).items():
        strategies[f"{kind} (step cost)"] = make
    for M in EMT_FIXED:
        strategies[f"fixed {M}"] = (lambda M=M: qt.FixedShots(M, unit="runs"))
    rows = []
    for label, make in strategies.items():
        for seed in EMT_SEEDS:
            fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), make(), tol=TOL, seed=seed, max_steps=MAX_STEPS,
                                   time_model=model)
            res = qt.simulate(line_circuit(), DT, T_END, solver=fb)
            info = res.solver
            rows.append({"strategy": label, "seed": seed, "seconds": info["seconds"], "hhl_runs": info["hhl_runs"],
                         "steps": info["quantum_calls"], "steps_per_solve": info["steps_mean"],
                         "unconverged": info["unconverged"], "max_error_V": res.max_error(ref),
                         "budget_end": info.get("budget_now", info.get("budget"))})
    return rows


def summarize_emt(rows: list[dict], model: qt.TimeModel = IBM) -> list[dict]:
    out = []
    for label in dict.fromkeys(r["strategy"] for r in rows):
        sub = [r for r in rows if r["strategy"] == label]
        sec = np.array([r["seconds"] for r in sub], dtype=float)
        out.append({"strategy": label, "step_seconds": model.step_seconds, "run_seconds": model.run_seconds,
                    "seconds_mean": sec.mean(), "seconds_sd": sec.std(ddof=1), "hours_mean": sec.mean() / 3600.0,
                    "steps_mean": np.mean([r["steps"] for r in sub]),
                    "steps_per_solve": np.mean([r["steps_per_solve"] for r in sub]),
                    "hhl_runs_mean": np.mean([r["hhl_runs"] for r in sub]),
                    "step_share": np.mean([r["steps"] * model.step_seconds / r["seconds"] for r in sub]),
                    "unconverged": int(sum(r["unconverged"] for r in sub)),
                    "max_error_V": max(r["max_error_V"] for r in sub)})
    base = next(r["seconds_mean"] for r in out if r["strategy"] == "integral (no step cost)")
    for r in out:
        r["vs_integral_no_step_cost"] = r["seconds_mean"] / base
    return out


KIND_STYLE = {"integral": ("#1f5fbf", "o"), "seeking": ("#1b7f5a", "^"), "kalman": ("#b25f17", "D")}
KIND_NAME = {"integral": "integral", "seeking": "seeking", "kalman": "Kalman"}


def _controller_points(ax, pts, yscale=1.0, size=34):
    """pts: list of (kind, with_step_cost, budget, value); open marker = no step cost."""
    for kind, with_cost, budget, value in pts:
        col, mk = KIND_STYLE[kind]
        ax.scatter([budget], [value * yscale], s=size, marker=mk, zorder=5, linewidths=1.1,
                   facecolors=col if with_cost else "white", edgecolors=col)


def figure(summary: list[dict], emt_rows: list[dict], path: Path, model: qt.TimeModel = IBM, close: bool = True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    })
    c_fix, c_free, c_txt = "#303030", "#9a9a9a", "#444444"
    t_ibm = model.step_seconds
    fig = plt.figure(figsize=(7.2, 7.0))
    g = fig.add_gridspec(2, 2, left=0.105, right=0.965, top=0.86, bottom=0.085, wspace=0.34, hspace=0.62)
    axa, axb, axc, axd = (fig.add_subplot(g[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))

    def single(ax, name, scale):
        s = [r for r in summary if r["system"] == name]
        at = {t: sorted((r for r in s if r["kind"] == "fixed" and r["step_seconds"] == t),
                        key=lambda r: r["budget_per_step"]) for t in (0.0, t_ibm)}
        ok = [r for r in at[t_ibm] if r["converged"] == 1.0]
        ax.errorbar([r["budget_per_step"] for r in ok], [r["seconds_mean"] * scale for r in ok],
                    yerr=[r["seconds_sd"] * scale for r in ok], color=c_fix, marker="o", ms=2.6, lw=1.0,
                    elinewidth=0.7, capsize=0, zorder=3)
        free = [r for r in at[0.0] if r["converged"] == 1.0]
        ax.plot([r["budget_per_step"] for r in free], [r["seconds_mean"] * scale for r in free], color=c_free,
                lw=1.0, ls=(0, (4, 2)), zorder=2)
        pts = []
        for r in s:
            if r["kind"] == "fixed" or r["converged"] < 1.0:
                continue
            if r["step_seconds"] == t_ibm:  # a controller sits at its mean runs per step
                pts.append((r["kind"], "(step cost)" in r["strategy"], r["hhl_runs_mean"] / r["steps_mean"],
                            r["seconds_mean"]))
        _controller_points(ax, pts, scale)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("HHL runs per refinement step")
        best = {t: min((v for v in at[t] if v["converged"] == 1.0), key=lambda v: v["seconds_mean"]) for t in at}
        bad = [r["budget_per_step"] for r in at[t_ibm] if r["converged"] < 1.0]
        return best, bad, s

    # (a) line, one solve
    best, _, s = single(axa, "line", 1.0)
    axa.set_ylabel("Time per solve (s)\n(mean and SD of 20 runs)")
    axa.set_xlim(3, 2.5e5)
    axa.set_ylim(0.12, 4e3)
    b0, b2 = best[0.0], best[t_ibm]
    axa.set_title(f"Line, one solve: with {t_ibm:g} s steps the best\nbudget rises from {b0['budget_per_step']} "
                  f"to {b2['budget_per_step']} runs per step")
    axa.text(150, 0.4, "steps free\n(runs only)", color=c_free, fontsize=7, va="center")
    axa.text(7e4, 290, f"{t_ibm:g} s per step", color=c_fix, fontsize=7, ha="center")
    axa.annotate("no step cost\n(open markers)", xy=(45, 62), xytext=(4.2, 9.5), fontsize=7, color=c_txt,
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    axa.annotate("with the step cost\n(filled markers)", xy=(1700, 33), xytext=(120, 420), fontsize=7,
                 color=c_txt, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))

    # (b) IEEE 118, one solve, in hours
    best, bad, s = single(axb, "ieee118", 1.0 / 3600.0)
    axb.set_ylabel("Time per solve (h)\n(mean and SD of 20 runs)")
    axb.set_xlim(4e4, 3e10)
    axb.set_ylim(40, 2e4)
    b2 = best[t_ibm]
    share = b2["steps_mean"] * t_ibm / b2["seconds_mean"]
    axb.set_title(f"IEEE 118, one solve: runs dominate, the\n{t_ibm:g} s steps add {100 * share:.1f} % at the best budget")
    if bad:
        axb.axvspan(4e4, max(bad) * 1.3, color="#e6e6e6", zorder=0, lw=0)
        axb.text(5e4, 1.6e4, "no convergence\nin 3000 steps", fontsize=7, color=c_txt, va="top")
    axb.annotate(f"best: {b2['budget_per_step']:.2g} runs per step,\n{b2['steps_mean']:.0f} steps, "
                 f"{b2['seconds_mean'] / 3600:.0f} h".replace("e+0", "e"),
                 xy=(b2["budget_per_step"], b2["seconds_mean"] / 3600 * 0.9), xytext=(9e5, 48), fontsize=7,
                 color=c_txt, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    integ = [r for r in s if r["step_seconds"] == t_ibm and r["kind"] == "integral"]
    xi = float(np.exp(np.mean(np.log([r["hhl_runs_mean"] / r["steps_mean"] for r in integ]))))
    yi = float(np.mean([r["seconds_mean"] for r in integ])) / 3600.0
    axb.annotate("integral: with and without\nthe step cost, same place", xy=(xi * 0.8, yi * 1.12), xytext=(3e5, 1.6e3),
                 fontsize=7, color=c_txt, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    axb.text(2.5e10, 1.5e4, "seeking: no convergence\nin 3000 steps, either way", fontsize=7,
             color=KIND_STYLE["seeking"][0], ha="right", va="top")

    # (c) whole 20 ms line run at the IBM estimate, in hours
    groups = {}
    for r in emt_rows:
        groups.setdefault(r["strategy"], []).append(r)
    fixed = sorted(((int(k.split()[1]), v) for k, v in groups.items() if k.startswith("fixed")), key=lambda kv: kv[0])
    hrs = lambda v: np.array([r["seconds"] for r in v], dtype=float) / 3600.0  # noqa: E731
    axc.errorbar([m for m, _ in fixed], [hrs(v).mean() for _, v in fixed], yerr=[hrs(v).std(ddof=1) for _, v in fixed],
                 color=c_fix, marker="o", ms=2.6, lw=1.0, elinewidth=0.7, capsize=0, zorder=3)
    pts = []
    for k, v in groups.items():
        if k.startswith("fixed"):
            continue
        kind = k.split()[0]
        per_step = np.mean([r["hhl_runs"] for r in v]) / np.mean([r["steps"] for r in v])
        pts.append((kind, "(step cost)" in k, per_step, hrs(v).mean()))
    _controller_points(axc, pts)
    axc.set_xscale("log")
    axc.set_yscale("log")
    axc.set_xlim(8, 3e4)
    axc.set_ylim(2.5, 30)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    axc.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20]))
    axc.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axc.yaxis.set_minor_formatter(NullFormatter())
    best_c = min(fixed, key=lambda kv: hrs(kv[1]).mean())
    axc.annotate(f"best fixed: {best_c[0]} runs per step, {hrs(best_c[1]).mean():.1f} h",
                 xy=(best_c[0], hrs(best_c[1]).mean() * 0.93), xytext=(60, 2.8), fontsize=7, color=c_txt,
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    f30 = dict(fixed)[30]
    axc.text(30 * 1.25, hrs(f30).mean() * 1.05, f"fixed 30: fewest HHL runs, {hrs(f30).mean():.1f} h",
             fontsize=7, color=c_txt, va="bottom")
    axc.set_xlabel("HHL runs per refinement step")
    axc.set_ylabel("Time for the whole run (h)\n(mean and SD of 5 runs)")
    ti = hrs(groups["integral (no step cost)"]).mean() / hrs(groups["integral (step cost)"]).mean()
    axc.set_title(f"Whole 20 ms line run, 1000 solves: the step\ncost cuts integral control's time {ti:.1f}x")

    # (d) step-time sweep, line, time over the best fixed budget at each step time
    s = [r for r in summary if r["system"] == "line" and r["kind"] != "fixed" and r["step_seconds"] > 0]
    for kind, (col, mk) in KIND_STYLE.items():
        for with_cost in (False, True):
            tag = "(step cost)" if with_cost else "(no step cost)"
            rr = sorted((r for r in s if r["kind"] == kind and tag in r["strategy"]), key=lambda r: r["step_seconds"])
            axd.plot([r["step_seconds"] for r in rr], [r["vs_best_fixed"] for r in rr], color=col,
                     marker=mk, ms=3.6, lw=1.2 if with_cost else 1.0, ls="-" if with_cost else (0, (4, 2)),
                     markerfacecolor=col if with_cost else "white", zorder=4 if with_cost else 3)
            if not with_cost:
                axd.text(rr[-1]["step_seconds"] * 1.35, rr[-1]["vs_best_fixed"], f"{KIND_NAME[kind]}, no step cost",
                         color=col, fontsize=7, va="center")
    axd.axvline(t_ibm, color="#bbbbbb", lw=0.8, ls=":", zorder=1)
    axd.text(t_ibm * 0.85, 11, "IBM\nestimate", fontsize=7, color=c_txt, ha="right", va="center")
    axd.text(30, 1.0, "all three with\nthe step cost", fontsize=7, color=c_txt, va="center")
    axd.set_xscale("log")
    axd.set_yscale("log")
    axd.set_xlim(1e-3, 2e3)
    axd.set_ylim(0.7, 20)
    axd.set_xticks([1e-3, 1e-2, 1e-1, 1, 10])
    axd.set_xlabel("Time per refinement step (s)")
    axd.set_ylabel("Time per solve over the best\nfixed budget's (line, 20 runs)")
    worst = max(r["vs_best_fixed"] for r in s if "(step cost)" in r["strategy"] and r["step_seconds"] >= 0.2)
    axd.set_title(f"Line: from 0.2 s per step, all three stay\nwithin {100 * (worst - 1):.0f} % of the best "
                  f"fixed budget")

    handles = [Line2D([], [], color=KIND_STYLE[k][0], marker=KIND_STYLE[k][1], ls="none", ms=5,
                      label=f"{KIND_NAME[k]} control") for k in KIND_STYLE]
    handles += [Line2D([], [], color=c_fix, marker="o", ms=3, lw=1.0, label="fixed budget"),
                Line2D([], [], color="#666666", marker="o", ms=5, ls="none", markerfacecolor="white",
                       label="open: no step cost"),
                Line2D([], [], color="#666666", marker="o", ms=5, ls="none", label="filled: with the step cost")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.54, 1.0),
               handletextpad=0.4, columnspacing=1.6, fontsize=8)
    for ax, letter in ((axa, "a"), (axb, "b"), (axc, "c"), (axd, "d")):
        ax.text(-0.24, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if close:
        plt.close(fig)
    return fig


def main(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sys_, ref = systems()
    rows = single_solves(sys_)
    write_csv(out / "time_single_solve_runs.csv", rows)
    summary = summarize_single(rows)
    write_csv(out / "time_single_solve_summary.csv", summary)
    emt_rows = emt(ref)
    write_csv(out / "time_emt_runs.csv", emt_rows)
    emt_summary = summarize_emt(emt_rows)
    write_csv(out / "time_emt_summary.csv", emt_summary)
    figure(summary, emt_rows, out / "feedback_time.png")
    for name in ("line", "ieee118"):
        r = [b for b in summary if b["system"] == name and b["step_seconds"] == IBM.step_seconds]
        best = next(b for b in r if b["kind"] == "fixed" and b["vs_best_fixed"] == 1.0)
        print(f"{name}: best fixed {best['budget_per_step']} runs per step, {best['seconds_mean']:.4g} s per solve")
        for b in r:
            if b["kind"] != "fixed":
                print(f"  {b['strategy']:32s} {b['seconds_mean']:10.4g} s  {b['vs_best_fixed']:6.3f} x best fixed")
    for r in emt_summary:
        print(f"20 ms run, {r['strategy']:32s} {r['hours_mean']:6.2f} h  {r['steps_per_solve']:5.1f} steps per solve")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
