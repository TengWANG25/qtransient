"""Where HHL's success rate depends on the budget: pacing shot budgets to the step limit.

Run from the repository root (needs pypower for IEEE 118 and matplotlib):

    python examples/feedback_deadline.py [--out DIR]

1. Mechanism, IEEE 118: fixed run budgets from x = 0 for 400 steps or until
   the relative residual reaches 1e-10 (5 seeds). In the second half of each
   run: the success rate p, the copies and the
   progress -ln rho per step, and the residual's effective eigenvalue
   lam_eff = ||r|| / ||A^-1 r||, from which HHL's success rate should be
   about (C / lam_eff)^2 (C: HHL's rotation constant, eigenvalues scaled).
2. One solve each of the line and IEEE 118 to a relative residual of 1e-8
   (20 seeds, at most 3000 steps), with steps free and at the IBM estimate
   (2 s per step, 350 us per run): fixed run budgets (swept), the
   integral, seeking and Kalman controllers, and DeadlineShots.
3. The step limit, IEEE 118, steps free: DeadlineShots and fixed budgets
   for limits of 1000 to 10000 steps (20 seeds each).
4. The whole 20 ms line run (1000 solves, 5 seeds each), with steps free and
   at the IBM estimate: fixed run budgets, the integral controller and
   DeadlineShots.

Writes deadline_mechanism.csv, deadline_single_solve_runs.csv (one row per
solve), deadline_single_solve_summary.csv, deadline_step_limit_runs.csv (one
row per solve), deadline_step_limit_summary.csv, deadline_emt_runs.csv (one
row per run), deadline_emt_summary.csv and feedback_deadline.png to
benchmarks/feedback, or into the folder given with --out. Takes a few minutes.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.linsolve.feedback import budget_with_step_cost, solver_state
from qtransient.linsolve.readout import tomography

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "benchmarks" / "feedback"
sys.path.insert(0, str(HERE))
from feedback_refinement import DT, T_END, TOL, line_circuit, systems, write_csv  # noqa: E402

IBM = qt.TimeModel.ibm_estimate()
T_RUN = IBM.run_seconds
STEP_COSTS = {"steps free": 0.0, "IBM estimate": IBM.step_cost}
SEEDS = range(20)
EMT_SEEDS = range(5)
MAX_STEPS = 3000
FIXED_GRIDS = {
    "line": np.unique(np.round(np.geomspace(5, 1e5, 22)).astype(int)).tolist(),
    "ieee118": np.unique(np.round(np.geomspace(1e5, 1e10, 16)).astype(int)).tolist(),
}
MECH_BUDGETS = [100_000, 215_443, 464_159, 1_000_000, 2_154_435, 4_641_589, 10_000_000, 21_544_347, 46_415_888]
LIMITS = [1000, 2000, 3000, 5000, 10000]
LIMIT_FIXED = [100_000, 215_443, 464_159, 1_000_000, 2_154_435, 4_641_589]
EMT_FIXED = [10, 20, 30, 50, 100, 300, 1000, 3000, 10000]


def controllers(dim: int, c: float) -> dict:
    """The integral, seeking and Kalman controllers and DeadlineShots, all given step cost c (HHL runs) and the same first budget."""
    first = round(budget_with_step_cost(math.e * dim, c))
    return {
        "integral": lambda: qt.IntegralShots(first=first, unit="runs", step_cost=c),
        "seeking": lambda: qt.SeekingShots(first=first, unit="runs", step_cost=c),
        "kalman": lambda: qt.KalmanShots(dim=dim, first=first, unit="runs", step_cost=c),
        "deadline": lambda: qt.DeadlineShots(first=first, unit="runs", step_cost=c),
    }


# ------------------------------------------------------------------ mechanism
def mechanism(s: dict, steps: int = 400, seeds=range(5)) -> list[dict]:
    A, b = s["A"], s["b"]
    hhl = s["hhl"]
    state = solver_state(hhl)
    lam, V = np.linalg.eigh(A)
    scale = lam[-1]  # HHL scales the eigenvalues by the largest one
    rows = []
    for M in MECH_BUDGETS:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            x = np.zeros_like(b)
            r = b.copy()
            rec = []
            for _ in range(steps):
                nr = float(np.linalg.norm(r))
                rh = r / nr
                lam_eff = 1.0 / math.sqrt(float(np.sum((V.T @ rh) ** 2 / lam**2)))
                u, p = state(rh)
                n = int(rng.binomial(M, p))
                if n >= 2:
                    uh = tomography(u, n, rng)
                    au = A @ uh
                    x = x + (float(r @ au) / float(au @ au)) * uh
                r_new = b - A @ x
                nr_new = float(np.linalg.norm(r_new))
                rec.append((p, n, -math.log(nr_new / nr), lam_eff))
                r = r_new
                if nr_new / np.linalg.norm(b) < 1e-10:  # stop well above the round-off floor
                    break
            late = rec[len(rec) // 2:]  # second half of the run
            p, n, L, le = (np.array(v, dtype=float) for v in zip(*late))
            rows.append({"budget_per_step": M, "seed": seed, "steps_used": len(late), "success_rate": p.mean(),
                         "copies_per_step": n.mean(), "progress_per_step": L.mean(),
                         "progress_per_run": L.mean() / M, "lam_eff": le.mean(),
                         "predicted_success_rate": float(np.mean((hhl._c / (le / scale)) ** 2))})
    return rows


# ------------------------------------------------------------- single solves
def single_solves(sys_: dict) -> list[dict]:
    rows = []
    for name, s in sys_.items():
        x_true = np.linalg.solve(s["A"], s["b"])
        st = solver_state(s["hhl"])
        cfgs = [(f"fixed {M}", "fixed", M, 0.0, (lambda M=M: qt.FixedShots(M, unit="runs"))) for M in FIXED_GRIDS[name]]
        for cost_name, c in STEP_COSTS.items():
            for label, make in controllers(s["dim"], c).items():
                cfgs.append((label, label.split()[0], -1, c, make))
        for label, kind, budget, c, make in cfgs:
            for seed in SEEDS:
                o = qt.refine(s["A"], s["b"], st, make(), tol=TOL, max_steps=MAX_STEPS, rng=seed)
                err = np.linalg.norm(o.x - x_true) / np.linalg.norm(x_true)
                rows.append({"system": name, "strategy": label, "kind": kind, "budget_per_step": budget,
                             "step_cost": c, "seed": seed, "converged": bool(o.converged), "steps": o.steps,
                             "hhl_runs": o.total_runs, "copies": o.total_copies, "rel_error": err})
    return rows


def summarize_single(rows: list[dict]) -> list[dict]:
    out = []
    for name in dict.fromkeys(r["system"] for r in rows):
        for cost_name, c in STEP_COSTS.items():
            groups = {}
            for r in rows:
                if r["system"] == name and (r["kind"] == "fixed" or math.isclose(r["step_cost"], c)):
                    groups.setdefault(r["strategy"], []).append(r)
            block = []
            for label, sub in groups.items():
                steps = np.array([r["steps"] for r in sub], dtype=float)
                runs = np.array([r["hhl_runs"] for r in sub], dtype=float)
                sec = (steps * c + runs) * T_RUN
                block.append({"system": name, "step_cost": cost_name, "step_cost_runs": c, "strategy": label,
                              "kind": sub[0]["kind"], "budget_per_step": sub[0]["budget_per_step"],
                              "converged": float(np.mean([r["converged"] for r in sub])), "steps_mean": steps.mean(),
                              "hhl_runs_mean": runs.mean(), "seconds_mean": sec.mean(), "seconds_sd": sec.std(ddof=1),
                              "rel_error_max": max(r["rel_error"] for r in sub)})
            best = min((b for b in block if b["kind"] == "fixed" and b["converged"] == 1.0),
                       key=lambda b: b["seconds_mean"])
            for b in block:
                b["vs_best_fixed"] = b["seconds_mean"] / best["seconds_mean"] if b["converged"] == 1.0 else float("nan")
                b["best_fixed_budget"] = best["budget_per_step"]
            out.extend(block)
    return out


# ----------------------------------------------------------------- step limit
def step_limit(s: dict) -> list[dict]:
    st = solver_state(s["hhl"])
    rows = []
    for M in LIMIT_FIXED:
        for seed in SEEDS:
            o = qt.refine(s["A"], s["b"], st, qt.FixedShots(M, unit="runs"), tol=TOL, max_steps=max(LIMITS), rng=seed)
            rows.append({"strategy": f"fixed {M}", "budget_per_step": M, "step_limit": max(LIMITS), "seed": seed,
                         "converged": bool(o.converged), "steps": o.steps, "hhl_runs": o.total_runs})
    for limit in LIMITS:
        for seed in SEEDS:
            ctl = qt.DeadlineShots(first=round(math.e * s["dim"]), unit="runs")
            o = qt.refine(s["A"], s["b"], st, ctl, tol=TOL, max_steps=limit, rng=seed)
            rows.append({"strategy": "deadline", "budget_per_step": -1, "step_limit": limit, "seed": seed,
                         "converged": bool(o.converged), "steps": o.steps, "hhl_runs": o.total_runs})
    return rows


def summarize_step_limit(rows: list[dict]) -> list[dict]:
    out = []
    fixed = {}
    for r in rows:
        if r["budget_per_step"] > 0:
            fixed.setdefault(r["budget_per_step"], []).append(r)
    for limit in LIMITS:
        ok = [(M, v) for M, v in fixed.items() if all(r["converged"] and r["steps"] <= limit for r in v)]
        M, v = min(ok, key=lambda kv: np.mean([r["hhl_runs"] for r in kv[1]]))
        dl = [r for r in rows if r["strategy"] == "deadline" and r["step_limit"] == limit]
        runs_f = np.array([r["hhl_runs"] for r in v], dtype=float)
        runs_d = np.array([r["hhl_runs"] for r in dl], dtype=float)
        out.append({"step_limit": limit, "best_fixed_budget": M, "best_fixed_runs_mean": runs_f.mean(),
                    "best_fixed_runs_sd": runs_f.std(ddof=1), "best_fixed_steps_mean": np.mean([r["steps"] for r in v]),
                    "deadline_converged": float(np.mean([r["converged"] for r in dl])),
                    "deadline_runs_mean": runs_d.mean(), "deadline_runs_sd": runs_d.std(ddof=1),
                    "deadline_steps_mean": np.mean([r["steps"] for r in dl]),
                    "deadline_steps_max": int(max(r["steps"] for r in dl)),
                    "deadline_vs_best_fixed": runs_d.mean() / runs_f.mean()})
    return out


# ------------------------------------------------------------------ 20 ms run
def emt(ref: qt.SimulationResult) -> list[dict]:
    strategies = {f"fixed {M}": ("fixed", 0.0, lambda M=M: qt.FixedShots(M, unit="runs")) for M in EMT_FIXED}
    for cost_name, c in STEP_COSTS.items():
        for label in ("integral", "deadline"):
            strategies[f"{label}, {cost_name}"] = (label.split()[0], c, controllers(4, c)[label])
    rows = []
    for label, (kind, c, make) in strategies.items():
        for seed in EMT_SEEDS:
            fb = qt.FeedbackSolver(qt.HHLSolver(clock_qubits=5), make(), tol=TOL, seed=seed, max_steps=MAX_STEPS)
            res = qt.simulate(line_circuit(), DT, T_END, solver=fb)
            info = res.solver
            rows.append({"strategy": label, "kind": kind, "step_cost": c, "seed": seed, "hhl_runs": info["hhl_runs"],
                         "steps": info["quantum_calls"], "steps_per_solve": info["steps_mean"],
                         "unconverged": info["unconverged"], "max_error_V": res.max_error(ref)})
    return rows


def summarize_emt(rows: list[dict]) -> list[dict]:
    out = []
    for cost_name, c in STEP_COSTS.items():
        groups = {}
        for r in rows:
            if r["kind"] == "fixed" or math.isclose(r["step_cost"], c):
                groups.setdefault(r["strategy"], []).append(r)
        block = []
        for label, sub in groups.items():
            sec = np.array([(r["steps"] * c + r["hhl_runs"]) * T_RUN for r in sub])
            block.append({"step_cost": cost_name, "strategy": label, "kind": sub[0]["kind"],
                          "hhl_runs_mean": np.mean([r["hhl_runs"] for r in sub]), "hours_mean": sec.mean() / 3600,
                          "hours_sd": sec.std(ddof=1) / 3600, "steps_per_solve": np.mean([r["steps_per_solve"] for r in sub]),
                          "unconverged": int(sum(r["unconverged"] for r in sub)),
                          "max_error_V": max(r["max_error_V"] for r in sub)})
        best = min((b for b in block if b["kind"] == "fixed" and b["unconverged"] == 0), key=lambda b: b["hours_mean"])
        for b in block:
            b["vs_best_fixed"] = b["hours_mean"] / best["hours_mean"]
            b["best_fixed"] = best["strategy"]
        out.extend(block)
    return out


# --------------------------------------------------------------------- figure
def figure(mech: list[dict], single: list[dict], limit: list[dict], emt_sum: list[dict], path: Path,
           close: bool = True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    })
    c_line, c_118, c_txt, c_fix = "#9a5b0d", "#303030", "#444444", "#808080"
    styles = {"integral": ("#1f5fbf", "o"), "seeking": ("#1b7f5a", "^"), "kalman": ("#b25f17", "s"),
              "deadline": ("#c0392b", "D")}
    fig = plt.figure(figsize=(7.2, 7.0))
    g = fig.add_gridspec(2, 2, left=0.105, right=0.965, top=0.9, bottom=0.08, wspace=0.5, hspace=0.6)
    axa, axb, axc, axd = (fig.add_subplot(g[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))

    # (a) runs per unit of progress against the fixed budget, each system relative to its cheapest budget
    for name, col, mk, lab in (("line", c_line, "s", "line"), ("ieee118", c_118, "o", "IEEE 118")):
        fx = sorted((r for r in single if r["system"] == name and r["kind"] == "fixed" and r["step_cost_runs"] == 0.0),
                    key=lambda r: r["budget_per_step"])
        ok = [r for r in fx if r["converged"] == 1.0]
        best = min(ok, key=lambda r: r["hhl_runs_mean"])
        axa.plot([r["budget_per_step"] / best["budget_per_step"] for r in ok],
                 [r["hhl_runs_mean"] / best["hhl_runs_mean"] for r in ok], color=col, marker=mk, ms=3.2, lw=1.1)
        bad = [r for r in fx if r["converged"] < 1.0]
        if bad:
            axa.scatter([r["budget_per_step"] / best["budget_per_step"] for r in bad], [1.0] * len(bad), marker="x",
                        s=22, color=col, lw=1.0, zorder=4)
            axa.annotate("x: no convergence\nin 3000 steps", xy=(bad[0]["budget_per_step"] / best["budget_per_step"], 1.05),
                         xytext=(0.06, 12), fontsize=7, color=c_txt,
                         arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
        last = ok[-1]
        axa.text(last["budget_per_step"] / best["budget_per_step"] * 1.4, last["hhl_runs_mean"] / best["hhl_runs_mean"],
                 lab, color=col, fontsize=8, va="center")
    axa.set_xscale("log")
    axa.set_yscale("log")
    axa.set_xlim(0.05, 1e6)
    axa.set_ylim(0.8, 900)
    axa.set_xlabel("Fixed runs per step / cheapest fixed budget")
    axa.set_ylabel("HHL runs to reach 1e-8 / cheapest\n(mean of 20 runs, steps free)")
    axa.set_title("IEEE 118: cheapest fixed budget is the\nsmallest that converges in 3000 steps")

    # (b) success rate against the budget on IEEE 118, measured and predicted from lam_eff
    bud = sorted({r["budget_per_step"] for r in mech})
    pm = [np.mean([r["success_rate"] for r in mech if r["budget_per_step"] == M]) for M in bud]
    pp = [np.mean([r["predicted_success_rate"] for r in mech if r["budget_per_step"] == M]) for M in bud]
    cp = [np.mean([r["copies_per_step"] for r in mech if r["budget_per_step"] == M]) for M in bud]
    axb.plot(bud, pm, color=c_118, marker="o", ms=3.4, lw=1.1)
    axb.plot(bud, pp, color="#2a9d8f", marker="x", ms=4.2, lw=1.0, ls=(0, (4, 2)))
    axb.set_xscale("log")
    axb.set_yscale("log")
    axb.set_xlabel("Fixed runs per step (IEEE 118)")
    axb.set_ylabel("Post-selection success rate\n(second half of each run, 5 runs)")
    i0, i1 = bud.index(1_000_000), bud.index(46_415_888)
    dev = max(abs(r["predicted_success_rate"] / r["success_rate"] - 1.0) for r in mech)
    axb.set_title(f"The residual sets the success rate:\nmeasured p within {100 * dev:.1f} % of (C / $\\lambda_{{eff}}$)$^2$")
    axb.text(bud[0] * 1.1, pm[0] / 2.2, "measured", color=c_118, fontsize=8, va="top")
    axb.text(bud[0] * 1.1, pm[0] / 7.0, "(C / $\\lambda_{eff}$)$^2$, predicted", color="#2a9d8f", fontsize=8, va="top")
    axb.text(bud[0] * 1.1, pm[-1] * 1.3,
             f"copies per step: {cp[i0]:.0f} at {bud[i0]:.0e},\n{cp[i1]:.0f} at {bud[i1]:.1e} runs per step".replace("e+0", "e"),
             fontsize=7, color=c_txt, va="bottom")

    # (c) IEEE 118: HHL runs against the step limit
    L = [r["step_limit"] for r in limit]
    axc.errorbar(L, [r["best_fixed_runs_mean"] for r in limit], yerr=[r["best_fixed_runs_sd"] for r in limit],
                 color=c_fix, marker="o", ms=3.2, lw=1.0, elinewidth=0.7, capsize=0, zorder=3)
    col, mk = styles["deadline"]
    axc.errorbar(L, [r["deadline_runs_mean"] for r in limit], yerr=[r["deadline_runs_sd"] for r in limit], color=col,
                 marker=mk, ms=3.6, lw=1.2, elinewidth=0.7, capsize=0, zorder=4)
    integ = next(r for r in single if r["system"] == "ieee118" and r["strategy"] == "integral"
                 and r["step_cost_runs"] == 0.0)
    axc.axhline(integ["hhl_runs_mean"], color=styles["integral"][0], lw=1.2, ls=(0, (4, 2)))
    axc.text(L[-1], integ["hhl_runs_mean"] * 0.84, f"integral, {integ['steps_mean']:.0f} steps", fontsize=7,
             color=styles["integral"][0], ha="right", va="top")
    axc.text(L[0] * 1.05, limit[0]["best_fixed_runs_mean"] * 1.12, "best fixed budget that converges\nwithin the limit",
             fontsize=7, color=c_fix, va="bottom")
    axc.text(L[1], limit[1]["deadline_runs_mean"] * 0.8, "DeadlineShots", fontsize=8, color=col, va="top")
    axc.set_xscale("log")
    axc.set_yscale("log")
    axc.set_xticks(L, [f"{v:g}" for v in L])
    axc.minorticks_off()
    axc.set_ylim(4e8, 8e9)
    axc.set_xlabel("Step limit per solve (IEEE 118, steps free)")
    axc.set_ylabel("HHL runs to reach 1e-8\n(mean and SD of 20 runs)")
    ratios = [r["deadline_vs_best_fixed"] for r in limit]
    axc.set_title(f"IEEE 118: {min(ratios):.2f}x to {max(ratios):.2f}x the best\nfixed budget at every step limit")

    # (d) ratio to the best fixed budget, six cases
    cases = []
    for name, nlab in (("line", "line solve"), ("ieee118", "IEEE 118 solve")):
        for cost_name, clab in (("steps free", "runs"), ("IBM estimate", "time")):
            sub = {r["strategy"]: r["vs_best_fixed"] for r in single if r["system"] == name and r["step_cost"] == cost_name}
            cases.append((f"{nlab}: {clab}", sub))
    for cost_name, clab in (("steps free", "runs"), ("IBM estimate", "time")):
        sub = {}
        for r in emt_sum:
            if r["step_cost"] == cost_name and r["kind"] != "fixed":
                sub[r["strategy"].split(",")[0]] = r["vs_best_fixed"]
        cases.append((f"20 ms run: {clab}", sub))
    for i, (lab, sub) in enumerate(cases):
        for k, (col, mk) in styles.items():
            v = sub.get(k)
            if v is None:
                continue
            if v != v:  # no convergence
                axd.scatter([13.5], [i], marker=mk, s=26, facecolors="white", edgecolors=col, lw=1.0, zorder=4)
            else:
                axd.scatter([v], [i], marker=mk, s=26, color=col, zorder=4, lw=0)
    axd.axvline(1.0, color="#bbbbbb", lw=0.8, zorder=1)
    axd.set_yticks(range(len(cases)), [c[0] for c in cases])
    axd.set_ylim(len(cases) - 0.5, -0.6)
    axd.set_xscale("log")
    axd.set_xlim(0.8, 16)
    axd.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    axd.minorticks_off()
    axd.set_xlabel("Runs or time over the best fixed budget")
    axd.text(13.5, -0.5, "open:\nno con-\nvergence", fontsize=7, color=c_txt, ha="center", va="top")
    worst = max(sub["deadline"] for _, sub in cases)
    axd.set_title(f"DeadlineShots: at most {worst:.2f}x the\nbest fixed budget in six cases")

    handles = [Line2D([], [], color=col, marker=mk, ls="none", ms=5, label=k) for k, (col, mk) in styles.items()]
    handles.append(Line2D([], [], color=c_fix, marker="o", ms=3, lw=1.0, label="fixed budget"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.53, 1.0),
               handletextpad=0.3, columnspacing=1.2, fontsize=8)
    for ax, letter in ((axa, "a"), (axb, "b"), (axc, "c")):
        ax.text(-0.26, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    axd.text(-0.5, 1.03, "d", transform=axd.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    if close:
        plt.close(fig)
    return fig


def main(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sys_, ref = systems()
    mech = mechanism(sys_["ieee118"])
    write_csv(out / "deadline_mechanism.csv", mech)
    single_rows = single_solves(sys_)
    write_csv(out / "deadline_single_solve_runs.csv", single_rows)
    single = summarize_single(single_rows)
    write_csv(out / "deadline_single_solve_summary.csv", single)
    limit_rows = step_limit(sys_["ieee118"])
    write_csv(out / "deadline_step_limit_runs.csv", limit_rows)
    limit = summarize_step_limit(limit_rows)
    write_csv(out / "deadline_step_limit_summary.csv", limit)
    emt_rows = emt(ref)
    write_csv(out / "deadline_emt_runs.csv", emt_rows)
    emt_sum = summarize_emt(emt_rows)
    write_csv(out / "deadline_emt_summary.csv", emt_sum)
    figure(mech, single, limit, emt_sum, out / "feedback_deadline.png")
    for r in single:
        if r["kind"] != "fixed" or r["vs_best_fixed"] == 1.0:
            print(f"{r['system']:8s} {r['step_cost']:12s} {r['strategy']:18s} runs {r['hhl_runs_mean']:10.4g} "
                  f"time {r['seconds_mean']:10.4g} s  {r['vs_best_fixed']:6.3f} x best fixed")
    for r in limit:
        print(f"step limit {r['step_limit']:5d}: best fixed {r['best_fixed_budget']} ({r['best_fixed_runs_mean']:.4g} runs), "
              f"deadline {r['deadline_runs_mean']:.4g} runs ({r['deadline_vs_best_fixed']:.3f} x), "
              f"steps up to {r['deadline_steps_max']}")
    for r in emt_sum:
        print(f"20 ms run, {r['step_cost']:12s} {r['strategy']:30s} runs {r['hhl_runs_mean']:10.4g} "
              f"time {r['hours_mean']:7.3f} h  {r['vs_best_fixed']:6.3f} x best fixed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
