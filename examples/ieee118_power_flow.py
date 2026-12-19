"""IEEE 118-bus power flow with sparse LU, analytic HHL and optional statevector VQLS.

Usage, from the repository root:

    python examples/ieee118_power_flow.py                  # case data from PYPOWER
    python examples/ieee118_power_flow.py path/to/case118.m
    python examples/ieee118_power_flow.py --vqls           # adds HHL (B') + VQLS (B''), takes minutes

The case data is not shipped with qtransient. Either install PYPOWER
(``pip install pypower``) or pass a MATPOWER case file, for example
``case118.m`` from https://github.com/MATPOWER/matpower/tree/master/data.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

CLOCK_QUBITS = 12  # 2^12 - 1 = 4095 levels; kappa(B') is about 2917 for this case


def load_case(argv: list[str]) -> pf.Case:
    paths = [a for a in argv if not a.startswith("--")]
    if paths:
        return pf.load_matpower(paths[0])
    try:
        from pypower.api import case118
    except ImportError:
        sys.exit("Pass a MATPOWER case118.m path, or install PYPOWER: pip install pypower")
    return pf.from_ppc(case118(), "case118")


def main(argv: list[str]) -> dict:
    case = load_case(argv)
    print(case)
    print("HHL uses an analytic model of the ideal circuit. Qubit counts describe the modeled registers.")
    hhl = qt.HHLSolver(clock_qubits=CLOCK_QUBITS, max_qubits=7)
    runs = {
        "ac": {
            "Sparse LU": pf.ac_power_flow(case),
            f"HHL, {CLOCK_QUBITS} clock qubits": pf.ac_power_flow(case, solver=hhl),
        },
        "dc": {
            "Sparse LU": pf.dc_power_flow(case),
            f"HHL, {CLOCK_QUBITS} clock qubits": pf.dc_power_flow(case, solver=hhl),
            f"HHL, {CLOCK_QUBITS} clock qubits + 3 refinements": pf.dc_power_flow(
                case, solver=qt.HHLSolver(clock_qubits=CLOCK_QUBITS, refine_iters=3, max_qubits=7)
            ),
            f"HHL, {CLOCK_QUBITS} clock qubits + 4 refinements": pf.dc_power_flow(
                case, solver=qt.HHLSolver(clock_qubits=CLOCK_QUBITS, refine_iters=4, max_qubits=7)
            ),
        },
    }
    if "--vqls" in argv:
        t0 = time.perf_counter()
        runs["ac"]["HHL (B') + VQLS (B'')"] = pf.ac_power_flow(
            case,
            solver=hhl,
            solver_q=qt.VQLSSolver(reps=12, tol=1e-2, maxiter=300, restarts=1, seed=1, max_qubits=7),
            max_iter=30,
        )
        print(f"VQLS run took {time.perf_counter() - t0:.0f} s")

    ac_ref, dc_ref = runs["ac"]["Sparse LU"], runs["dc"]["Sparse LU"]
    print("\nAC power flow, fast decoupled XB, tolerance 1e-8 pu")
    print(f"{'solver':<30}{'qubits B/B2':>13}{'iter':>6}{'max|dVm| pu':>14}{'max|dVa| deg':>15}{'losses MW':>12}")
    for label, r in runs["ac"].items():
        qb = f"{r.solver['P'].get('total_qubits', '-')}/{r.solver['Q'].get('total_qubits', '-')}"
        print(
            f"{label:<30}{qb:>13}{r.iterations:>6}{np.max(np.abs(r.vm - ac_ref.vm)):>14.1e}"
            f"{np.max(np.abs(r.va - ac_ref.va)):>15.1e}{r.losses_mw:>12.3f}"
            + ("" if r.converged else "   NOT CONVERGED")
        )
    print("\nDC power flow, non-reference active power mismatch tolerance 1e-8 pu")
    print(
        f"{'solver':<40}{'qubits':>8}{'max|dVa| deg':>15}{'max|dP| pu':>14}"
        f"{'converged':>12}{'mean post-sel.':>17}"
    )
    for label, r in runs["dc"].items():
        p = r.solver.get("success_probability_mean")
        print(
            f"{label:<40}{r.solver.get('total_qubits', '-')!s:>8}{np.max(np.abs(r.va - dc_ref.va)):>15.1e}"
            f"{r.mismatch[-1]:>14.2e}{'yes' if r.converged else 'no':>12}"
            + (f"{p:>17.2e}" if p is not None else f"{'-':>17}")
        )
    kp = runs["ac"][f"HHL, {CLOCK_QUBITS} clock qubits"].solver
    print(f"\nkappa(B') = {kp['P']['kappa']:.0f}, kappa(B'') = {kp['Q']['kappa']:.1f}")

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("Install matplotlib to save the figure: pip install matplotlib")
        return runs
    out = Path(__file__).with_suffix(".png")
    plot(runs, out, ref_index=pf.bus_types(case)[0])
    print(f"Saved {out}")
    return runs


def plot(runs: dict, path: Path, ref_index) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    slot = ["#257de0", "#dc5a1c", "#008b72", "#8756ba"]
    hhl = f"HHL, {CLOCK_QUBITS} clock qubits"
    color = {
        "Sparse LU": slot[0],
        hhl: slot[1],
        f"{hhl} + 3 refinements": slot[2],
        f"{hhl} + 4 refinements": slot[3],
        "HHL (B') + VQLS (B'')": slot[3],
    }
    lw = 1.3
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.edgecolor": axis,
            "axes.labelcolor": ink2,
            "xtick.color": ink2,
            "ytick.color": ink2,
            "axes.linewidth": 0.6,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"wspace": 0.28})
    for ax in (ax1, ax2):
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_yscale("log")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(which="both", length=0)

    for label, r in runs["ac"].items():
        steps = np.arange(len(r.mismatch))
        ax1.plot(steps, r.mismatch, color=color[label], lw=lw, marker="o", ms=4.5,
                 markeredgecolor="white", markeredgewidth=0.8, label=label)
    ax1.axhline(1e-8, color=ink2, lw=0.9, ls=(0, (6, 4)))
    ax1.annotate("tolerance 1e-8", xy=(0, 1e-8), xytext=(2, -10), textcoords="offset points", fontsize=7.5, color=ink2)
    ax1.set_xlabel("Half iteration (P, Q, P, ...)")
    ax1.set_ylabel("Largest voltage-scaled mismatch (pu)")
    ax1.set_title("AC power flow (fast decoupled)", loc="left", fontsize=9.5, color=ink)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right", labelcolor=ink)

    dc_ref = runs["dc"]["Sparse LU"]
    non_ref = np.ones(dc_ref.bus.size, dtype=bool)
    non_ref[ref_index] = False  # the reference angle is fixed, so its error is exactly zero
    for label, r in runs["dc"].items():
        if label == "Sparse LU":
            continue
        err = np.maximum(np.abs(r.va - dc_ref.va), 1e-12)[non_ref]
        ax2.scatter(r.bus[non_ref], err, s=14, color=color[label], edgecolors="white", linewidths=0.5,
                    label=label.replace(hhl, "HHL"), zorder=3)
    ax2.set_xlabel("Bus number")
    ax2.set_ylabel("|Va - Va_LU| (degrees)")
    ax2.set_title(f"DC power flow ({CLOCK_QUBITS} clock qubits)", loc="left", fontsize=9.5, color=ink)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3, columnspacing=0.8,
               handlelength=0.9, handletextpad=0.3, labelcolor=ink, markerscale=1.3)
    ax2.set_ylim(5e-13, 100)

    fig.text(0.07, 0.955, "IEEE 118-bus power flow with analytic HHL and sparse LU", fontsize=11, color=ink, weight="bold")
    fig.text(
        0.07,
        0.915,
        "HHL models the ideal circuit analytically. "
        + ("VQLS uses an ideal statevector. " if len(runs["ac"]) > 2 else "")
        + "The DC plot excludes the reference bus.",
        fontsize=8.5,
        color=ink2,
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.82, bottom=0.13)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
