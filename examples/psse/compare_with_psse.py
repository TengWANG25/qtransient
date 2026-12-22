"""Compare qtransient's IEEE 118-bus power flow with PSS/E.

Three steps, run from the repository root:

  1. python examples/psse/compare_with_psse.py prepare [case118.m]
       writes examples/psse/case118.raw (PSS/E RAW rev 33, var limits widened)
  2. run examples/psse/run_psse_case118.py in PSS/E
       writes examples/psse/psse_case118_solution.csv
  3. python examples/psse/compare_with_psse.py compare [case118.m]
       prints the comparison and saves examples/psse/psse_comparison.png

The case data comes from a MATPOWER case file if you pass one, otherwise from
PYPOWER (pip install pypower).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

HERE = Path(__file__).resolve().parent
RAW = HERE / "case118.raw"
PSSE_CSV = HERE / "psse_case118_solution.csv"


def load_case(args: list[str]) -> pf.Case:
    if args:
        return pf.load_matpower(args[0])
    try:
        from pypower.api import case118
    except ImportError:
        sys.exit("Pass a MATPOWER case118.m path, or install PYPOWER: pip install pypower")
    return pf.from_ppc(case118(), "case118")


def read_psse(path: Path) -> tuple[dict, np.ndarray]:
    meta, rows = {}, []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            meta[key.strip()] = value.strip()
        elif line and not line.startswith("bus"):
            rows.append([float(v) for v in line.split(",")])
    return meta, np.array(rows)


def mismatch_mw(case: pf.Case, vm: np.ndarray, va_deg: np.ndarray) -> tuple[float, float]:
    """Largest P and Q mismatch (MW, Mvar) of a voltage solution in qtransient's network model."""
    ref, pv, pq = pf.bus_types(case)
    V = vm * np.exp(1j * np.deg2rad(va_deg))
    mis = (V * np.conj(pf.make_ybus(case) @ V) - pf.make_sbus(case)) * case.base_mva
    return float(np.max(np.abs(mis.real[np.r_[pv, pq]]))), float(np.max(np.abs(mis.imag[pq])))


def compare(case: pf.Case) -> dict:
    if not PSSE_CSV.exists():
        sys.exit(f"{PSSE_CSV.name} not found; run run_psse_case118.py in PSS/E first")
    meta, data = read_psse(PSSE_CSV)
    order = {int(b): k for k, b in enumerate(data[:, 0])}
    idx = [order[int(b)] for b in case.bus[:, 0]]
    psse_vm, psse_va = data[idx, 1], data[idx, 2]

    runs = {
        "qtransient, sparse LU": pf.ac_power_flow(case, tol=1e-10),
        "qtransient, HHL (12 clock qubits)": pf.ac_power_flow(
            case, solver=qt.HHLSolver(clock_qubits=12, max_qubits=7), tol=1e-10, max_iter=200
        ),
    }
    print("PSS/E run:", "; ".join(f"{k}: {v}" for k, v in meta.items()))
    p_mis, q_mis = mismatch_mw(case, psse_vm, psse_va)
    print(f"PSS/E voltages in qtransient's model: largest mismatch {p_mis:.2e} MW, {q_mis:.2e} Mvar")
    print(f"\n{'solution':<36}{'max|dVm| pu':>13}{'max|dVa| deg':>14}{'worst bus (Va)':>16}")
    out = {"meta": meta, "psse_vm": psse_vm, "psse_va": psse_va, "runs": runs, "psse_mismatch": (p_mis, q_mis)}
    for label, r in runs.items():
        dvm, dva = np.abs(r.vm - psse_vm), np.abs(r.va - psse_va)
        print(f"{label:<36}{dvm.max():>13.2e}{dva.max():>14.2e}{int(case.bus[np.argmax(dva), 0]):>16}")
    return out


def plot(case: pf.Case, res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colors = ["#257de0", "#f47230"]  # categorical slots 1-2, fixed order
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": axis, "axes.labelcolor": ink2,
         "xtick.color": ink2, "ytick.color": ink2, "axes.linewidth": 0.6}
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0), gridspec_kw={"wspace": 0.28})
    ref = pf.bus_types(case)[0]
    keep = np.ones(case.n_bus, dtype=bool)
    keep[ref] = False  # the reference angle is fixed in both programs
    bus = case.bus[:, 0]
    for (label, r), c in zip(res["runs"].items(), colors):
        dvm = np.maximum(np.abs(r.vm - res["psse_vm"]), 1e-12)
        dva = np.maximum(np.abs(r.va - res["psse_va"]), 1e-12)
        ax1.scatter(bus, dvm, s=14, color=c, edgecolors="white", linewidths=0.5, label=label, zorder=3)
        ax2.scatter(bus[keep], dva[keep], s=14, color=c, edgecolors="white", linewidths=0.5, label=label, zorder=3)
    for ax, ylabel, title in (
        (ax1, "|Vm - Vm_PSS/E| (pu)", "Voltage magnitude"),
        (ax2, "|Va - Va_PSS/E| (degrees)", "Voltage angle (reference bus left out)"),
    ):
        ax.set_yscale("log")
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel("Bus number")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=9.5, color=ink)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right", labelcolor=ink)
    meta = res["meta"]
    fig.text(0.07, 0.965, "IEEE 118-bus AC power flow: qtransient against PSS/E", fontsize=11, color=ink, weight="bold")
    fig.text(0.07, 0.915, f"PSS/E {meta.get('PSS/E version', '')}, Newton tolerance "
             f"{meta.get('Newton tolerance TOLN (MW/Mvar)', '?')} MW. Var limits not enforced in either program.",
             fontsize=8.5, color=ink2)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.82, bottom=0.13)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("prepare", "compare"):
        sys.exit(__doc__)
    case = load_case(argv[1:])
    if argv[0] == "prepare":
        pf.write_psse_raw(case, RAW, q_limits=False)
        print(f"Wrote {RAW}")
        return
    res = compare(case)
    try:
        plot(case, res, HERE / "psse_comparison.png")
        print(f"\nSaved {HERE / 'psse_comparison.png'}")
    except ImportError:
        print("Install matplotlib to save the figure")


if __name__ == "__main__":
    main(sys.argv[1:])
