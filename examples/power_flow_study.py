"""Compare AC Newton to PYPOWER, then screen each DC case for analytic HHL."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from pypower import api as pp

import qtransient as qt
from qtransient import powerflow as pf


def study():
    options = pp.ppoption(VERBOSE=0, OUT_ALL=0, PF_ALG=1, PF_TOL=1e-10)
    for n in (14, 57, 118, 300):
        ppc = getattr(pp, f"case{n}")()
        case = pf.from_ppc(ppc, f"case{n}")
        ac = pf.newton_power_flow(case, tol=1e-10)
        ref, ok = pp.runpf(ppc, options)
        if not ac.converged or not ok:
            raise ArithmeticError(f"AC reference failed for {case.name}")
        vm = float(np.max(np.abs(ac.vm - ref["bus"][:, 7])))
        va = float(np.max(np.abs((ac.va - ref["bus"][:, 8] + 180) % 360 - 180)))
        if vm > 1e-9 or va > 1e-7:
            raise ArithmeticError(f"AC voltage mismatch for {case.name}")
        dc = pf.dc_power_flow(case)
        if not dc.converged:
            raise ArithmeticError(f"DC reference failed for {case.name}")
        _, pv, pq = pf.bus_types(case)
        free = np.r_[pv, pq]
        reduced = pf.make_bdc(case)[0][free][:, free].toarray()
        smallest = float(np.linalg.eigvalsh(reduced)[0])
        for scaled in (False, True):
            row = dict(case=case.name, ac_iterations=ac.iterations, ac_mismatch_pu=ac.mismatch[-1],
                       ac_vs_pypower_vm_pu=vm, ac_vs_pypower_va_deg=va,
                       dc_min_eigenvalue=smallest, scaling="diagonal" if scaled else "none",
                       dc_status="unsupported_indefinite", dc_kappa=None,
                       dc_hhl_mismatch_pu=None, dc_vs_lu_deg=None, logical_calls=None)
            if smallest > 0:
                solver = qt.HHLSolver(12, max_qubits=9, refine_iters=4)
                result = pf.dc_power_flow(case, qt.DiagonalScaling(solver) if scaled else solver)
                row.update(dc_status="converged" if result.converged else "missed_tolerance",
                           dc_kappa=result.solver["kappa"], dc_hhl_mismatch_pu=result.mismatch[-1],
                           dc_vs_lu_deg=np.max(np.abs(result.va - dc.va)),
                           logical_calls=result.solver["quantum_calls"])
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    rows = list(study())
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "power_flow.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["case"], "Newton iterations", row["ac_iterations"],
              "DC", row["scaling"], row["dc_status"])
