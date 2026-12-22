"""Compare direct and Schur-complement power flow on benchmarks and synthetic grids."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from pypower import api as pp

import qtransient as qt
from qtransient import powerflow as pf

TOL = 1e-8
RETAIN = 8
# Storage and widths are maxima across Newton steps. Work counters are totals.
METRICS = ("matrix_size", "retained_size", "eliminated_size", "dilated_size", "kappa",
           "negative_eigenvalues", "clock_qubits", "clock_resolved", "refine_iters",
           "total_qubits", "quantum_calls", "expected_postselection_attempts",
           "rotations_per_call", "statevector_bytes", "map_bytes", "factorizations",
           "setup_rhs", "solve_rhs", "factor_nnz", "factor_bytes", "schur_bytes")


def methods(n, ac, synthetic):
    yield "lu", qt.LUSolver()
    yield "schur_lu", qt.SchurSolver(qt.LUSolver(), size=RETAIN)
    for m in (6, 12):
        h = qt.SignedHHLSolver(m, refine_iters=4)
        solver = qt.DilationSolver(h) if ac else h
        yield f"schur_hhl_{m}", qt.SchurSolver(solver, size=RETAIN)
    # Limit dense preprocessing to small matrices, independent of host RAM.
    if not synthetic and (not ac or n == 14):
        h = qt.SignedHHLSolver(12, refine_iters=4, max_qubits=9)
        yield "direct_12", qt.DilationSolver(h) if ac else h
    if n == 300 and not ac and not synthetic:
        for m, corrections in ((18, 4), (18, 8), (19, 4)):
            yield f"direct_{m}_r{corrections}", qt.SignedHHLSolver(
                m, refine_iters=corrections, max_qubits=9)


def networks():
    for n in (14, 57, 118, 300):
        ppc = getattr(pp, f"case{n}")()
        yield pf.from_ppc(ppc, f"case{n}"), ppc, None
    for side in (16, 32, 64, 128):
        yield pf.grid_case(side, side), None, side


def angle_error(a, b):
    return float(np.max(np.abs((a - b + 180.) % 360. - 180.)))


def validate_reference(ref, ac, ppc, side):
    if not ref.converged:
        raise ArithmeticError("sparse LU did not converge")
    if side is not None:
        if ac:
            return
        r, c = np.indices((side, side))
        expected = np.rad2deg((((-1)**(r + c)) * (4 + (3*r + 5*c) % 4) - 4) / 4096)
        if angle_error(ref.va, expected.ravel()) > 1e-8:
            raise ArithmeticError("DC reference disagrees with constructed angles")
    else:
        options = pp.ppoption(VERBOSE=0, OUT_ALL=0, PF_ALG=1, PF_TOL=TOL)
        independent, ok = (pp.runpf if ac else pp.rundcpf)(ppc, options)
        buses = independent["bus"]
        if (not ok or not np.array_equal(ref.bus, buses[:, 0])
                or angle_error(ref.va, buses[:, 8]) > 1e-6
                or (ac and np.max(abs(ref.vm - buses[:, 7])) > 1e-8)):
            raise ArithmeticError("reference disagrees with PYPOWER")


def solve(case, ac, solver):
    """Fixed outer tolerance and iteration budget for both power-flow studies."""
    if ac:
        return pf.newton_power_flow(case, tol=TOL, max_iter=10, solver=solver)
    return pf.dc_power_flow(case, solver=solver, tol=TOL)


def study(repeats=1):
    """Run the same tolerance and cap across methods, retaining missed targets."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    for case, ppc, side in networks():
        for ac in (False, True):
            for method, solver in methods(case.n_bus, ac, side is not None):
                elapsed = []
                for _ in range(repeats):
                    start = perf_counter()
                    run = solve(case, ac, solver)
                    elapsed.append(perf_counter() - start)
                if method == "lu":
                    ref = run
                    validate_reference(ref, ac, ppc, side)
                angle = angle_error(run.va, ref.va)
                vm = float(np.max(abs(run.vm - ref.vm))) if ac else None
                if method in ("schur_lu", "schur_hhl_12", "direct_18_r8", "direct_19_r4"):
                    if not run.converged or angle > 1e-5 or (ac and vm > 1e-7):
                        raise ArithmeticError(f"reference check failed for {case.name}, {method}")
                info = run.solver
                metrics = {key: info.get(key) for key in METRICS}
                yield dict(case=case.name, buses=case.n_bus, branches=len(case.branch),
                           flow="ac" if ac else "dc", method=method, converged=run.converged,
                           mismatch_pu=float(run.mismatch[-1]), angle_error_deg=angle,
                           vm_error_pu=vm, iterations=run.iterations, **metrics,
                           repeats=repeats, median_s=median(elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    rows = list(study(args.repeats))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "large_networks.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})
    missed = sum(not r["converged"] for r in rows)
    print(f"Checked {len(rows)} power flows, {missed} missed tolerance. Saved {path}")


if __name__ == "__main__":
    main()
