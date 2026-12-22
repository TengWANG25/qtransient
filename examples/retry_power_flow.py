"""Rerun the original study, then compare three fixed-clock retries per miss.

Run with the test extra installed. No archived voltage or solver output
enters a solve. Use --check to compare the baseline labels and pass flags.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from pypower import api as pp

import qtransient as qt

if __package__:
    from . import large_networks as base
    from .check_balance import balance_pu
else:
    import large_networks as base
    from check_balance import balance_pu


CORRECTIONS = 64
ATTEMPTS = ("original", "scale_only", "refine_only", "scale_and_refine")


def retry_solver(info, *, scaled, corrections):
    """Recreate the direct or hybrid signed HHL path from its measured settings."""
    solver = qt.SignedHHLSolver(clock_qubits=info["clock_qubits"], refine_iters=corrections,
                               max_qubits=info["system_qubits"])
    if "dilated_size" in info:
        solver = qt.DilationSolver(solver)
    if scaled:
        solver = qt.DiagonalScaling(solver, mode="row_max")
    if "retained_size" in info:
        solver = qt.SchurSolver(solver, size=info["retained_size"])
    return solver


def measure(case, ac, method, attempt, run, reference):
    physical = balance_pu(case, run, ac)
    mismatch = float(run.mismatch[-1])
    if not np.isfinite(mismatch) or not np.array_equal(run.bus, reference.bus):
        raise ArithmeticError("invalid mismatch or bus order")
    angles = base.angle_error(run.va, reference.va)
    magnitudes = float(np.max(np.abs(run.vm - reference.vm))) if ac else None
    passed = bool(run.converged and 0 <= mismatch < base.TOL and physical < base.TOL)
    info = run.solver
    fields = ("matrix_size", "retained_size", "dilated_size", "clock_qubits", "total_qubits",
              "refine_iters", "kappa", "clock_resolved", "quantum_calls",
              "expected_postselection_attempts", "factorizations", "setup_rhs", "solve_rhs")
    return dict(case=case.name, flow="ac" if ac else "dc", method=method, attempt=attempt,
                converged=run.converged, passed=passed, tolerance_pu=base.TOL,
                mismatch_pu=mismatch, balance_pu=physical, angle_error_deg=angles,
                vm_error_pu=magnitudes, iterations=run.iterations,
                scaling=info.get("preconditioner", "none"),
                **{key: info.get(key) for key in fields})


def trials(case, ac, method, run, reference):
    """Each control starts fresh. Never feed an LU reference into the retry."""
    first = measure(case, ac, method, ATTEMPTS[0], run, reference)
    yield first
    if first["passed"]:
        return
    if not run.solver.get("signed_clock"):
        raise ArithmeticError(f"{case.name} {method}: non-HHL baseline failed")
    for attempt in ATTEMPTS[1:]:
        solver = retry_solver(run.solver, scaled=attempt != "refine_only",
                              corrections=first["refine_iters"] if attempt == "scale_only" else CORRECTIONS)
        retry = base.solve(case, ac, solver)
        row = measure(case, ac, method, attempt, retry, reference)
        for key in ("matrix_size", "retained_size", "dilated_size", "clock_qubits", "total_qubits"):
            if row[key] != first[key]:
                raise ArithmeticError(f"{case.name} {method}: retry changed {key}")
        yield row


def additional_networks():
    """Three cases outside the original 72 configurations. Apply the same rules."""
    for name in ("case24_ieee_rts", "case30", "case39"):
        ppc = getattr(pp, name)()
        yield qt.powerflow.from_ppc(ppc, name), ppc, None


def study(networks=base.networks):
    for case, ppc, side in networks():
        for ac in (False, True):
            reference = None
            for method, solver in base.methods(case.n_bus, ac, side is not None):
                run = base.solve(case, ac, solver)
                if method == "lu":
                    base.validate_reference(run, ac, ppc, side)
                    reference = run
                yield from trials(case, ac, method, run, reference)


def check(rows):
    """Keep the original misses visible and verify the separate recovery experiment."""
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "large_networks.csv"
    with path.open(encoding="utf-8") as stream:
        archive = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        key = (row["case"], row["flow"], row["method"])
        groups.setdefault(key, []).append(row)
    if len(archive) != 72 or len(groups) != len(archive):
        raise ValueError("incomplete benchmark")
    for saved in archive:
        key = (saved["case"], saved["flow"], saved["method"])
        group = groups.pop(key, [])
        expected = saved["converged"] == "True"
        attempts = tuple(row["attempt"] for row in group)
        if attempts != (ATTEMPTS[:1] if expected else ATTEMPTS) or group[0]["passed"] != expected:
            raise ArithmeticError(f"{key}: baseline status or set of retries changed")
        if not expected:
            final = group[-1]
            if (not final["passed"] or final["angle_error_deg"] > 1e-5
                    or (final["flow"] == "ac" and final["vm_error_pu"] > 1e-7)):
                raise ArithmeticError(f"{key}: retry failed the original-equation or LU comparison")


def save(rows, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})
    print(path.name)
    for name in ATTEMPTS:
        group = [r for r in rows if r["attempt"] == name]
        print(f"{name}: {sum(r['passed'] for r in group)}/{len(group)} passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--check", action="store_true", help="Verify baseline outcomes and fixed-clock recovery")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(study())
    save(rows, args.out / "power_flow_retries.csv")
    save(list(study(additional_networks)), args.out / "additional_power_flows.csv")
    if args.check:
        check(rows)


if __name__ == "__main__":
    main()
