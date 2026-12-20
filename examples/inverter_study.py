"""Compare scaled and unscaled HHL on a coupled three-phase PWM inverter.

Run python examples/inverter_study.py --out benchmark-run --check-circuits
to include the optional first-carrier Qiskit check.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.inverter import cycle_metrics, three_phase_inverter
from qtransient.switching import simulate_switched

DT = 20e-6
END = .04
COILS = ("Lab", "Lbc", "Lca")
TARGET = qt.VoltageTolerance("a", 1e-3, max_refinements=8)


def _current_error(run, ref):
    return max(float(np.max(np.abs(run.i(coil) - ref.i(coil)))) for coil in COILS)


def _run(circuit, events, clock, scaled, mode="analytic", end=END):
    solver = qt.HHLSolver(clock, mode=mode)
    if scaled:
        solver = qt.DiagonalScaling(solver)
    return simulate_switched(circuit, DT, end, events, solver=solver,
                             align_events=True, accuracy=TARGET)


def study():
    """Return solver comparisons, including runs missing the sufficient condition."""
    circuit, events = three_phase_inverter()
    lu = simulate_switched(circuit, DT, END, events, align_events=True)
    metrics = cycle_metrics(lu.t, lu.i("Lab"))
    if lu.residual_inf_a.max() > 1e-9:
        raise ArithmeticError("large LU current residual")
    rows = []
    for clock in (6, 7, 8, 9):
        for scaled in (False, True):
            r = _run(circuit, events, clock, scaled)
            report, stats = r.accuracy, r.solver
            pole_error = r.max_error(lu, "a")
            if pole_error > report.error_bound_v + 1e-10:
                raise ArithmeticError("measured pole error exceeds bound")
            if report.met and report.error_bound_v > TARGET.atol_v + 1e-10:
                raise ArithmeticError("inconsistent voltage report")
            if scaled and not report.met:
                raise ArithmeticError("scaled run missed the pole voltage target")
            rows.append(dict(
                clock_qubits=clock, scaling="diagonal" if scaled else "none",
                dt_s=DT, end_s=END, steps=len(lu.t) - 1, segments=len(stats["segments"]),
                max_condition=max(s["solver"]["kappa"] for s in stats["segments"]),
                node=TARGET.node, target_v=TARGET.atol_v, bound_v=report.error_bound_v,
                target_met=report.met, missed_steps=len(report.unmet_steps),
                max_pole_a_error_v=pole_error, max_winding_error_a=_current_error(r, lu),
                lu_ab_rms_a=metrics.rms, lu_ab_fundamental_rms_a=metrics.fundamental_rms,
                corrections=int(report.refinements.sum()), logical_calls=stats["quantum_calls"],
                expected_attempts=stats["expected_postselection_attempts"],
            ))
    return rows


def check_circuits():
    """Cross-check the first 1 ms, including all six commutations, at five clocks."""
    c, events = three_phase_inverter()
    end = .001
    edges = [e for e in events if e.time_s < end]
    analytic = _run(c, edges, 5, True, end=end)
    circuit = _run(c, edges, 5, True, mode="circuit", end=end)
    dv, di = circuit.max_error(analytic), _current_error(circuit, analytic)
    if not (dv < 1e-8 and di < 1e-8 and circuit.accuracy.met and analytic.accuracy.met
            and np.array_equal(circuit.accuracy.refinements, analytic.accuracy.refinements)
            and circuit.solver["quantum_calls"] == analytic.solver["quantum_calls"]):
        raise ArithmeticError(f"circuit and analytic modes disagree ({dv} V, {di} A)")
    return dict(clock_qubits=5, scaling="diagonal", end_s=end, dt_s=DT,
                steps=len(circuit.t) - 1, segments=len(circuit.solver["segments"]),
                max_voltage_difference_v=dv, max_current_difference_a=di,
                logical_calls=circuit.solver["quantum_calls"],
                statevectors=circuit.solver["statevector_simulations"])


def _write(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--check-circuits", action="store_true",
                        help="also compare analytic HHL with ideal Qiskit for the first carrier")
    args = parser.parse_args()
    rows = study()
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "inverter.csv", rows)
    print("Clock  Scaling    Missed steps    Peak error (mV)    Bound (mV)    Logical calls")
    for row in rows:
        print(f"{row['clock_qubits']:5d}  {row['scaling']:<10} {row['missed_steps']:11d} "
              f"{1e3*row['max_pole_a_error_v']:18.6g} {1e3*row['bound_v']:13.6g} "
              f"{row['logical_calls']:16,d}")
    if args.check_circuits:
        checks = check_circuits()
        _write(args.out / "inverter_circuit_check.csv", [checks])
        print(f"First carrier matched ideal Qiskit to {checks['max_voltage_difference_v']:.4g} V "
              f"and {checks['max_current_difference_a']:.4g} A")


if __name__ == "__main__":
    main()
