"""Compare adaptive HHL and LU when a shunt fault clears between grid points.

Run python examples/fault_clearing.py --out benchmark-run from the checkout.
The accompanying tutorial is notebooks/05_fault_clearing.ipynb.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import qtransient as qt
from qtransient.switching import SwitchEvent, simulate_switched


VS, RS, L, C = 48., 1., 1e-3, 200e-6
LOAD, FAULT = 12., .6
DT, ON, CLEAR, END = 20e-6, 8.01e-3, 12.01e-3, 20e-3


def feeder():
    """A DC source and series RL feeder supply a capacitor and resistive load."""
    c = qt.Circuit("DC feeder with shunt fault")
    c.add_voltage_source("Vs", "send", "0", VS, r_series=RS)
    c.add_inductor("L", "send", "out", L)
    c.add_capacitor("C", "out", "0", C)
    c.add_resistor("load", "out", "0", LOAD)
    c.add_resistor("fault", "out", "0", FAULT)
    events = [SwitchEvent(0, "fault", False), SwitchEvent(ON, "fault", True),
              SwitchEvent(CLEAR, "fault", False)]
    return c, events


def continuous(t, steady=False):
    """Line current (A) and load voltage (V) at sample times in [0, END], from rest or from the steady state.

    Independently integrate L di/dt = Vs - Rs i - v and C dv/dt = i - g v.
    Augment [i, v] with a constant 1 to include the driving voltage. Transfer
    the continuous state at each physical event, even if t omits that event.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or not np.all((t >= 0) & (t <= END)):
        raise ValueError("sample times must be a vector between zero and END")
    current = VS / (RS + LOAD) if steady else 0.
    initial = np.array([current, LOAD * current, 1.])
    states = np.tile(initial, (len(t), 1))
    for start, stop, closed in [(0, ON, False), (ON, CLEAR, True), (CLEAR, END, False)]:
        g = 1 / LOAD + (1 / FAULT if closed else 0.)
        a = np.array([[-RS / L, -1 / L, VS / L], [1 / C, -g / C, 0.], [0., 0., 0.]])
        mask = (t > start) & (t <= stop)
        if mask.any():
            states[mask] = expm((t[mask] - start)[:, None, None] * a) @ initial
        initial = expm((stop - start) * a) @ initial
    return states[:, 0], states[:, 1]


def study(*, check_circuits=False):
    """Compare five trajectories at identical observation times."""
    circuit, events = feeder()
    lu = simulate_switched(circuit, DT, END, events, align_events=True)
    i_ref, v_ref = continuous(lu.t)
    goal = qt.VoltageTolerance("out", 1e-3, max_refinements=8, on_failure="raise")

    def summarize(run, clock=None, scaling="none"):
        report = run.accuracy
        delta = run.max_error(lu, "out")
        if report is not None and (not report.met or delta > report.error_bound_v + 1e-10):
            raise ArithmeticError("unconfirmed voltage target or inconsistent bound")
        v = run.v("out")
        k = np.flatnonzero(run.t > CLEAR)
        peak = k[np.argmax(v[k])]
        return dict(
            solver="analytic_hhl" if clock else "lu", clock_qubits=clock, scaling=scaling,
            dt_s=DT, fault_on_s=ON, fault_clear_s=CLEAR, end_s=END, steps=len(v) - 1,
            peak_after_clear_v=v[peak], peak_time_s=run.t[peak],
            vs_continuous_v=np.max(np.abs(v - v_ref)),
            vs_continuous_a=np.max(np.abs(run.i("L") - i_ref)),
            vs_lu_v=delta, target_v=goal.atol_v if report else None,
            bound_v=report.error_bound_v if report else None,
            corrections=int(report.refinements.sum()) if report else None,
            logical_calls=run.solver.get("quantum_calls"),
            expected_attempts=run.solver.get("expected_postselection_attempts"),
        )

    def simulate_hhl(clock, scaling, mode):
        solver = qt.HHLSolver(clock, mode=mode)
        if scaling == "diagonal":
            solver = qt.DiagonalScaling(solver)
        return simulate_switched(circuit, DT, END, events, solver,
                                 align_events=True, accuracy=goal)

    rows, checks = [summarize(lu)], []
    for m in (5, 6):
        for scaling in ("none", "diagonal"):
            run = simulate_hhl(m, scaling, "analytic")
            rows.append(summarize(run, m, scaling))
            if not check_circuits:
                continue
            other = simulate_hhl(m, scaling, "circuit")
            difference_v = other.max_error(run, "out")
            difference_a = float(np.max(np.abs(other.i("L") - run.i("L"))))
            if not (difference_v < 1e-8 and difference_a < 1e-8
                    and np.array_equal(other.accuracy.refinements, run.accuracy.refinements)
                    and other.solver["quantum_calls"] == run.solver["quantum_calls"]):
                raise ArithmeticError(f"circuit and analytic HHL disagree for {m} clocks, {scaling}")
            checks.append(dict(
                clock_qubits=m, scaling=scaling, dt_s=DT, steps=len(run.t) - 1,
                max_voltage_difference_v=difference_v, max_current_difference_a=difference_a,
                circuit_vs_lu_v=other.max_error(lu, "out"), bound_v=other.accuracy.error_bound_v,
                logical_calls=other.solver["quantum_calls"],
                statevectors=other.solver["statevector_simulations"],
            ))
    return rows, checks


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--check-circuits", action="store_true",
                        help="compare each adaptive run with an ideal Qiskit statevector simulation")
    args = parser.parse_args()
    rows, checks = study(check_circuits=args.check_circuits)
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "fault_clearing.csv"
    write_csv(path, rows)
    if checks:
        write_csv(args.out / "fault_circuit_check.csv", checks)
        print(f"Checked {len(checks)} Qiskit runs. Largest circuit vs analytic differences "
              f"{max(r['max_voltage_difference_v'] for r in checks):.4g} V and "
              f"{max(r['max_current_difference_a'] for r in checks):.4g} A")
    print(f"LU sampled peak after clearing {rows[0]['peak_after_clear_v']:.4f} V, "
          f"maximum difference from continuous solution {rows[0]['vs_continuous_v']:.4f} V")
    print("HHL clock / scaling     vs LU (mV)    bound (mV)     calls    est. attempts")
    for row in rows[1:]:
        print(f"{row['clock_qubits']:9d} / {row['scaling']:<10} {row['vs_lu_v']*1e3:10.5f} "
              f"{row['bound_v']*1e3:13.5f} {row['logical_calls']:9,d} "
              f"{row['expected_attempts']:16,.0f}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
