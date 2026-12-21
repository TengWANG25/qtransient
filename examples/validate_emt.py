"""Check same-grid solver errors and unshifted continuous-time errors.

Run python examples/validate_emt.py --out benchmark-run from the source root.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient.validation import line_reference, series_rlc_reference
from emt_accuracy import series_rlc
from line_energization import build_circuit


def _maximum(a, b):
    if a.shape != b.shape or not np.isfinite(a - b).all():
        raise ArithmeticError("invalid or mismatched samples")
    return float(np.max(np.abs(a - b)))


def validate():
    """Yield maximum absolute errors on the unshifted observation grid."""
    cases = [
        ("line", build_circuit(), line_reference, "n4", "L1", 20e-3),
        ("rlc", series_rlc(), series_rlc_reference, "n2", "L", 5e-3),
    ]
    for case, circuit, reference, node, coil, end in cases:
        previous = None
        target = qt.VoltageTolerance(node, 1e-3, max_refinements=6, on_failure="raise")
        for dt in (20e-6, 10e-6, 5e-6):
            lu = qt.simulate(circuit, dt, end)
            truth = reference(lu.t)
            lu_v = _maximum(lu.v(node), truth.voltage_v)
            lu_i = _maximum(lu.i(coil), truth.current_a)
            orders = ("", "")
            if previous is not None:
                if lu_v <= 0 or lu_i <= 0:
                    raise ArithmeticError("unexpected zero error in the refinement study")
                orders = np.log2(previous / np.array([lu_v, lu_i]))
                # Both benchmark sources jump at closure. Unshifted errors
                # should approximately halve when the time step is halved.
                if not np.all((0.85 < orders) & (orders < 1.15)):
                    raise ArithmeticError(f"{case} at dt={dt}: unexpected LU orders {orders}")
            previous = np.array([lu_v, lu_i])

            hhl = qt.simulate(circuit, dt, end, qt.HHLSolver(6, mode="analytic"), accuracy=target)
            solver_v = hhl.max_error(lu, node)
            total_v = _maximum(hhl.v(node), truth.voltage_v)
            if not hhl.accuracy.met or solver_v > target.atol_v + 1e-10:
                raise ArithmeticError(f"{case} at dt={dt}: solver target missed")
            if abs(total_v - lu_v) > solver_v + 1e-10:
                raise ArithmeticError("inconsistent error decomposition")
            yield dict(
                case=case, node=node, inductor=coil, dt_s=dt, end_s=end,
                steps=len(lu.t) - 1, clock_qubits=6, target_v=target.atol_v,
                lu_vs_continuous_v=lu_v, lu_vs_continuous_a=lu_i,
                lu_voltage_order=orders[0], lu_current_order=orders[1],
                hhl_vs_lu_v=solver_v, hhl_solver_bound_v=hhl.accuracy.error_bound_v,
                hhl_vs_continuous_v=total_v,
                hhl_vs_continuous_a=_maximum(hhl.i(coil), truth.current_a),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks")
    args = parser.parse_args()
    rows = list(validate())
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "validation.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"Verified {len(rows)} runs against continuous-time references. Saved {path}")


if __name__ == "__main__":
    main()
