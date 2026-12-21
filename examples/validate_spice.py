"""Compare LU and analytic HHL waveforms with three independent ngspice decks.

Run python examples/validate_spice.py --out benchmark-run with the ngspice
console executable on PATH, or pass --ngspice PATH. See docs/spice.md.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import qtransient as qt
from qtransient.switching import simulate_switched
from qtransient.validation import EMTReference, line_reference, series_rlc_reference
from emt_accuracy import series_rlc
from fault_clearing import continuous, feeder
from line_energization import build_circuit

# These decks do not use qtransient's topology, stamps or source sampling.
LINE = """Two-section line
Vs src 0 SIN(0 1 60 0 0 90)
Rs src n1 1
L1 n1 n2 5m IC=0
C1 n2 0 20u IC=0
R2 n2 n3 2
L2 n3 n4 5m IC=0
C2 n4 0 20u IC=0
Rload n4 0 50
"""
RLC = """Series RLC
Vs src 0 1
R src n1 1
L n1 n2 1m IC=0
C n2 0 100u IC=0
"""
FAULT = """48 V feeder with shunt fault
Vs src 0 48
R src send 1
L send out 1m IC=0
C out 0 200u IC=0
Rload out 0 12
Vctl ctl 0 PWL(0 0 8.009999m 0 8.010001m 1 12.009999m 1 12.010001m 0)
Sfault out 0 ctl 0 shunt OFF
.model shunt SW(VT=0.5 VH=0 RON=0.6 ROFF=1e9)
.options trtol=1 chgtol=1e-16
"""
TMAX = 0.25e-6
CONSOLE = "ngspice_con" if sys.platform == "win32" else "ngspice"


def _deck(netlist, end, node, coil):
    return netlist + f""".options method=trap reltol=1e-8 abstol=1e-12 vntol=1e-10
.tran 5u {end:g} 0 {TMAX:g} uic
.control
set wr_singlescale
set numdgt=15
run
wrdata trace.txt v({node}) i({coil})
quit
.endc
.end
"""


def _read_trace(path, end):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 3 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("expected finite ngspice time, voltage and current columns")
    t = data[:, 0]
    if t[0] < 0 or not np.isclose(t[-1], end, rtol=1e-12, atol=0) or np.any(np.diff(t) <= 0):
        raise ValueError("ngspice times must increase through the full interval")
    # UIC may omit t=0. The observed capacitor and inductor both have IC=0.
    if t[0] > 0:
        data = np.vstack(([0., 0., 0.], data))
    if np.max(np.diff(data[:, 0])) > TMAX * (1 + 1e-8):
        raise ValueError("ngspice trace exceeds the requested maximum time step")
    return data.T


def _run(executable, deck, end):
    # A new working directory prevents a failed run from reusing an old trace.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.txt"
        result = subprocess.run([executable, "-n", "-b", str(deck.resolve())],
                                cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", timeout=60)
        if result.returncode or not path.is_file():
            raise RuntimeError(f"ngspice failed on {deck.name}\n{result.stdout[-1500:]}")
        return _read_trace(path, end)


def _error(a, b):
    if a.shape != b.shape or not np.isfinite(a - b).all():
        raise ArithmeticError("invalid comparison samples")
    return float(np.max(np.abs(a - b)))


def validate(executable, out):
    """Write the three decks and yield errors on each qtransient observation grid."""
    executable = str(Path(executable).resolve())
    banner = subprocess.check_output([executable, "-v"], text=True, errors="replace",
                                     stderr=subprocess.STDOUT, timeout=15)
    match = re.search(r"ngspice-(\d[\d.+]*)", banner, re.I)
    if not match:
        raise RuntimeError("expected the ngspice console executable")
    out.mkdir(exist_ok=True, parents=True)

    def fault_reference(times):
        current, voltage = continuous(times)
        return EMTReference(voltage, current)

    dc, events = feeder()
    cases = [
        ("line", LINE, build_circuit(), line_reference, "n4", "L1", 20e-3, {}),
        ("rlc", RLC, series_rlc(), series_rlc_reference, "n2", "L", 5e-3, {}),
        ("fault", FAULT, dc, fault_reference, "out", "L", 20e-3,
         dict(events=events, align_events=True)),
    ]
    for case, netlist, circuit, reference, node, coil, end, options in cases:
        deck = out / f"{case}.cir"
        deck.write_text(_deck(netlist, end, node, coil), encoding="ascii")
        t, voltage, current = _run(executable, deck, end)
        switched = case == "fault"
        simulate = simulate_switched if switched else qt.simulate
        target = qt.VoltageTolerance(node, 1e-3, max_refinements=8 if switched else 6,
                                     on_failure="raise")
        max_v, max_i = (1e-3, 1e-4) if switched else (1e-6, 1e-7)
        previous = None
        for dt in (20e-6, 10e-6, 5e-6):
            lu = simulate(circuit, dt, end, **options)
            v = np.interp(lu.t, t, voltage)
            i = np.interp(lu.t, t, current)
            exact = reference(lu.t)
            ref_v = _error(v, exact.voltage_v)
            ref_i = _error(i, exact.current_a)
            if ref_v > max_v or ref_i > max_i:
                raise ArithmeticError(f"{case}: ngspice reference mismatch {ref_v} V, {ref_i} A")
            hhl = simulate(circuit, dt, end, solver=qt.HHLSolver(6, mode="analytic"),
                           accuracy=target, **options)
            if not np.array_equal(lu.t, hhl.t):
                raise ArithmeticError(f"{case}: LU and HHL time grids differ")
            solver_v = _error(hhl.v(node), lu.v(node))
            bound = hhl.accuracy.error_bound_v
            if not (hhl.accuracy.met and solver_v <= bound + 1e-10 and bound <= target.atol_v + 1e-10):
                raise ArithmeticError(f"{case}: missed HHL solver target at {dt} s")
            errors = np.array([_error(lu.v(node), v), _error(lu.i(coil), i),
                               _error(hhl.v(node), v), _error(hhl.i(coil), i)])
            if previous is not None and np.any(errors >= previous):
                raise ArithmeticError(f"{case}: waveform errors did not decrease at {dt} s")
            previous = errors
            yield dict(case=case, node=node, inductor=coil, dt_s=dt, end_s=end,
                       steps=len(lu.t) - 1, clock_qubits=6, target_v=target.atol_v,
                       ngspice_version=match[1], ngspice_tmax_s=TMAX,
                       ngspice_vs_continuous_v=ref_v, ngspice_vs_continuous_a=ref_i,
                       lu_vs_ngspice_v=errors[0], lu_vs_ngspice_a=errors[1],
                       hhl_vs_ngspice_v=errors[2], hhl_vs_ngspice_a=errors[3],
                       hhl_vs_lu_v=solver_v, hhl_solver_bound_v=hhl.accuracy.error_bound_v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngspice", help="path to the ngspice console executable")
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    exe = shutil.which(args.ngspice or CONSOLE)
    if not exe:
        parser.error("install ngspice or supply --ngspice PATH to the console executable")
    rows = list(validate(exe, args.out))
    path = args.out / "spice.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"Verified {len(rows)} runs with ngspice {rows[0]['ngspice_version']}. Saved {path}")


if __name__ == "__main__":
    main()
