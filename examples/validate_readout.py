"""Separate time-step and signed quantum readout errors for a two-node RC ramp.

Run python examples/validate_readout.py --out benchmark-run with the ngspice
console executable on PATH. See docs/readout_spice.md for the derivation.
"""
from __future__ import annotations

import argparse
import csv
from math import expm1
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from qiskit.quantum_info import Statevector

import qtransient as qt
from qtransient.measurement import prepare_hhl_readout
from qtransient.probe import voltage_probe


RAMP_S = 100e-6
TMAX = 20e-9
CONSOLE = "ngspice_con" if sys.platform == "win32" else "ngspice"


def ramp_circuit(polarity: int) -> qt.Circuit:
    """Inject a linear ramp from zero to +1 A or -1 A at b over 100 us."""
    if isinstance(polarity, bool) or polarity not in (-1, 1):
        raise ValueError("polarity must be +1 or -1")
    c = qt.Circuit("Two-node RC ramp")
    for node in ("a", "b"):
        c.add_resistor("R" + node, node, "0", 2.0)
        c.add_capacitor("C" + node, node, "0", 25e-6)
    c.add_resistor("Rlink", "a", "b", 1.0)
    c.add_current_source("Iin", "0", "b", lambda t: polarity * min(t / RAMP_S, 1.0))
    return c


def exact_endpoint(polarity):
    """Continuous voltage at b in volts, from the two RC modes at 100 us."""
    def modal(g):
        x = g * RAMP_S / 25e-6
        return (1.0 + expm1(-x) / x) / g

    return polarity * (modal(0.5) + modal(2.5)) / 2


def _deck(polarity):
    # Independent of qtransient stamps, history currents and sampled sources.
    return f"""Two-node symmetric RC ramp
Ra a 0 2
Rb b 0 2
Rlink a b 1
Ca a 0 25u IC=0
Cb b 0 25u IC=0
Iin 0 b PWL(0 0 100u {polarity})
.options method=trap reltol=1e-8 abstol=1e-12 vntol=1e-10
.tran 1u 100u 0 {TMAX:g} uic
.control
set numdgt=16
run
wrdata trace.txt v(b)
quit
.endc
.end
"""


def _read_endpoint(path):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 2 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("expected two finite ngspice columns for time and v(b)")
    t = data[:, 0]
    if t[0] < 0 or np.any(np.diff(t) <= 0) or not np.isclose(t[-1], RAMP_S, atol=0, rtol=1e-12):
        raise ValueError("expected increasing ngspice times through 100 us")
    if np.max(np.diff(t, prepend=0.0)) > TMAX * (1 + 1e-8):
        raise ValueError("ngspice trace exceeds the maximum time step")
    return float(data[-1, 1])


def _spice(executable, deck):
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run([executable, "-n", "-b", str(deck.resolve())],
                                cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", timeout=60)
        path = Path(tmp) / "trace.txt"
        if result.returncode or not path.is_file() or "aborted" in result.stdout.lower():
            raise RuntimeError(f"ngspice failed on {deck.name}\n{result.stdout[-1500:]}")
        return _read_endpoint(path)


def _statevector_signal(plan):
    """Calculate the signed mean on the actual measurement wire without shots."""
    circuit = plan.circuit
    measured, = [op for op in circuit.data if op.operation.name == "measure"]
    wire = circuit.find_bit(measured.qubits[0]).index
    state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    p0 = float(state.probabilities([wire])[0])
    value = plan.scale * (2 * p0 - 1)
    if not 0 <= p0 <= 1 or not abs(value - plan.ideal_value) <= 1e-10:
        raise ArithmeticError("statevector disagrees with the finite-clock prediction")
    return p0, value


def compare(polarity, spice_v):
    """Extract the final LU system on each grid and compare two readout circuits."""
    circuit = ramp_circuit(polarity)
    exact = exact_endpoint(polarity)
    if not abs(spice_v - exact) <= 1e-7:
        raise ArithmeticError("ngspice endpoint disagrees with the continuous RC solution")
    previous = np.full(2, np.inf)
    for steps in (1, 2, 4, 8):
        dt = RAMP_S / steps
        p = voltage_probe(circuit, dt, step=steps, node="b")
        errors = np.abs(p.reference_v - np.array([exact, spice_v]))
        if not np.all(errors < previous):
            raise ArithmeticError("LU endpoint failed to converge under grid refinement")
        previous = errors
        for clock in (2, 6):
            plan = prepare_hhl_readout(p.matrix, p.rhs, p.component, clock_qubits=clock)
            p0, value = _statevector_signal(plan)
            if steps == 1 and abs(value - polarity * 2 / 3) > 1e-10:
                raise ArithmeticError("first-step signed mean differs from the exact solve")
            yield dict(polarity=polarity, steps=steps, dt_s=dt, end_s=p.time_s,
                       clock_qubits=clock, circuit_qubits=plan.circuit.num_qubits,
                       exact_v=exact, ngspice_v=spice_v, lu_v=p.reference_v, p0=p0,
                       scale_v=plan.scale, circuit_v=value,
                       ngspice_vs_exact_v=abs(spice_v - exact), lu_vs_exact_v=errors[0],
                       lu_vs_ngspice_v=errors[1],
                       circuit_vs_lu_v=abs(value - p.reference_v),
                       circuit_vs_exact_v=abs(value - exact))


def validate(executable, out):
    """Write both decks and yield endpoint comparisons for the two polarities."""
    executable = str(Path(executable).resolve())
    banner = subprocess.check_output([executable, "-v"], text=True, errors="replace",
                                     stderr=subprocess.STDOUT, timeout=15)
    version = re.search(r"ngspice-(\d[\d.+]*)", banner, re.I)
    if not version:
        raise RuntimeError("expected the ngspice console executable")
    out.mkdir(exist_ok=True, parents=True)
    for polarity, label in ((1, "positive"), (-1, "negative")):
        deck = out / f"readout_{label}.cir"
        deck.write_text(_deck(polarity), encoding="ascii")
        for row in compare(polarity, _spice(executable, deck)):
            yield dict(**row, ngspice_version=version[1], ngspice_tmax_s=TMAX)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngspice", help="path to the ngspice console executable")
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    exe = shutil.which(args.ngspice or CONSOLE)
    if not exe:
        parser.error("install ngspice or supply --ngspice PATH to the console executable")
    rows = list(validate(exe, args.out))
    path = args.out / "readout_spice.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.15g}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"Checked {len(rows)} readouts with ngspice {rows[0]['ngspice_version']}. Saved {path}")


if __name__ == "__main__":
    main()
