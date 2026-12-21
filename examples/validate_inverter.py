"""Check all three delta currents against an independent ngspice inverter.

Run python examples/validate_inverter.py --out benchmark-run from the checkout.
Pass --ngspice PATH if the console executable is outside PATH.
"""
from __future__ import annotations

import argparse
import csv
from math import pi, sin
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

END = 0.04
TMAX = 0.5e-6
PHASES = (0., -2*pi/3, 2*pi/3)
CONSOLE = "ngspice_con" if sys.platform == "win32" else "ngspice"


def _pulses(phase):
    # Construct the 40 pulses independently of qtransient's event scheduler.
    for j in range(40):
        center = (j + .5) * 1e-3
        half = .25e-3 * (1 + .8 * sin(2 * pi * 50 * center + phase))
        yield center - half, center + half


def exact_delta(t):
    """Default inverter currents (A) at times in [0, 0.04] s, columns ab, bc, ca.

    Branch currents sum to zero in this symmetric delta. In that subspace
    the three scalar equations have L-M = 1.6 mH and R+3*Ron = 6.3 ohm.
    Propagate only between gate edges, independently of the observation grid.
    See docs/inverter_spice.md for the derivation and assumptions.
    """
    if np.iscomplexobj(t):
        raise ValueError("sample times must be real")
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if t.ndim != 1 or not t.size or not np.all((0 <= t) & (t <= END)):
        raise ValueError("provide a vector of sample times between zero and 40 ms")
    edges = np.array([list(_pulses(p)) for p in PHASES]).reshape(3, -1)
    starts = np.r_[0., np.unique(edges)]
    high = np.column_stack([np.searchsorted(e, starts, side="right") % 2 for e in edges])
    steady = (48 / 6.3) * (high - np.roll(high, -1, axis=1))
    rate = 6.3 / 1.6e-3
    current = np.zeros_like(steady)
    for j, fraction in enumerate(-np.expm1(-rate * np.diff(starts))):
        current[j+1] = current[j] + fraction * (steady[j] - current[j])
    k = np.searchsorted(starts, t, side="right") - 1
    fraction = -np.expm1(-rate * (t - starts[k]))
    return current[k] + fraction[:, None] * (steady[k] - current[k])


def _deck():
    lines = ["""Two-level inverter and delta-connected load
Vbus dc 0 48
Lab a xab 2m IC=0
Rab xab b 6
Lbc b xbc 2m IC=0
Rbc xbc c 6
Lca c xca 2m IC=0
Rca xca a 6
K1 Lab Lbc 0.2
K2 Lbc Lca 0.2
K3 Lca Lab 0.2
.model gate SW(VT=0 VH=0 RON=0.1 ROFF=1e8)"""]
    for p, shift in zip("abc", PHASES):
        # Reversing the two control terminals gives a complementary low gate.
        lines.extend([f"Sh{p} dc {p} g{p} 0 gate OFF",
                      f"Sl{p} {p} 0 0 g{p} gate ON",
                      f"Vg{p} g{p} 0 PWL(0 -1"])
        for start, stop in _pulses(shift):
            lines.append(f"+ {start-1e-9:.16g} -1 {start+1e-9:.16g} 1"
                         f" {stop-1e-9:.16g} 1 {stop+1e-9:.16g} -1")
        lines[-1] += ")"
    lines.append(f""".options method=trap reltol=1e-7 abstol=1e-11 vntol=1e-9 trtol=7 chgtol=1e-10
.tran 5u {END:g} 0 {TMAX:g} uic
.control
set wr_singlescale
set numdgt=16
run
wrdata currents.txt i(Lab) i(Lbc) i(Lca)
quit
.endc
.end
""")
    return "\n".join(lines)


def _read_trace(path):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 4 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("expected ngspice time and three finite branch currents")
    # ngspice may return success even when transient analysis stopped early.
    t = data[:, 0]
    if t[0] < 0 or not np.isclose(t[-1], END, rtol=1e-12, atol=0) or np.any(np.diff(t) <= 0):
        raise ValueError("ngspice times must increase through the full 40 ms")
    if t[0] > 0:  # UIC can omit the known zero-energy state.
        data = np.vstack((np.zeros(4), data))
    if np.max(np.diff(data[:, 0])) > TMAX * (1 + 1e-8):
        raise ValueError("ngspice trace exceeds the maximum time step")
    return data.T


def _spice(executable, deck):
    executable = str(Path(executable).resolve())
    banner = subprocess.check_output([executable, "-v"], text=True, errors="replace",
                                     stderr=subprocess.STDOUT, timeout=15)
    match = re.search(r"ngspice-(\d[\d.+]*)", banner, re.I)
    if not match:
        raise RuntimeError("expected the ngspice console executable")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "currents.txt"
        result = subprocess.run([executable, "-n", "-b", str(deck.resolve())],
                                cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", timeout=60)
        if result.returncode or not path.is_file() or "aborted" in result.stdout.lower():
            raise RuntimeError(f"ngspice failed on {deck.name}\n{result.stdout[-1500:]}")
        return match[1], _read_trace(path)


def validate(executable, out):
    """Write the standalone deck and yield one set of maximum errors per grid."""
    from qtransient.inverter import three_phase_inverter
    from qtransient.switching import simulate_switched

    out.mkdir(exist_ok=True, parents=True)
    deck = out / "inverter.cir"
    deck.write_text(_deck(), encoding="ascii")
    version, trace = _spice(executable, deck)
    circuit, events = three_phase_inverter()
    previous = None
    for dt in (20e-6, 10e-6, 5e-6):
        lu = simulate_switched(circuit, dt, END, events, align_events=True)
        currents = np.column_stack([lu.i(name) for name in ("Lab", "Lbc", "Lca")])
        exact = exact_delta(lu.t)
        spice = np.column_stack([np.interp(lu.t, trace[0], i) for i in trace[1:]])
        if not (np.isfinite(currents).all() and np.isfinite(spice).all()):
            raise ArithmeticError("nonfinite branch currents")
        reference_error = np.max(np.abs(spice - exact))
        if reference_error > 1e-4:
            raise ArithmeticError(f"ngspice current differs by {reference_error} A")
        errors = np.max(np.abs(currents - spice), axis=0)
        # Regression thresholds apply to this specified converter only.
        if errors.max() > 0.12 * (dt / 20e-6):
            raise ArithmeticError(f"inverter current mismatch at {dt} s: {errors} A")
        if previous is not None and not np.all((.4 * previous < errors) & (errors < .6 * previous)):
            raise ArithmeticError(f"unexpected convergence of branch currents at {dt} s")
        previous = errors
        yield dict(dt_s=dt, end_s=END, steps=len(lu.t) - 1, ngspice_version=version,
                   ngspice_tmax_s=TMAX, ngspice_vs_exact_a=reference_error,
                   lu_vs_exact_a=np.max(np.abs(currents - exact)), lu_vs_ngspice_a=errors.max(),
                   ab_vs_ngspice_a=errors[0], bc_vs_ngspice_a=errors[1], ca_vs_ngspice_a=errors[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngspice", help="path to the ngspice console executable")
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    exe = shutil.which(args.ngspice or CONSOLE)
    if not exe:
        parser.error("install ngspice or supply --ngspice PATH to the console executable")
    rows = list(validate(exe, args.out))
    path = args.out / "inverter_spice.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"Checked three branch currents on {len(rows)} grids with ngspice "
          f"{rows[0]['ngspice_version']}. Saved {path}")


if __name__ == "__main__":
    main()
