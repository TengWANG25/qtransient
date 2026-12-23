#!/usr/bin/env python3
"""Compare qtransient's rectifier with PSCAD's diodes, and both with the exact solution.

Run from the repository root after run_rectifier_benchmark.py has written
examples/pscad/results/pscad_rc_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_rectifier_with_pscad.py

It simulates the six networks with the four time steps of the PSCAD runs, prints
the largest errors of the line currents and of the DC voltage and writes
pscad_rectifier_summary.csv next to this script, or into --out DIR. Both programs
approximate the same waveforms with a time step. The exact solution of
examples/validate_rectifier.py has none, so it tells how far each of them is off.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import validate_rectifier as reference  # noqa: E402
from run_rectifier_benchmark import CASES, HZ, OFF_OHM, ON_OHM, RISE, STEPS_US, T_END  # noqa: E402 - what PSCAD used

import qtransient as qt  # noqa: E402

RESULTS = HERE / "results"
TIMES = reference.GRID * np.arange(1, round(T_END / reference.GRID) + 1)  # every 100 us
FIELDS = ("case", "step_us", "quantity", "unit", "pscad_error", "qtransient_error", "difference", "peak")


def load_pscad(name: str) -> dict:
    """Read a CSV written by run_rectifier_benchmark.py into {step in us: {column: array}}, in s and kV."""
    with open(RESULTS / f"pscad_rc_{name}.csv", newline="", encoding="utf-8") as fh:
        header, *rows = csv.reader(fh)
    data = np.array(rows, dtype=float)
    return {dt: dict(zip(header[1:], data[data[:, 0] == dt, 1:].T)) for dt in STEPS_US}


def build(name: str, data: dict) -> qt.Circuit:
    """The network of run_rectifier_benchmark.py in volts, amperes and ohms."""
    if (HZ, RISE) != (reference.HZ, reference.RISE):
        raise ValueError("the exact solution is made for other sources")
    net = qt.Circuit(f"PSCAD {name}")
    phases = data["phases"]
    for phase, angle in zip(phases, reference.ANGLES):
        net.add_voltage_source("V" + phase, "S" + phase, "0", reference.Rising(data["peak_v"], angle),
                               r_series=data["ohm"])
        net.add_inductor("L" + phase, "S" + phase, "K" + phase, data["henry"])
    ac = ["K" + phase for phase in phases]
    if data["transformer"]:
        t, low = data["transformer"], ["M" + phase for phase in phases]
        net.add_transformer("T1", ac, low, "Dyn1", rated_va=t["mva"] * 1e6, hv_v=t["hv_kv"] * 1e3,
                            lv_v=t["lv_kv"] * 1e3, frequency_hz=HZ, reactance_pu=t["x_pu"],
                            resistance_pu=t["copper_pu"], magnetizing_pu=t["im_percent"] / 100,
                            core_loss_pu=t["core_pu"])
        ac = low
    if len(ac) == 1:
        ac.append("0")
    ohm, farad = data["snubber"] or (None, None)
    net.add_rectifier("R1", ac, "P", "N", on_ohm=ON_OHM, off_ohm=OFF_OHM, forward_v=data["forward_v"],
                      snubber_ohm=ohm, snubber_f=farad)
    bus = "P"
    if data["choke_h"]:
        bus = "D"
        net.add_inductor("choke", "P", "D", data["choke_h"])
    if data["farad"]:
        net.add_capacitor("C", bus, "N", data["farad"])
    net.add_resistor("load", bus, "N", data["load_ohm"])
    return net


def compare(name: str, data: dict) -> list:
    """One row per time step and quantity, with the largest values over the samples every 100 us."""
    net, bus = build(name, data), "D" if data["choke_h"] else "P"
    currents, _, volts = reference.Exact(net).run(T_END).sample(TIMES)
    exact = {"line current": np.array([currents["L" + phase] for phase in data["phases"]]),
             "DC voltage": volts[bus] - volts["N"]}
    rows = []
    for dt, ps in load_pscad(name).items():
        k = np.rint(TIMES / ps["TIME"][1]).astype(int)
        pscad = {"line current": 1e3 * np.array([ps["V_E" + phase] - ps["V_S" + phase]
                                                 for phase in data["phases"]])[:, k] / data["ohm"],
                 "DC voltage": 1e3 * (ps["V_" + bus] - ps["V_N"])[k]}
        run = qt.simulate(net, dt * 1e-6, T_END)
        k = np.rint(TIMES / (dt * 1e-6)).astype(int)
        ours = {"line current": np.array([run.i("L" + phase) for phase in data["phases"]])[:, k],
                "DC voltage": run.vdiff(bus, "N")[k]}
        for what, unit in (("line current", "A"), ("DC voltage", "V")):
            rows.append((name, f"{dt:g}", what, unit, *(float(np.abs(gap).max()) for gap in (
                pscad[what] - exact[what], ours[what] - exact[what], pscad[what] - ours[what], exact[what]))))
    return rows


def main(out: Path = HERE) -> list:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, data in CASES:
        found = compare(name, data)
        for _, dt, what, unit, pscad, ours, apart, peak in found:
            print(f"{name:12s} {dt:>3s} us  {what:12s} error of PSCAD {pscad:8.2g}, of qtransient {ours:8.2g}, "
                  f"apart {apart:8.2g} of {peak:.4g} {unit}")
        rows += found
    with open(out / "pscad_rectifier_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows([*row[:4], *(f"{value:.3e}" for value in row[4:7]), f"{row[7]:.6g}"] for row in rows)
    print(f"Saved {out / 'pscad_rectifier_summary.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
