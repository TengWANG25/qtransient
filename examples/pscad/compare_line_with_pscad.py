#!/usr/bin/env python3
"""Compare qtransient's travelling-wave line with PSCAD's Bergeron model.

Run from the repository root after run_line_benchmark.py has written
examples/pscad/results/pscad_tl_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_line_with_pscad.py

It simulates each PSCAD case with start="pscad", prints the largest differences
over all samples and writes pscad_line_summary.csv next to this script, or into
--out DIR. The voltages are those of all nodes to ground: behind the source's
resistance (S), at the sending end (K), at the receiving end (M) and, with a
transformer, on its low side (L).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from run_line_benchmark import (CASES, DATA, DT_US, FAULT_OHM, HZ, KV, LOAD_F, LOAD_OHM, SOURCE_H,  # what PSCAD used
                                SOURCE_OHM, TRANSMISSION)

import qtransient as qt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SIDES = {"S": "source", "K": "sending end", "M": "receiving end", "L": "behind the transformer"}


def load_pscad(name: str) -> dict:
    """Read a CSV written by run_line_benchmark.py into {column: array}, in s and kV."""
    with open(RESULTS / f"pscad_tl_{name}.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r]
    header = [h.strip().strip('"') for h in rows[0]]
    data = np.array([[float(x) for x in r] for r in rows[1:]])
    return {h: data[:, k] for k, h in enumerate(header)}


def build(name: str, conductors: int, km: float, far_end: str) -> qt.Circuit:
    """The network of run_line_benchmark.py in volts, amperes and ohms."""
    net = qt.Circuit(f"PSCAD {name}")
    phases = "ABC"[:conductors]
    for phase, angle in zip(phases, (0, -120, 120)):
        net.add_voltage_source("V" + phase, "S" + phase, "0", qt.sine(KV * 1e3 * math.sqrt(2 / 3), HZ, angle),
                               r_series=SOURCE_OHM)
        net.add_inductor("L" + phase, "S" + phase, "K" + phase, SOURCE_H)
    start, end = (["K" + p for p in phases], ["M" + p for p in phases])
    travel, surge = ([DATA[key] for key in keys] for keys in (("t1", "t0"), ("z1", "z0")))  # per metre, and in ohm
    values = dict(r_ohm_per_km=[1e3 * DATA["r1"], 1e3 * DATA["r0"]],
                  l_h_per_km=[1e3 * z * t for z, t in zip(surge, travel)],
                  c_f_per_km=[1e3 * t / z for z, t in zip(surge, travel)])
    if conductors == 1:
        start, end, values = start[0], end[0], {key: value[0] for key, value in values.items()}
    net.add_line("line", start, end, length_km=km, **values)
    if far_end == "transformer":
        t = TRANSMISSION
        net.add_transformer("T1", end, ["L" + p for p in phases], "YNd1", rated_va=t["mva"] * 1e6,
                            hv_v=t["hv_kv"] * 1e3, lv_v=t["lv_kv"] * 1e3, frequency_hz=HZ, reactance_pu=t["x_pu"],
                            resistance_pu=t["copper_pu"], magnetizing_pu=t["im_percent"] / 100,
                            core_loss_pu=t["core_pu"])
        for phase, ohm in zip(phases, t["load_ohm"]):
            net.add_resistor("R" + phase, "L" + phase, "0", ohm)
        net.add_capacitor("C", "LA", "0", t["load_f"])
    elif far_end == "load":
        for phase, ohm in zip(phases, LOAD_OHM):
            net.add_resistor("R" + phase, "M" + phase, "0", ohm)
        net.add_capacitor("C", "MA", "0", LOAD_F)
    elif far_end == "fault":
        net.add_resistor("fault", "MA", "0", FAULT_OHM)
    return net


def compare(name: str, *settings) -> dict:
    """{place: (largest difference, peak)} over all samples, in volts."""
    ps = load_pscad(name)
    run = qt.simulate(build(name, *settings), DT_US * 1e-6, ps["TIME"][-1], start="pscad")
    found = {}
    for column in ps:
        if column != "TIME":
            ours, side = run.v(column[2:]), column[2]
            worst, peak = found.get(SIDES[side], (0.0, 0.0))
            found[SIDES[side]] = (max(worst, float(np.abs(1e3 * ps[column] - ours).max())),
                                  max(peak, float(np.abs(ours).max())))
    return found


def main(out: Path = HERE) -> list:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, *settings in CASES:
        found = compare(name, *settings)
        print(f"{name:12s} " + "   ".join(f"{place} {worst:.2e} of {peak:.4g} V"
                                         for place, (worst, peak) in found.items()))
        rows += [(name, place, "V", f"{worst:.3e}", f"{peak:.6g}") for place, (worst, peak) in found.items()]
    with open(out / "pscad_line_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["case", "voltage", "unit", "largest_difference", "peak"])
        writer.writerows(rows)
    print(f"Saved {out / 'pscad_line_summary.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
