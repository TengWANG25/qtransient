#!/usr/bin/env python3
"""Compare qtransient's three-phase transformer with PSCAD's classical model.

Run from the repository root after run_transformer_benchmark.py has written
examples/pscad/results/pscad_xf_*.csv (the PSCAD 5.0.2 results are included):

    python examples/pscad/compare_transformer_with_pscad.py

It simulates each PSCAD case with start="pscad", prints the largest differences
over all samples and writes pscad_transformer_summary.csv next to this script,
or into --out DIR.

The voltages are those of nine nodes to ground. The currents are those of the
six windings. PSCAD reports them without the current of the core loss and one
sample later than the voltages that belong to them.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from run_transformer_benchmark import CASES, DELTA, DT_US, HZ  # the data that PSCAD used

import qtransient as qt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
GROUPS = {  # the vector group that each PSCAD case stands for
    "yn_yn": "YNyn0", "y_yn": "Yyn0", "yn_d_1": "YNd1", "yn_d_2": "YNd11", "d_yn_1": "Dyn11", "d_yn_2": "Dyn1",
    "d_d": "Dd0", "distribution": "Dyn1",
}


def load_pscad(name: str) -> dict:
    """Read a CSV written by run_transformer_benchmark.py into {column: array}, in kV and kA."""
    with open(RESULTS / f"pscad_xf_{name}.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r]
    header = [h.strip().strip('"') for h in rows[0]]
    data = np.array([[float(x) for x in r] for r in rows[1:]])
    return {h: data[:, k] for k, h in enumerate(header)}


def build(name: str, group: str, data: dict) -> qt.Circuit:
    """The network of run_transformer_benchmark.py in volts, amperes and ohms."""
    net = qt.Circuit(f"PSCAD {name}")
    peak = data["hv_kv"] * 1e3 * math.sqrt(2 / 3)
    for phase, angle, ohm in zip("ABC", (0, -120, 120), data["load_ohm"]):
        net.add_voltage_source("V" + phase, "S" + phase, "0", qt.sine(peak, HZ, angle), r_series=data["source_ohm"])
        net.add_inductor("L" + phase, "S" + phase, "H" + phase, data["source_h"])
        net.add_resistor("R" + phase, "L" + phase, "0", ohm)
    net.add_capacitor("C", "LA", "0", data["load_f"])
    net.add_transformer("T1", ("HA", "HB", "HC"), ("LA", "LB", "LC"), group, rated_va=data["mva"] * 1e6,
                        hv_v=data["hv_kv"] * 1e3, lv_v=data["lv_kv"] * 1e3, frequency_hz=HZ,
                        reactance_pu=data["x_pu"], resistance_pu=data["copper_pu"],
                        magnetizing_pu=data["im_percent"] / 100, core_loss_pu=data["core_pu"])
    return net


def winding_currents(run, w1: int, w2: int, grounded: bool, data: dict) -> dict:
    """Currents of the six windings in ampere, under PSCAD's names, without the current of the core loss."""
    out = {}
    for side, w, node, kv in (("1", w1, "H", data["hv_kv"]), ("2", w2, "L", data["lv_kv"])):
        tag = "T1.hv." if side == "1" else "T1.lv."
        star = 0.0 if grounded or side == "2" else run.v("T1.hv.n")
        core = 2 * (kv * 1e3) ** 2 / (1 if w == DELTA else 3) / (data["mva"] * 1e6 / 3) / data["core_pu"]
        for k, phase in enumerate("ABC"):
            if w == DELTA:
                pair = phase + "ABC"[(k + 1) % 3]
                volts, name = run.v(node + pair[0]) - run.v(node + pair[1]), pair
            else:
                volts, name = run.v(node + phase) - star, phase
            out[f"I{side}{name}"] = run.i(tag + name.lower()) - volts / core
    return out


def compare(name: str, w1, w2, lead, grounded, data) -> dict:
    """{quantity: (largest difference, peak)} over all samples, in volts and amperes."""
    ps = load_pscad(name)
    run = qt.simulate(build(name, GROUPS[name], data), DT_US * 1e-6, ps["TIME"][-1], start="pscad")
    volts = {f"V_{n}{p}": run.v(n + p) for n in "SHL" for p in "ABC"}
    amps = winding_currents(run, w1, w2, grounded, data)
    result = {}
    for label, waves, late in (
        ("volts_high", {k: v for k, v in volts.items() if k[2] != "L"}, 0),  # the sources' side of the transformer
        ("volts_low", {k: v for k, v in volts.items() if k[2] == "L"}, 0),
        ("amps_high", {k: i for k, i in amps.items() if k[1] == "1"}, 1),
        ("amps_low", {k: i for k, i in amps.items() if k[1] == "2"}, 1),
    ):
        worst = max(np.abs(1e3 * ps[k][late:] - wave[:len(wave) - late]).max() for k, wave in waves.items())
        result[label] = worst, max(np.abs(wave).max() for wave in waves.values())
    return result


def main(out: Path = HERE) -> list:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (name, *settings) in enumerate(CASES):
        found = compare(name, *settings)
        if not k:
            print(f"{'case':13s} {'group':6s} " + " ".join(f"{quantity:>21s}" for quantity in found))
        print(f"{name:13s} {GROUPS[name]:6s} " + " ".join(f"{worst:9.2e} of {peak:8.4g}" for worst, peak in found.values()))
        rows += [(name, GROUPS[name], quantity, quantity[0].upper(), f"{worst:.3e}", f"{peak:.6g}")
                 for quantity, (worst, peak) in found.items()]
    with open(out / "pscad_transformer_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["case", "group", "quantity", "unit", "largest_difference", "peak"])
        writer.writerows(rows)
    print(f"Saved {out / 'pscad_transformer_summary.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE, help="output directory (default: %(default)s)")
    main(parser.parse_args().out)
