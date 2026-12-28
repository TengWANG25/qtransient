"""Read PSS/E DYR files and start a run from each that comes with its RAW file.

Run from the checkout. A RAW file belongs to the DYR file behind it:

    python examples/psse/check_dyr_files.py grid.raw grid.dyr
    python examples/psse/check_dyr_files.py folder --out benchmark-run

For every DYR file the script prints how many generators it describes and which models the reader does
not know. It leaves these out. With a RAW file it also builds the circuit and simulates 20 ms in steady
state. Nothing should change then, so it prints the largest changes of the voltages and speeds of all
generators. It also tells which limits had to move for the operating point.

With --out the table also goes to psse_dyr_files.csv. docs/psse.md has the results for public files.
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
import time
import warnings
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

DT, END = 50e-6, 20e-3
FIELDS = ("file", "machines", "inverters", "sources", "left_out", "buses", "limits_moved", "voltage_change",
          "speed_change", "note")


def read(path):
    """The dynamic data without the models that the reader does not know."""
    try:
        return pf.load_psse_dyr(path)
    except ValueError as error:
        missing = re.search(r"replace=(\{.*\})$", str(error))
        if not missing:
            raise
        return pf.load_psse_dyr(path, replace=ast.literal_eval(missing[1]))


def begin(raw, data):
    """Start a run. Return what the table holds of it."""
    case = pf.load_psse_raw(raw)
    base_kv = None if case.bus[:, 9].all() else 138.0
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        net = pf.to_circuit(case, dynamics=data, base_kv=base_kv)
    moved = [part for w in told if "outside some limits" in str(w.message) for part in str(w.message).split("; ")]
    clock = time.perf_counter()
    run = qt.simulate(net, DT, END, start="steady")
    print(f"    {len(run.t)} samples of {len(run.nodes)} voltages in {time.perf_counter() - clock:.0f} s")
    change = {kind: max((np.abs(y / y[0] - 1).max() for name, y in run.signals.items() if name.endswith(f".{kind}")),
                        default="") for kind in ("v", "rpm")}
    return dict(buses=case.n_bus, limits_moved=len(moved), voltage_change=change["v"], speed_change=change["rpm"])


def check(raw, dyr):
    """One row of the table."""
    row = dict.fromkeys(FIELDS, "")
    try:
        data = read(dyr)
        row.update(machines=len(data.machines), inverters=len(data.inverters), sources=len(data.sources),
                   left_out=", ".join(f"{count} {model}" for model, count in data.left_out.items()))
        if raw:
            row.update(begin(raw, data))
    except ValueError as error:
        row["note"] = str(error)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="DYR files, each perhaps behind its RAW file, or folders")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    table, seen, raw = [], set(), None
    for given in args.paths:
        if given.suffix.lower() == ".raw":
            raw = given
            continue
        files = sorted(p for p in given.rglob("*") if p.suffix.lower() == ".dyr") if given.is_dir() else [given]
        for path in files:
            text = path.read_bytes()
            if text in seen:
                continue  # some projects keep the same file in several folders
            seen.add(text)
            print(path.name)
            name = path.relative_to(given.parent) if given.is_dir() else path
            row = {**check(raw, path), "file": name.as_posix()}
            table.append(row)
            print("    " + ", ".join(f"{key} {value:.1e}" if isinstance(value, float) else f"{key} {value}"
                                     for key, value in row.items() if key != "file" and value != ""))
        raw = None
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "psse_dyr_files.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: f"{v:.3g}" if isinstance(v, float) else v for k, v in row.items()} for row in table)


if __name__ == "__main__":
    main()
