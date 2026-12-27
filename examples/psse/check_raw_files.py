"""Read PSS/E RAW files, solve them and start a run from each.

Run from the checkout, with files or folders:

    python examples/psse/check_raw_files.py my_case.raw
    python examples/psse/check_raw_files.py folder --out benchmark-run

For every file the script prints two differences:

* The voltages in the file from the solution of qtransient's power flow. They are close if the file
  holds a solved case. Otherwise the file has no solution, or the reader is wrong.
* The voltages at t = 0 of a run with the three-phase circuit from this solution.

Devices that a power flow case cannot hold are left out, and the table names them. With --out the
table also goes to psse_files.csv. docs/psse.md has the results for public files.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

import qtransient as qt
from qtransient import powerflow as pf

DT, TURN = 50e-6, np.exp(2j * np.pi / 3)
FIELDS = "file", "revision", "buses", "left_out", "file_pu", "file_degrees", "start_pu", "start_degrees", "note"


def read(path):
    """The case and the kinds of devices that are left out."""
    try:
        return pf.load_psse_raw(path), []
    except ValueError as error:
        kinds = re.search(r"leave_out=\[(.*)\]", str(error))
        if not kinds:
            raise
        kinds = re.findall(r"'([^']*)'", kinds[1])
        return pf.load_psse_raw(path, leave_out=kinds), kinds


def apart(found, wanted):
    """Largest differences in magnitude (per unit) and angle (degrees)."""
    ratio = found / wanted
    return np.abs(np.abs(found) - np.abs(wanted)).max(), np.abs(np.degrees(np.angle(ratio))).max()


def first_sample(case, flow):
    """Voltages of all buses at t = 0 of a run, in per unit. A bus inside a transformer has none."""
    base_kv = None if case.bus[:, 9].all() else 138.0
    run = qt.simulate(pf.to_circuit(case, base_kv=base_kv, flow=flow), DT, DT, start="steady")
    out, nodes = np.full(case.n_bus, np.nan, complex), dict(zip(run.nodes, run.voltages[0]))
    for k, row in enumerate(case.bus):
        if f"{row[0]:.0f}a" in nodes:
            a, b, c = (nodes[f"{row[0]:.0f}{phase}"] for phase in "abc")
            out[k] = 2j / 3 * (a + b * TURN + c / TURN) / (1e3 * (row[9] or base_kv) * np.sqrt(2 / 3))
    return out


def check(path):
    """One row of the table."""
    row = dict.fromkeys(FIELDS, "")
    try:
        case, left_out = read(path)
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        head = next(line for line in lines if not line.startswith("@!"))
        row.update(revision=re.split(r"[\s,]+", head.strip())[2], buses=case.n_bus, left_out=", ".join(left_out))
        flow = pf.newton_power_flow(case, tol=1e-10)
        if not flow.converged:
            raise ValueError("the power flow does not converge")
        on = case.bus[:, 1] < 4
        solved = flow.vm * np.exp(1j * np.radians(flow.va))
        stored = case.bus[:, 7] * np.exp(1j * np.radians(case.bus[:, 8]))
        row["file_pu"], row["file_degrees"] = apart(stored[on], solved[on])
        begins = first_sample(case, flow)
        row["start_pu"], row["start_degrees"] = apart(*(v[~np.isnan(begins)] for v in (begins, solved)))
    except ValueError as error:
        row["note"] = str(error)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="RAW files, or folders that contain some")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    table, seen = [], set()
    for given in args.paths:
        files = sorted(p for p in given.rglob("*") if p.suffix.lower() == ".raw") if given.is_dir() else [given]
        for path in files:
            text = path.read_bytes()
            if text in seen:
                continue  # some projects keep the same file in several folders
            seen.add(text)
            name = path.relative_to(given.parent if given.is_dir() else path.parent).as_posix()
            row = {**check(path), "file": name}
            table.append(row)
            numbers = [f"{row[key]:8.1e}" if row[key] != "" else " " * 8 for key in FIELDS[4:8]]
            print(f"{path.name[:40]:40s} {row['revision']:>3s} {row['buses']!s:>5s} buses  file {numbers[0]} pu "
                  f"{numbers[1]} deg  start {numbers[2]} pu {numbers[3]} deg  {row['left_out']}{row['note'][:90]}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "psse_files.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: f"{v:.3g}" if isinstance(v, float) else v for k, v in row.items()} for row in table)


if __name__ == "__main__":
    main()
