"""Recompute signed voltage errors and CX executions from a local folding CSV."""

import argparse
import csv
from fractions import Fraction
import json
from math import isclose
from statistics import mean

BACKENDS = ("fake_lima", "fake_manila")
MODELS = ("full", "assignment")
SEEDS = (17, 42, 97)
SHOTS = 512
CX_BLOCKS = {"raw": 8, "readout": 4, "zne": 6 + 3 * 2, "combined": 3 + 3}
FIELDS = set("""
    mode backend noise compile_seed repeat sample_seed polarity measured_qubit
    cx folded_cx depth folded_depth target_v shots_per_block cal0 cal1
    base3 base4 base6 base8 fold1 fold2 raw_v readout_v zne_v combined_v resolved
""".split())


def _errors(row, sign):
    """Use exact fractions so that rounding the CSV cannot change ties."""
    a, b, x3, x4, x6, x8, y1, y2 = (
        int(row[k]) for k in ("cal0", "cal1", "base3", "base4", "base6", "base8", "fold1", "fold2"))
    # Each increment, not just each cumulative total, has a shot budget.
    increments = (a, b, x3, x4 - x3, x6 - x4, x8 - x6, y1, y2 - y1)
    if int(row["shots_per_block"]) != SHOTS or any(
            not 0 <= count <= blocks * SHOTS
            for count, blocks in zip(increments, (2, 2, 3, 1, 2, 2, 1, 1))):
        raise ValueError("invalid shot budget or cumulative zero counts")
    target = Fraction(2 * sign, 3)
    # Weights 3/2 and -1/2 reduce to a difference of counts at the 3:1 allocation.
    values = dict(target=target, raw=Fraction(x8, 2048) - 1, zne=Fraction(x6 - y2, 1024) - 1)
    if row["resolved"] == "True" and a > b:
        values["readout"] = Fraction(x4 - a - b, a - b)
        values["combined"] = Fraction(2 * (x3 - y1) - a - b, a - b)
    elif row["resolved"] != "False" or row["readout_v"] or row["combined_v"]:
        raise ValueError("inconsistent calibration status")
    for key, value in values.items():
        if not isclose(float(row[key + "_v"]), value, rel_tol=1e-14, abs_tol=1e-12):
            raise ValueError(f"{key} voltage differs from the count calculation")
    return {k: abs(v - target) for k, v in values.items() if k != "target"}


def _summary(records):
    # Keep all attempted executions, including unresolved calibrations.
    cx = sum(n for n, _ in records)
    pairs = [(e["readout"], e["combined"]) for _, e in records if "combined" in e]
    mae = {}
    for method in CX_BLOCKS:
        values = [e[method] for _, e in records if method in e]
        mae[method] = float(1000 * mean(values)) if values else None
    return dict(rows=len(records), unresolved=len(records) - len(pairs),
                improved=sum(c < r for r, c in pairs), worse=sum(c > r for r, c in pairs),
                ties=sum(c == r for r, c in pairs), mae_mv=mae,
                cx_executions={k: cx * n * SHOTS for k, n in CX_BLOCKS.items()})


def audit(path, repeats=20):
    """Check design, count arithmetic and gate budgets. Use the recorded resolution flags."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    seeds, owners, routes, records = {}, {}, {}, {}
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not FIELDS.issubset(fields):
            raise ValueError("missing or duplicate folding columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"line {reader.line_num} has the wrong field count")
            try:
                backend, noise = row["backend"], row["noise"]
                compiler, repeat = int(row["compile_seed"]), int(row["repeat"])
                seed, sign = int(row["sample_seed"]), int(row["polarity"])
                if (row["mode"] != "local_aer" or backend not in BACKENDS or noise not in MODELS
                        or compiler not in SEEDS or not 1 <= repeat <= repeats or sign not in (-1, 1)):
                    raise ValueError("unexpected experiment")
                trial = backend, noise, compiler, repeat
                if (trial, sign) in records:
                    raise ValueError("duplicate trial and polarity")
                if (seed < 0 or seeds.setdefault(trial, seed) != seed
                        or owners.setdefault(seed, trial) != trial):
                    raise ValueError("inconsistent or reused sample seed")
                wire, cx = int(row["measured_qubit"]), int(row["cx"])
                depth, folded = int(row["depth"]), int(row["folded_depth"])
                route = wire, cx, depth, folded
                if (not 0 <= wire < 5 or cx < 1 or int(row["folded_cx"]) != 3 * cx
                        or not 1 <= depth <= folded <= depth + 2 * cx
                        or routes.setdefault((backend, compiler, sign), route) != route):
                    raise ValueError("inconsistent route or folded circuit")
                records[trial, sign] = cx, _errors(row, sign)
            except ValueError as exc:
                raise ValueError(f"line {reader.line_num} failed with {exc}") from exc
    expected = len(BACKENDS) * len(MODELS) * len(SEEDS) * repeats * 2
    if len(records) != expected:
        raise ValueError(f"incomplete design, found {len(records)} of {expected} rows")
    return dict(mode="local_aer", rows=expected, shots=expected * 14 * SHOTS,
                by_noise={m: _summary([v for (t, _), v in records.items() if t[1] == m])
                          for m in MODELS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.path, args.repeats), indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
