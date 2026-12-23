"""Recompute signed RC errors from a local mitigation CSV using only Python's standard library."""

import argparse
import csv
from fractions import Fraction
import json
from math import isclose
from statistics import mean

BACKENDS = ("fake_lima", "fake_manila")
MODELS = ("assignment", "full")
BLOCKS = ("shared_a", "shared_b", "raw_a", "raw_b", "cal0", "cal1")
SHOTS = 1024
FIELDS = set(BLOCKS) | set("""
    mode backend noise compile_seed repeat sample_seed polarity measured_qubit shots_per_block
    scale_v target_v raw_v shared_v corrected_v lo_v hi_v contrast resolved
""".split())


def _check(row, **values):
    for field, expected in values.items():
        if not isclose(float(row[field]), expected, rel_tol=1e-14, abs_tol=1e-12):
            raise ValueError(f"{field} disagrees with the counts or experiment")


def _errors(row, sign):
    """Use exact rational errors so that ties do not depend on CSV rounding."""
    a, b, c, d, zero, one = counts = [int(row[name]) for name in BLOCKS]
    if int(row["shots_per_block"]) != SHOTS or not all(0 <= n <= SHOTS for n in counts):
        raise ValueError("invalid block size or zero count")
    target = Fraction(2 * sign, 3)
    shared = Fraction(a + b, SHOTS) - 1
    raw = Fraction(a + b + c + d, 2 * SHOTS) - 1
    _check(row, scale_v=1, target_v=target, raw_v=raw, shared_v=shared,
           contrast=(zero - one) / SHOTS)
    errors = abs(raw - target), abs(shared - target)
    if row["resolved"] == "False":
        if row["corrected_v"] or row["lo_v"] or row["hi_v"]:
            raise ValueError("unresolved calibration has an estimate or interval")
        return errors + (None, None)
    if row["resolved"] != "True" or zero <= one:
        raise ValueError("invalid calibration resolution or contrast")
    # Invert the assignment map on the shared signal only. Keep out-of-range results.
    corrected = Fraction(a + b - zero - one, zero - one)
    _check(row, corrected_v=corrected)
    covered = None
    if row["lo_v"] or row["hi_v"]:
        lo, hi = float(row["lo_v"]), float(row["hi_v"])
        if not -1 <= lo <= hi <= 1 or (abs(corrected) <= 1 and
                                       not lo - 1e-12 <= corrected <= hi + 1e-12):
            raise ValueError("inconsistent corrected interval")
        covered = lo <= target <= hi
    elif abs(corrected) <= 1:
        raise ValueError("missing interval for an in-range estimate")
    return errors + (abs(corrected - target), covered)


def _summary(errors):
    pairs = [(raw, fixed) for raw, _, fixed, _ in errors if fixed is not None]
    return dict(rows=len(errors),
                raw_mae_v=float(mean(row[0] for row in errors)),
                shared_mae_v=float(mean(row[1] for row in errors)),
                paired_raw_mae_v=float(mean(r for r, _ in pairs)) if pairs else None,
                corrected_mae_v=float(mean(f for _, f in pairs)) if pairs else None,
                improved=sum(f < r for r, f in pairs),
                worse=sum(f > r for r, f in pairs),
                ties=sum(f == r for r, f in pairs),
                unresolved=len(errors) - len(pairs),
                empty_intervals=sum(f is not None and hit is None for _, _, f, hit in errors),
                target_in_interval=sum(hit is True for *_, hit in errors))


def audit(path, repeats=20):
    """Check the complete design and point estimates. Intervals receive sanity checks only."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    records, seeds, owners, wires = {}, {}, {}, {}
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not FIELDS.issubset(fields):
            raise ValueError("missing or duplicate mitigation columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"line {reader.line_num} has the wrong field count")
            try:
                backend, noise = row["backend"], row["noise"]
                compiler, repeat = int(row["compile_seed"]), int(row["repeat"])
                seed, sign = int(row["sample_seed"]), int(row["polarity"])
                if (row["mode"] != "local_aer" or backend not in BACKENDS or noise not in MODELS
                        or compiler not in (17, 42, 97) or not 1 <= repeat <= repeats
                        or sign not in (-1, 1) or not 0 <= int(row["measured_qubit"]) <= 4):
                    raise ValueError("unexpected experiment or route")
                wire = int(row["measured_qubit"])
                if wires.setdefault((backend, compiler, sign), wire) != wire:
                    raise ValueError("measured wire changed on a fixed route")
                trial = backend, noise, compiler, repeat
                if (seed < 0 or seeds.setdefault(trial, seed) != seed
                        or owners.setdefault(seed, trial) != trial):
                    raise ValueError("inconsistent or reused sample seed")
                if (trial, sign) in records:
                    raise ValueError("duplicate trial and polarity")
                records[trial, sign] = _errors(row, sign)
            except ValueError as exc:
                raise ValueError(f"line {reader.line_num} failed with {exc}") from exc
    rows = len(records)
    expected = len(BACKENDS) * len(MODELS) * 3 * repeats * 2
    if rows != expected:
        raise ValueError(f"incomplete design, found {rows} of {expected} rows")

    def summaries(backends):
        return {model: _summary([v for ((b, m, _, _), _), v in records.items()
                                 if b in backends and m == model]) for model in MODELS}

    return dict(mode="local_aer", rows=rows, shots=rows * 6 * SHOTS,
                raw_shots=rows * 4 * SHOTS, mitigated_shots=rows * 4 * SHOTS,
                shared_shots=rows * 2 * SHOTS, by_noise=summaries(BACKENDS),
                by_backend={b: summaries([b]) for b in BACKENDS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.path, args.repeats), indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
