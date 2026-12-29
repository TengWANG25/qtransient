"""Report how the RAW generators and DYR records map into an EMT circuit."""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .case import BUS_I, BUS_TYPE, GEN_STATUS, NONE
from .convert import to_circuit
from .dynamics import _unit, load_psse_dyr
from .psse import load_psse_raw


def _units(case, data):
    """Match exactly as in to_circuit, also accounting for the units it skips."""
    live = {int(row[BUS_I]) for row in case.bus if row[BUS_TYPE] != NONE}
    raw = [_unit(*pair) for pair in case.units()]
    counts = Counter(raw)
    enabled = {pair for pair, row in zip(raw, case.gen) if row[GEN_STATUS] > 0 and pair[0] in live}
    kinds = {**dict.fromkeys(data.machines, "machine"), **dict.fromkeys(data.inverters, "inverter"),
             **dict.fromkeys(data.sources, "source")}
    for key in sorted(set(raw) | set(kinds)):
        if counts[key] > 1:
            state = "duplicate RAW ID"
        elif key not in counts:
            state = "DYR only"
        elif key not in enabled:
            state = "offline"
        elif key not in kinds:
            state = "missing dynamics"
        else:
            state = "matched"
        yield dict(bus=key[0], ident=key[1], raw_rows=counts[key], kind=kinds.get(key), status=state)


def _start(net, buses):
    """Relative drift of the three-phase voltage magnitude at generator buses."""
    from ..emt import simulate

    dt, end = 50e-6, 0.020
    run = simulate(net, dt, end, start="steady")
    if not buses:
        raise ValueError("no generator bus to check")
    drift = {}
    for bus in sorted(buses):
        phases = np.asarray([run.v(f"{bus}{phase}") for phase in "abc"])
        magnitude = np.linalg.norm(phases, axis=0)
        if not np.isfinite(magnitude).all() or magnitude[0] == 0:
            raise ValueError(f"invalid voltage at generator bus {bus}")
        drift[bus] = float(np.max(np.abs(magnitude / magnitude[0] - 1)))
    return dict(dt_s=dt, end_s=end, samples=len(run.t), buses=len(drift),
                worst_bus=max(drift, key=drift.get), max_relative_drift=max(drift.values()))


def psse_report(raw: str | Path, dyr: str | Path, *, replace=None, leave_out=(), check_start=False) -> dict:
    """Check a RAW/DYR pair without guessing replacements or changing the input files.

    Return a JSON-ready report. Status is "blocked" on errors, "review" on
    omissions, adjustments, unmatched models or warnings, and "mapped" otherwise.
    "mapped" describes the supported import checks, not physical equivalence.
    The optional undisturbed start measures drift for 20 ms at 50 microseconds.
    The caller chooses an acceptable drift for the application.
    """
    excluded = [leave_out] if isinstance(leave_out, str) else sorted(leave_out)
    report = dict(schema=1, raw=Path(raw).name, dyr=Path(dyr).name, status="blocked",
                  leave_out=excluded, errors=[], warnings=[], units=[], records=[],
                  circuit_built=False, start=None)
    errors = report["errors"]
    case = data = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            case = load_psse_raw(raw, leave_out=excluded)
            report.update(buses=case.n_bus, generators=len(case.gen))
        except (ValueError, OSError, ArithmeticError, IndexError) as exc:
            errors.append(f"RAW: {exc}")
        try:
            data = load_psse_dyr(dyr, replace=replace)
            report.update(models=data.models, left_out=data.left_out, records=[asdict(r) for r in data.records])
        except (ValueError, OSError, ArithmeticError, IndexError) as exc:
            errors.append(f"DYR: {exc}")
        if case is not None and data is not None:
            units = report["units"] = list(_units(case, data))
            for row in units:
                if row["status"] in ("missing dynamics", "duplicate RAW ID"):
                    errors.append(f"bus {row['bus']}, ID {row['ident']!r}: {row['status']}")
            if not errors:
                try:
                    net = to_circuit(case, dynamics=data)
                    report["circuit_built"] = True
                    if check_start:
                        report["start"] = _start(net, {r["bus"] for r in units if r["status"] == "matched"})
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    stage = "start" if report["circuit_built"] else "circuit"
                    errors.append(f"{stage}: {exc}")
    report["warnings"] = [str(w.message) for w in caught]
    if not errors:
        changed = any(r.reason or r.replacement or r.adjustments for r in data.records)
        unused = any(row["kind"] and row["status"] != "matched" for row in units)
        report["status"] = "review" if excluded or changed or unused or caught else "mapped"
    return report
