"""Inspect your own saved RC pilot files offline. No account, sampler or file writes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from qiskit.exceptions import QiskitError

from hardware_job import LOCAL_MODE, load_plan, read, read_circuits, read_receipt
from hardware_study import POLARITIES, voltage_plans
from rehearse_hardware import replay


def _routes(plan, data, readouts):
    """Check what the archived circuits measure against the recorded routes."""
    circuits = read_circuits(plan, data)
    routes = []
    for route, circuit, readout in zip(plan["circuits"], circuits, readouts, strict=True):
        measure, = [op for op in circuit.data if op.operation.name == "measure"]
        actual = dict(
            logical_qubits=readout.circuit.num_qubits,
            measured_qubit=circuit.find_bit(measure.qubits[0]).index,
            depth=circuit.depth(),
            two_qubit_gates=sum(len(op.qubits) == 2 and op.operation.name != "barrier"
                                for op in circuit.data),
        )
        if any(type(route[key]) is not int or route[key] != value for key, value in actual.items()):
            raise ValueError("route differs from the saved circuit")
        if (type(route["polarity"]) is not int or any(
                type(route[k]) not in (int, float) or not math.isfinite(route[k])
                for k in ("scale_v", "ideal_v"))):
            raise ValueError("invalid voltage metadata")
        routes.append(dict(polarity=route["polarity"], scale_v=route["scale_v"],
                           ideal_v=route["ideal_v"], **actual))
    return routes


def _compare(row, readout, route, shots):
    """Decode every count, including results with an unexpected sign."""
    estimate = readout.from_counts(row["zeros"], row["ones"])
    if (estimate.shots != shots or type(row["polarity"]) is not int
            or row["polarity"] != route["polarity"]):
        raise ValueError("incorrect shot total or polarity order")
    lo, hi = estimate.ci95
    values = [row["estimate_v"], *row["ci95_v"]]
    if any(type(value) not in (int, float)
           or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)
           for value, expected in zip(values, (estimate.value, lo, hi), strict=True)):
        raise ValueError("estimate or interval differs from the counts")
    sign = route["polarity"]
    target = sign * 2 / 3
    route.update(zeros=estimate.zeros, ones=shots - estimate.zeros,
                 estimate_v=estimate.value, ci95_v=[lo, hi], target_v=target,
                 error_v=estimate.value - target, correct_sign=sign * estimate.value > 0,
                 interval_supports_sign=lo > 0 if sign > 0 else hi < 0,
                 interval_contains_target=lo <= target <= hi)


def assess(directory, shot_limit=None):
    """Summarize a plan or saved results without contacting the provider."""
    if shot_limit is not None and (type(shot_limit) is not int or shot_limit < 0):
        raise ValueError("shot limit must be a nonnegative integer")
    header = read(directory / "plan.json")
    if not isinstance(header, dict):
        raise ValueError("expected a pilot plan object")
    local = "mode" in header
    plan, data = load_plan(directory, local=local)
    samples = (directory / "samples.json").exists()
    if any(not isinstance(plan[k], str) or not plan[k].strip() for k in ("backend", "run_tag")):
        raise ValueError("missing backend or run identity")
    if not local and (samples or "sample_seed" in plan or "aer" in plan
                      or plan["backend"].lower().startswith(("fake", "aer"))):
        raise ValueError("unexpected simulator data in provider files")
    readouts = voltage_plans()
    routes = _routes(plan, data, readouts)
    shots = plan["shots_per_circuit"]
    total = len(POLARITIES) * shots
    report = dict(source=LOCAL_MODE if local else "provider_files_unverified",
                  physical_execution_verified=False, backend=plan["backend"],
                  unverified=["account_access", "physical_backend", "approved_time_and_cost",
                              "provider_execution_and_calibration_records"],
                  shots_per_circuit=shots, total_shots_planned=total, shot_limit=shot_limit,
                  within_shot_limit=None if shot_limit is None else total <= shot_limit,
                  circuits=routes)
    lock = directory / "submission.lock"
    saved = directory / "results.json"
    if not (directory / "receipt.json").exists():
        if samples or saved.exists():
            raise ValueError("missing receipt for saved data")
        if not lock.exists():
            return dict(report, stage="plan_only")
        if read(lock) != plan:
            raise ValueError("lock and plan differ")
        return dict(report, stage="lock_without_receipt")

    receipt = read_receipt(directory, local=local)
    if not isinstance(receipt["job_id"], str) or not receipt["job_id"].strip():
        raise ValueError("missing job identity")
    if not samples and not saved.exists():
        return dict(report, stage="receipt_without_results")
    if local:
        decoded = replay(directory)
        if saved.exists() and read(saved) != decoded:
            raise ValueError("saved results disagree with raw sample replay")
    else:
        decoded = read(saved)
        if ("mode" in decoded or "qpu_jobs" in decoded or decoded["plan"] != plan
                or decoded["job_id"] != receipt["job_id"]):
            raise ValueError("results disagree with provider receipt")
    for row, readout, route in zip(decoded["results"], readouts, routes, strict=True):
        _compare(row, readout, route, shots)
    return dict(report, stage="results_checked" if saved.exists() else "samples_replayed",
                evidence="raw_bits" if local else "aggregate_counts")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shot-limit", type=int, help="compare the combined planned shots with this limit")
    args = parser.parse_args(argv)
    try:
        report = assess(args.directory, args.shot_limit)
    except (OSError, ValueError, TypeError, KeyError, QiskitError) as exc:
        parser.error(f"invalid or incomplete pilot files: {exc}")
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["within_shot_limit"] is False)


if __name__ == "__main__":
    raise SystemExit(main())
