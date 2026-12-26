"""Run the local replication protocol in docs/replication.md, without reading saved results."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from math import log, sqrt
from pathlib import Path
import re
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from qiskit.quantum_info import Statevector

import qtransient as qt
from qtransient.measurement import prepare_hhl_readout


def checked(errors, limits, **observations):
    """Each error is nonnegative and must be strictly below its upper limit."""
    if errors.keys() != limits.keys():
        raise ValueError("missing result or limit")
    failed = [key for key, value in errors.items() if not 0 <= value < limits[key]]
    return dict(status="fail" if failed else "pass", failed=failed, errors=errors,
                limits=limits, observations=observations)


def line_reference(dt, steps):
    """Trapezoidal state update for [i_L1, v_C1, i_L2, v_C2], without nodal stamps."""
    mass = np.diag([5e-3, 20e-6, 5e-3, 20e-6])
    dynamics = np.array([[-1, -1, 0, 0], [1, 0, -1, 0],
                         [0, 1, -2, -1], [0, 0, 1, -1 / 50]])
    left, right = mass - dt / 2 * dynamics, mass + dt / 2 * dynamics
    source = np.cos(2 * np.pi * 60 * dt * np.arange(steps + 1))
    source[0] = 0.0
    state = np.zeros((steps + 1, 4))
    for k in range(1, steps + 1):
        rhs = right @ state[k - 1]
        rhs[0] += dt / 2 * (source[k - 1] + source[k])
        state[k] = np.linalg.solve(left, rhs)
    return state[:, 3]


def history():
    line = qt.Circuit("two-section line")
    line.add_voltage_source("Vs", "src", "0", qt.sine(1, 60, phase_deg=90))
    line.add_resistor("Rs", "src", "n1", 1)
    line.add_inductor("L1", "n1", "n2", 5e-3)
    line.add_capacitor("C1", "n2", "0", 20e-6)
    line.add_resistor("R2", "n2", "n3", 2)
    line.add_inductor("L2", "n3", "n4", 5e-3)
    line.add_capacitor("C2", "n4", "0", 20e-6)
    line.add_resistor("Rload", "n4", "0", 50)
    dt, steps = 20e-6, 1000
    run = qt.compare_histories(line, dt, dt * steps, qt.HHLSolver(7), "n4")
    expected = line_reference(dt, steps)
    lu = run.reference.v("n4")
    if (lu.shape != expected.shape or run.isolated_v.shape != expected.shape
            or run.feedback.v("n4").shape != expected.shape):
        raise ValueError("time grid mismatch")
    isolated = run.max_isolated_error_v
    feedback = run.max_feedback_error_v
    # Rounded targets from the unrefined line row in benchmarks/emt_accuracy.csv.
    return checked(
        dict(lu_vs_state_v=float(np.max(abs(lu - expected))),
             isolated_delta_v=abs(isolated - 0.000493830609),
             feedback_delta_v=abs(feedback - 0.103102905836)),
        dict(lu_vs_state_v=1e-10, isolated_delta_v=1e-8, feedback_delta_v=1e-8),
        steps=steps, dt_s=dt, clock_qubits=7, isolated_v=isolated, feedback_v=feedback,
    )


def voltage(sign):
    """Check the actual measured wire against the closed-form signed voltage."""
    target = sign * 2 / 3
    plan = prepare_hhl_readout([[2, -1], [-1, 2]], [0, sign], 1, clock_qubits=2)
    circuit = plan.circuit
    measure, = [op for op in circuit.data if op.operation.name == "measure"]
    bit = circuit.find_bit(measure.qubits[0]).index
    state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    mean = float(plan.scale * (2 * state.probabilities([bit])[0] - 1))
    shots, seed = 8192, 42 + sign
    sample = plan.run(shots=shots, seed=seed)
    low, high = sample.ci95
    if (sample.shots != shots or not 0 <= sample.zeros <= shots
            or not low <= sample.value <= high):
        raise ValueError("inconsistent shot metadata")
    return checked(
        dict(ideal_v=abs(mean - target), sampled_v=abs(sample.value - target),
             decoded_v=abs(sample.value - (2 * sample.zeros / shots - 1))),
        dict(ideal_v=1e-10, sampled_v=sqrt(2 * log(2e9) / shots), decoded_v=1e-10),
        target_v=target, circuit_mean_v=mean, shots=shots, seed=seed,
        zeros=sample.zeros, ones=shots - sample.zeros, estimate_v=sample.value,
        ci95_v=[low, high],
    )


def power_flow(ac):
    from pypower import api as pp
    from pypower.idx_bus import BUS_I, VA, VM
    from pypower_dc import rundcpf

    case = qt.powerflow.from_ppc(pp.case118(), "case118")
    hhl = qt.SignedHHLSolver(12, refine_iters=4)
    solver = qt.SchurSolver(qt.DilationSolver(hhl) if ac else hhl, size=8)
    solve = qt.powerflow.newton_power_flow if ac else qt.powerflow.dc_power_flow
    run = solve(case, solver=solver, tol=1e-8)
    options = pp.ppoption(VERBOSE=0, OUT_ALL=0, PF_ALG=1, PF_TOL=1e-10, ENFORCE_Q_LIMS=False)
    ref, ok = (pp.runpf if ac else rundcpf)(pp.case118(), options)
    if not ok or not run.converged or not np.array_equal(run.bus, ref["bus"][:, BUS_I]):
        raise ArithmeticError("failed convergence or bus order mismatch")
    if (len(run.bus) != 118 or run.solver["retained_size"] != 8
            or not run.solver["quantum_calls"] >= run.iterations > 0):
        raise ValueError("expected a hybrid 118-bus solve")
    angles = run.va - ref["bus"][:, VA]
    angles = np.where(abs(angles) > 180.0, (angles + 180.0) % 360.0 - 180.0, angles)
    errors = dict(angle_deg=float(np.max(abs(angles))), mismatch_pu=float(run.mismatch[-1]))
    limits = dict(angle_deg=1e-6, mismatch_pu=1e-8)
    if ac:
        errors["magnitude_pu"] = float(np.max(abs(run.vm - ref["bus"][:, VM])))
        limits["magnitude_pu"] = 1e-8
    return checked(errors, limits, case="case118", retained_size=run.solver["retained_size"],
                   clock_qubits=12, logical_calls=run.solver["quantum_calls"])


def spice(required):
    """Use the adjacent driver only when both it and the ngspice console are available."""
    driver = Path(__file__).with_name("validate_readout.py")
    exe = shutil.which("ngspice_con" if sys.platform == "win32" else "ngspice")
    if not exe or not driver.is_file():
        return dict(status="fail" if required else "skip",
                    reason="missing_console" if not exe else "missing_driver")
    validate = runpy.run_path(str(driver))["validate"]
    with TemporaryDirectory() as directory:
        rows = list(validate(exe, Path(directory)))
    if len(rows) != 16:
        raise ValueError("incomplete ngspice comparison")
    error = max(r["ngspice_vs_exact_v"] for r in rows)
    return checked(dict(endpoint_v=error), dict(endpoint_v=1e-7),
                   comparisons=len(rows), ngspice=rows[0]["ngspice_version"])


def public_version(name):
    """Exclude local build labels from the shareable report."""
    try:
        value = qt.__version__ if name == "qtransient" else version(name)
    except PackageNotFoundError:
        return None
    public = value.partition("+")[0]
    return public if re.fullmatch(r"\d+(\.\d+)*((a|b|rc|\.post|\.dev)\d+)*", public) else "custom"


def run_check(operation):
    # Do not copy exception messages, external logs or local paths into the report.
    try:
        result = operation()
        json.dumps(result, allow_nan=False)
        return result
    except ImportError:
        return dict(status="fail", reason="dependency_import_failed")
    except Exception:
        return dict(status="fail", reason="calculation_failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run/replication"))
    parser.add_argument("--require-ngspice", action="store_true",
                        help="fail if the external console or validate_readout.py is missing")
    args = parser.parse_args(argv)
    tasks = dict(line_history=history, voltage_positive=lambda: voltage(1),
                 voltage_negative=lambda: voltage(-1), case118_dc=lambda: power_flow(False),
                 case118_ac=lambda: power_flow(True), ngspice=lambda: spice(args.require_ngspice))
    checks = {name: run_check(operation) for name, operation in tasks.items()}
    states = {row["status"] for row in checks.values()}
    status = "fail" if "fail" in states else "pass_with_skips" if "skip" in states else "pass"
    versions = {name: public_version(name) for name in
                ("qtransient", "numpy", "scipy", "qiskit", "pypower")}
    versions["python"] = ".".join(map(str, sys.version_info[:3]))
    report = dict(schema_version=1, mode="local_simulation", status=status,
                  versions=versions, require_ngspice=args.require_ngspice, checks=checks)
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "report.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
    for name, row in checks.items():
        detail = row.get("reason", ", ".join(row.get("failed", [])))
        print(f"{row['status'].upper()} {name} {detail}".rstrip())
    print("Overall", status, "in report.json")
    return int(status == "fail")


if __name__ == "__main__":
    raise SystemExit(main())
