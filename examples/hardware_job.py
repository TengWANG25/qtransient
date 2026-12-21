"""Opt-in IBM QPU experiment. Only 'submit' can create a billable job.

Use a private run directory. Never open someone else's QPY or job files.
See docs/hardware.md for the three commands and interrupted-run recovery.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

from qiskit import qpy
from qiskit_ibm_runtime import IBMBackend, QiskitRuntimeService, SamplerV2

from hardware_study import POLARITIES, voltage_plans
from qtransient.hardware import compile_batch, decode_batch
from qtransient.measurement import _check_register

SEED = 42
LOCAL_MODE = "local_rehearsal"


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def physical(backend, name):
    if (not isinstance(backend, IBMBackend) or backend.name != name
            or backend.is_mock or backend.configuration().simulator):
        raise ValueError("expected the named physical IBM backend")
    return backend


def live_backend(service, name):
    return physical(service.backend(name), name)


def check_shots(shots):
    if type(shots) is not int or not 1 <= shots <= 8192:
        raise ValueError("this two-circuit pilot allows 1 to 8192 shots per circuit")


def circuit_marker(tag, polarity, *, local):
    marker = dict(run_tag=tag, polarity=polarity)
    if local:
        marker["mode"] = LOCAL_MODE
    return marker


def prepare(directory, backend, shots, *, local=False):
    """Save both routed circuits for inspection. No sampler or job is created."""
    check_shots(shots)
    batch = compile_batch(voltage_plans(), backend, seed=SEED)
    run_tag = uuid4().hex
    for polarity, routed in zip(POLARITIES, batch):
        routed.plan.circuit.metadata = circuit_marker(run_tag, polarity, local=local)
    properties = backend.properties()
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "circuits.qpy"
    with path.open("xb") as f:
        qpy.dump([r.plan.circuit for r in batch], f)
    manifest = dict(
        experiment="rc-ramp-v1", run_tag=run_tag, backend=backend.name, shots_per_circuit=shots,
        snapshot=properties.last_update_date.isoformat() if properties else None, compile_seed=SEED,
        qiskit=version("qiskit"), runtime=version("qiskit-ibm-runtime"),
        qpy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        circuits=[dict(polarity=s, scale_v=r.plan.scale, ideal_v=r.plan.ideal_value,
                       logical_qubits=r.logical_qubits,
                       measured_qubit=r.measured_qubit, depth=r.depth,
                       two_qubit_gates=r.two_qubit_gates)
                  for s, r in zip(POLARITIES, batch)],
    )
    if local:
        manifest.update(mode=LOCAL_MODE, sample_seed=SEED, aer=version("qiskit-aer"))
    write_new(directory / "plan.json", manifest)
    print(json.dumps(manifest, indent=2))
    print(f"Planned {2 * shots} total shots. No job submitted.")


def load_plan(directory, *, local=False):
    plan = read(directory / "plan.json")
    if plan.get("mode") != (LOCAL_MODE if local else None):
        raise ValueError("cannot mix local rehearsal and physical job files")
    check_shots(plan["shots_per_circuit"])
    if (plan["experiment"] != "rc-ramp-v1"
            or tuple(row["polarity"] for row in plan["circuits"]) != POLARITIES
            or any(abs(row["scale_v"] - p.scale) > 1e-12 or
                   abs(row["ideal_v"] - p.ideal_value) > 1e-12
                   for row, p in zip(plan["circuits"], voltage_plans()))):
        raise ValueError("unexpected voltage experiment")
    data = (directory / "circuits.qpy").read_bytes()
    if hashlib.sha256(data).hexdigest() != plan["qpy_sha256"]:
        raise ValueError("circuit archive changed")
    return plan, data


def read_circuits(plan, data):
    """Validate run identity before a sampler can start."""
    circuits = qpy.load(BytesIO(data))
    if len(circuits) != len(POLARITIES):
        raise ValueError("expected exactly two signed readouts")
    for sign, c in zip(POLARITIES, circuits):
        _check_register(c, 1)
        if c.metadata != circuit_marker(plan["run_tag"], sign, local=plan.get("mode") == LOCAL_MODE):
            raise ValueError("circuit archive does not match the run or polarity order")
    return circuits


def save_receipt(directory, plan, job):
    """Persist the receipt before waiting for results."""
    job_id = job.job_id()
    print("Local simulation" if plan.get("mode") == LOCAL_MODE else "Submitted job",
          job_id, flush=True)
    write_new(directory / "receipt.json", {"job_id": job_id, "plan": plan})


def submit(directory, service, name, total):
    """One explicit submission. Only a physical plan is accepted."""
    plan, data = load_plan(directory)
    if plan["backend"] != name or total != 2 * plan["shots_per_circuit"]:
        raise ValueError("backend or confirmed total shot count differs from plan")
    circuits = read_circuits(plan, data)
    backend = live_backend(service, name)
    sampler = SamplerV2(mode=backend, options={
        "twirling": {"enable_gates": False, "enable_measure": False},
    })
    # Exclusive creation also blocks double submission after a network failure.
    write_new(directory / "submission.lock", plan)
    job = sampler.run(circuits, shots=plan["shots_per_circuit"])
    save_receipt(directory, plan, job)


def read_receipt(directory, *, local=False):
    plan, _ = load_plan(directory, local=local)
    receipt = read(directory / "receipt.json")
    if plan != receipt["plan"] or plan != read(directory / "submission.lock"):
        raise ValueError("receipt and plan differ")
    return receipt


def voltage_rows(plan, result):
    """Check the result against the saved run and decode one voltage per polarity."""
    for polarity, pub in zip(POLARITIES, result):
        expected = circuit_marker(plan["run_tag"], polarity, local=plan.get("mode") == LOCAL_MODE)
        if pub.metadata.get("circuit_metadata") != expected:
            raise ValueError("results belong to another run or have the wrong polarity order")
    estimates = decode_batch(voltage_plans(), result, shots=plan["shots_per_circuit"])
    return [dict(polarity=s, zeros=e.zeros, ones=e.shots - e.zeros, estimate_v=e.value,
                 ci95_v=list(e.ci95)) for s, e in zip(POLARITIES, estimates)]


def fetch(directory, service):
    """Retrieve a previous job by ID. Never submit or retry a workload."""
    receipt = read_receipt(directory)
    plan = receipt["plan"]
    job = service.job(receipt["job_id"])
    physical(job.backend(), plan["backend"])
    if job.job_id() != receipt["job_id"]:
        raise ValueError("job identity or backend mismatch")
    rows = voltage_rows(plan, job.result())
    write_new(directory / "results.json", dict(**receipt, results=rows))
    print(json.dumps(rows, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    tasks = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "submit", "fetch"):
        task = tasks.add_parser(action, allow_abbrev=False)
        task.add_argument("directory", type=Path)
        if action != "fetch":
            task.add_argument("--backend", required=True)
        if action == "prepare":
            task.add_argument("--shots", type=int, required=True)
        elif action == "submit":
            task.add_argument("--confirm-total-shots", type=int, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        check_shots(args.shots)
        prepare(args.directory, live_backend(QiskitRuntimeService(), args.backend), args.shots)
    elif args.action == "submit":
        submit(args.directory, QiskitRuntimeService(), args.backend, args.confirm_total_shots)
    else:
        fetch(args.directory, QiskitRuntimeService())


if __name__ == "__main__":
    main()
