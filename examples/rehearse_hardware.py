"""Rehearse the two-voltage pilot locally. No IBM account or remote jobs.

Use a new directory for each run. Add --replay to check a saved rehearsal
after restarting Python, without executing another circuit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qiskit.primitives import BitArray, DataBin, SamplerPubResult
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from hardware_job import (
    LOCAL_MODE, load_plan, prepare, read, read_circuits, read_receipt,
    save_receipt, voltage_rows, write_new,
)


def simulate(directory, shots):
    """Run only the local Runtime sampler on the bundled Manila snapshot."""
    backend = FakeManilaV2()
    prepare(directory, backend, shots, local=True)
    plan, data = load_plan(directory, local=True)
    circuits = read_circuits(plan, data)
    sampler = SamplerV2(mode=backend, options={
        "twirling": {"enable_gates": False, "enable_measure": False},
        "simulator": {"seed_simulator": plan["sample_seed"]},
    })
    write_new(directory / "submission.lock", plan)
    job = sampler.run(circuits, shots=plan["shots_per_circuit"])
    save_receipt(directory, plan, job)
    result = job.result()
    # Check the original register widths, shapes and counts before serialization.
    rows = voltage_rows(plan, result)
    samples = [dict(marker=pub.metadata["circuit_metadata"],
                    bits="".join(pub.data.meas.get_bitstrings())) for pub in result]
    write_new(directory / "samples.json", dict(
        mode=LOCAL_MODE, job_id=job.job_id(), backend=job.backend().name, samples=samples,
    ))
    return rows


def replay(directory):
    """Recover voltages from a local receipt and raw bit strings, without a sampler."""
    receipt = read_receipt(directory, local=True)
    plan = receipt["plan"]
    record = read(directory / "samples.json")
    if (record["mode"] != LOCAL_MODE or record["job_id"] != receipt["job_id"]
            or record["backend"] != plan["backend"] or plan["backend"] != FakeManilaV2().name):
        raise ValueError("local job identity or backend mismatch")
    pubs = []
    for item in record["samples"]:
        bits = item["bits"]
        if (not isinstance(bits, str) or len(bits) != plan["shots_per_circuit"]
                or set(bits) - {"0", "1"}):
            raise ValueError("invalid saved one-bit samples")
        meas = BitArray.from_samples(list(bits), num_bits=1)
        pubs.append(SamplerPubResult(DataBin(meas=meas),
                                     metadata={"circuit_metadata": item["marker"]}))
    rows = voltage_rows(plan, pubs)
    return dict(mode=LOCAL_MODE, qpu_jobs=0, **receipt, results=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run/rehearsal"))
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--shots", type=int, default=4096, help="shots per circuit (default 4096)")
    task.add_argument("--replay", action="store_true", help="recover from disk with no sampler")
    args = parser.parse_args(argv)
    print("Local simulation only. No physical IBM jobs or billed execution.")
    path = args.out / "results.json"
    if args.replay:
        report = replay(args.out)
        if path.exists() and read(path) != report:
            raise ValueError("saved estimates disagree with replay")
    else:
        original = simulate(args.out, args.shots)
        report = replay(args.out)
        if report["results"] != original:
            raise ValueError("recovered estimates disagree with local Runtime")
    if not path.exists():
        write_new(path, report)
    for route, row in zip(report["plan"]["circuits"], report["results"]):
        lo, hi = row["ci95_v"]
        print(f"{row['polarity']:+d} A, {route['logical_qubits']} logical qubits, "
              f"measured qubit {route['measured_qubit']}, depth {route['depth']}, "
              f"{route['two_qubit_gates']} two-qubit gates, "
              f"{row['estimate_v']:+.6f} V, 95% interval [{lo:+.6f}, {hi:+.6f}] V")
    print(f"Verified local receipt and raw samples in {args.out}")


if __name__ == "__main__":
    main()
