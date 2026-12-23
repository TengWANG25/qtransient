"""Expand trusted RC pilot routes into a separate paired study, entirely offline.

The only execution option uses the local Manila simulator. No submit command.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from importlib.metadata import version
from math import isclose
from pathlib import Path
from uuid import uuid4

from qiskit import qpy

from hardware_job import LOCAL_MODE, load_plan, read, read_circuits, write_new
from hardware_study import POLARITIES, voltage_plans
from mitigation_study import SHOTS, comparison_circuits, decode_comparison, estimates
from qtransient.hardware import RoutedReadout


def expand(source, out, *, rehearse=False):
    """Use only the planned circuits. Do not reuse the old pilot's samples."""
    local = read(source / "plan.json").get("mode") == LOCAL_MODE
    if rehearse and not local:
        raise ValueError("only a local rehearsal can be simulated here")
    plan, data = load_plan(source, local=local)
    circuits = read_circuits(plan, data)
    batch = []
    for c, row, expected in zip(circuits, plan["circuits"], voltage_plans()):
        gates = sum(len(op.qubits) == 2 and op.operation.name != "barrier" for op in c.data)
        if (row["depth"] != c.depth() or row["two_qubit_gates"] != gates
                or row["logical_qubits"] != expected.circuit.num_qubits
                or not isclose(row["scale_v"], expected.scale, rel_tol=0, abs_tol=1e-12)
                or not isclose(row["ideal_v"], expected.ideal_value, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("pilot route or voltage metadata changed")
        batch.append(RoutedReadout(replace(expected, circuit=c), row["logical_qubits"],
                                   row["measured_qubit"], c.depth(), gates))
    if rehearse:
        from qiskit_ibm_runtime.fake_provider import FakeManilaV2

        backend = FakeManilaV2()
        if (plan["backend"] != backend.name
                or plan["snapshot"] != backend.properties().last_update_date.isoformat()
                or any(c.num_qubits != backend.num_qubits for c in circuits)):
            raise ValueError("expected the matching local Manila snapshot")
    blocks = comparison_circuits(batch, uuid4().hex)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "comparison.qpy"
    with path.open("xb") as stream:
        qpy.dump(blocks, stream)
    markers = [c.metadata.copy() for c in blocks]
    review = dict(source="local_rehearsal" if local else "provider_plan_unverified",
                  backend=plan["backend"], snapshot=plan["snapshot"],
                  source_qpy_sha256=plan["qpy_sha256"],
                  qpy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  shots_per_block=SHOTS, total_shots=len(blocks) * SHOTS,
                  blocks=markers, physical_execution_verified=False)
    write_new(out / "comparison.json", review)
    if rehearse:
        from qiskit.primitives import BackendSamplerV2
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel

        with path.open("rb") as stream:
            restored = qpy.load(stream)
        # Batch all blocks together. The local Runtime wrapper can restart the
        # same seed per publication, duplicating the four signal samples.
        sim = AerSimulator(method="density_matrix", noise_model=NoiseModel.from_backend(backend))
        sampler = BackendSamplerV2(backend=sim, options={"seed_simulator": 42})
        result = sampler.run(restored, shots=SHOTS).result()
        counts = decode_comparison(markers, result)
        rows = [dict(polarity=s, **counts[s], **estimates(counts[s], r.plan.scale))
                for s, r in zip(POLARITIES, batch)]
        write_new(out / "simulated.json", dict(mode=LOCAL_MODE, sample_seed=42,
                                               qpu_jobs=0, results=rows,
                                               qiskit=version("qiskit"), aer=version("qiskit-aer"),
                                               runtime=version("qiskit-ibm-runtime")))
    return review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path, help="trusted pilot directory")
    parser.add_argument("--out", type=Path, required=True, help="new private directory")
    parser.add_argument("--rehearse", action="store_true", help="local Manila pilot files only")
    args = parser.parse_args(argv)
    review = expand(args.source, args.out, rehearse=args.rehearse)
    print(json.dumps(dict(source=review["source"], blocks=len(review["blocks"]),
                          total_shots=review["total_shots"], simulated=args.rehearse,
                          qpu_jobs=0)))


if __name__ == "__main__":
    main()
