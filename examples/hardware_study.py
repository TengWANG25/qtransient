"""Local, seeded device-snapshot simulations. Never contacts a Runtime service."""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qiskit.primitives import BackendSamplerV2
from qiskit.quantum_info import Statevector

from qtransient.hardware import compile_batch, decode_batch
from qtransient.measurement import prepare_hhl_readout
from qtransient.probe import voltage_probe
from validate_readout import RAMP_S, ramp_circuit

POLARITIES = (1, -1)
SEEDS = (17, 42, 97)
SHOTS = 8192


def voltage_plans():
    """One zero-history 100 us step, first at +1 A and then at -1 A."""
    plans = []
    for sign in POLARITIES:
        p = voltage_probe(ramp_circuit(sign), RAMP_S, step=1, node="b")
        plan = prepare_hhl_readout(p.matrix, p.rhs, p.component, clock_qubits=2)
        if max(abs(p.reference_v - sign * 2 / 3), abs(plan.ideal_value - p.reference_v)) > 1e-10:
            raise ArithmeticError("unexpected RC voltage or finite-clock prediction")
        plans.append(plan)
    return tuple(plans)


def model_mean(routed, simulator, noise):
    """Propagate gate noise, then apply the same one-bit assignment channel."""
    c = routed.plan.circuit.remove_final_measurements(inplace=False)
    bit = routed.measured_qubit
    p = Statevector.from_instruction(c).probabilities([bit])
    if abs(routed.plan.scale * (p[0] - p[1]) - routed.plan.ideal_value) > 1e-9:
        raise ArithmeticError("routing changed the ideal expectation")
    c.save_probabilities([bit])
    prob = simulator.run(c, shots=1).result().data()["probabilities"]
    assignment, = [e["probabilities"] for e in noise.to_dict()["errors"]
                   if e["type"] == "roerror" and tuple(e["gate_qubits"][0]) == (bit,)]
    observed = prob @ np.asarray(assignment)
    return float(routed.plan.scale * (observed[0] - observed[1]))


def study():
    """Use Aer explicitly to keep the exact and sampled noise models identical."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeLimaV2, FakeManilaV2

    plans = voltage_plans()
    for i, backend in enumerate((FakeLimaV2(), FakeManilaV2())):
        noise = NoiseModel.from_backend(backend)
        sim = AerSimulator(method="density_matrix", noise_model=noise)
        for seed in SEEDS:
            batch = compile_batch(plans, backend, seed=seed)
            sample_seed = 1000 * (i + 1) + seed
            sampler = BackendSamplerV2(backend=sim, options={"seed_simulator": sample_seed})
            job = sampler.run([r.plan.circuit for r in batch], shots=SHOTS)
            estimates = decode_batch(plans, job.result(), shots=SHOTS)
            for polarity, routed, estimate in zip(POLARITIES, batch, estimates):
                mean = model_mean(routed, sim, noise)
                if abs(estimate.value - mean) > estimate.scale * np.sqrt(2 * np.log(2e9) / SHOTS):
                    raise ArithmeticError("sample differs substantially from noise model")
                lo, hi = estimate.ci95
                yield dict(mode="local_aer", backend=backend.name,
                           snapshot=backend.properties().last_update_date.isoformat(),
                           polarity=polarity, compile_seed=seed, sample_seed=sample_seed,
                           logical_qubits=routed.logical_qubits, measured_qubit=routed.measured_qubit,
                           depth=routed.depth, two_qubit_gates=routed.two_qubit_gates,
                           shots=SHOTS, zeros=estimate.zeros, ones=SHOTS - estimate.zeros,
                           scale_v=estimate.scale, ideal_v=estimate.ideal_value, mean_v=mean,
                           estimate_v=estimate.value, lo_v=lo, hi_v=hi,
                           qiskit=version("qiskit"), aer=version("qiskit-aer"),
                           runtime=version("qiskit-ibm-runtime"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    args = parser.parse_args()
    rows = list(study())
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "hardware.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})
    print(f"Local Aer simulations only. {len(rows)} estimates, {len(rows) * SHOTS} shots.")
