"""Compare calibration with an equal shot budget on two local Aer snapshots."""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from pathlib import Path

from qiskit.primitives import BackendSamplerV2

from hardware_study import POLARITIES, SEEDS, voltage_plans
from qtransient.calibration import calibration_pair, zero_count
from qtransient.hardware import compile_batch
from qtransient.mitigation import mitigate_readout

SHOTS = 1024
BLOCKS = ("cal0", "shared_a", "raw_a", "raw_b", "shared_b", "cal1")
REPEATS = 20


def comparison_circuits(batch, run_tag):
    """Six blocks per polarity. Keep each signal's original physical layout."""
    if len(batch) != len(POLARITIES):
        raise ValueError("expected both signed circuits")
    circuits = []
    for sign, routed in zip(POLARITIES, batch):
        if abs(routed.plan.ideal_value - sign * 2 / 3) > 1e-10:
            raise ValueError("wrong signed RC signal order")
        cal0, cal1 = calibration_pair(routed)
        for role in BLOCKS:
            c = {"cal0": cal0, "cal1": cal1}.get(role)
            if c is None:
                c = routed.plan.circuit.copy()
            c.metadata = dict(experiment="rc-mitigation-v1", run_tag=run_tag, polarity=sign,
                              measured_qubit=routed.measured_qubit, block=role)
            circuits.append(c)
    return circuits


def decode_comparison(markers, result):
    """Match each returned register to its planned run, sign, wire and role."""
    pubs = list(result)
    if len(markers) != len(POLARITIES) * len(BLOCKS) or len(pubs) != len(markers):
        raise ValueError("expected one result for each planned block")
    counts = {sign: {} for sign in POLARITIES}
    for index, (marker, pub) in enumerate(zip(markers, pubs)):
        sign, role = divmod(index, len(BLOCKS))
        if (marker["polarity"] != POLARITIES[sign] or marker["block"] != BLOCKS[role]
                or pub.metadata.get("circuit_metadata") != marker):
            raise ValueError("wrong run, polarity, wire or calibration order")
        counts[marker["polarity"]][marker["block"]] = zero_count(pub, shots=SHOTS)
    return counts


def estimates(counts, scale):
    """Decode all three estimators without using a reference voltage."""
    if set(counts) != set(BLOCKS) or any(
            type(k) is not int or not 0 <= k <= SHOTS for k in counts.values()):
        raise ValueError("expected six valid zero counts")
    shared = counts["shared_a"] + counts["shared_b"]
    raw = shared + counts["raw_a"] + counts["raw_b"]
    result = mitigate_readout(shared, 2 * SHOTS, zero_given_zero=counts["cal0"],
                              zero_given_one=counts["cal1"], calibration_shots=SHOTS,
                              scale=scale)
    lo, hi = result.ci95 or (None, None)
    return dict(raw_v=scale * (raw / (2 * SHOTS) - 1), shared_v=result.raw_value,
                contrast=result.contrast, resolved=result.resolved,
                corrected_v=result.value, lo_v=lo, hi_v=hi)


def study(repeats=REPEATS):
    """Sample both noise models on each fixed route without a provider account."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeLimaV2, FakeManilaV2

    if type(repeats) is not int or not 1 <= repeats <= REPEATS:
        raise ValueError(f"repeats must be between 1 and {REPEATS}")
    plans = voltage_plans()
    versions = dict(qiskit=version("qiskit"), aer=version("qiskit-aer"),
                    runtime=version("qiskit-ibm-runtime"))
    for i, backend in enumerate((FakeLimaV2(), FakeManilaV2())):
        snapshot = backend.properties().last_update_date.isoformat()
        models = {
            "full": NoiseModel.from_backend(backend),
            "assignment": NoiseModel.from_backend(backend, gate_error=False,
                                                   thermal_relaxation=False),
        }
        for j, seed in enumerate(SEEDS):
            batch = compile_batch(plans, backend, seed=seed)
            for k, (label, model) in enumerate(models.items()):
                sim = AerSimulator(method="density_matrix", noise_model=model)
                for repeat in range(1, repeats + 1):
                    # Deterministic, disjoint blocks of seeds even for shorter runs.
                    sample_seed = 10000 + ((i * len(SEEDS) + j) * 2 + k) * REPEATS + repeat
                    circuits = comparison_circuits(batch, f"local-{sample_seed}")
                    markers = [c.metadata.copy() for c in circuits]
                    sampler = BackendSamplerV2(backend=sim, options={"seed_simulator": sample_seed})
                    result = sampler.run(circuits, shots=SHOTS).result()
                    counts = decode_comparison(markers, result)
                    for sign, routed in zip(POLARITIES, batch):
                        scale = routed.plan.scale
                        yield dict(mode="local_aer", backend=backend.name, noise=label,
                                   snapshot=snapshot, compile_seed=seed, repeat=repeat,
                                   sample_seed=sample_seed, polarity=sign,
                                   measured_qubit=routed.measured_qubit, depth=routed.depth,
                                   two_qubit_gates=routed.two_qubit_gates, shots_per_block=SHOTS,
                                   **counts[sign], scale_v=scale, target_v=sign * 2 / 3,
                                   **estimates(counts[sign], scale), **versions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--repeats", type=int, default=REPEATS, choices=range(1, REPEATS + 1))
    args = parser.parse_args(argv)
    rows = list(study(args.repeats))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "mitigation.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".15g") if isinstance(v, float) else v
                             for k, v in row.items()})
    print(f"Local Aer only. {len(rows)} signed rows, {len(rows)*len(BLOCKS)*SHOTS:,} shots.")


if __name__ == "__main__":
    main()
