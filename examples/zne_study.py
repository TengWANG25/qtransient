"""Local paired RC study of CX folding with and without readout calibration."""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from qiskit.primitives import BackendSamplerV2
from qiskit.quantum_info import Statevector

from hardware_study import POLARITIES, SEEDS, voltage_plans
from qtransient.calibration import calibration_pair, zero_count
from qtransient.folding import fold_cx
from qtransient.hardware import compile_batch
from qtransient.mitigation import mitigate_readout

SHOTS = 512
REPEATS = 20
# The first eight blocks are signal, the next two folded signal,
# the last four calibration (two each for 0 and 1).
METHODS = {
    "raw": tuple(range(8)),
    "readout": (0, 1, 2, 3, 10, 11, 12, 13),
    "zne": (0, 1, 2, 3, 4, 5, 8, 9),
    "combined": (0, 1, 2, 8, 10, 11, 12, 13),
}


def circuits(routed):
    """Check the ideal state and cost before adding noise. No further routing."""
    base = routed.plan.circuit
    folded = fold_cx(base)
    cx = base.count_ops()["cx"]
    if cx != routed.two_qubit_gates or folded.count_ops()["cx"] != 3 * cx:
        raise ArithmeticError("unexpected entangling gate count")
    if not Statevector.from_instruction(base.remove_final_measurements(inplace=False)).equiv(
            Statevector.from_instruction(folded.remove_final_measurements(inplace=False))):
        raise ArithmeticError("folding changed the ideal state")
    zero, one = calibration_pair(routed)
    return [base] * 8 + [folded] * 2 + [zero] * 2 + [one] * 2


def sample(sim, blocks, seed):
    """One local batch with a common shot count, indexed by sign and block."""
    pubs = []
    for sign, group in zip(POLARITIES, blocks, strict=True):
        for index, circuit in enumerate(group):
            c = circuit.copy()
            c.metadata = dict(seed=seed, sign=sign, index=index)
            pubs.append(c)
    result = BackendSamplerV2(backend=sim, options={"seed_simulator": seed}).run(
        pubs, shots=SHOTS).result()
    counts = []
    for c, pub in zip(pubs, result, strict=True):
        if c.metadata != pub.metadata.get("circuit_metadata"):
            raise ValueError("sampler returned a different circuit order")
        counts.append(zero_count(pub, shots=SHOTS))
    return np.array_split(counts, 2)


def estimates(counts):
    """Decode four 4,096-shot strategies from 14 paired 512-shot blocks."""
    if len(counts) != 14 or any(isinstance(x, (bool, np.bool_))
                                or not isinstance(x, (int, np.integer))
                                or not 0 <= x <= SHOTS for x in counts):
        raise ValueError("expected 14 valid zero counts")
    counts = [int(x) for x in counts]
    base = list(accumulate(counts[:8], initial=0))
    fold = list(accumulate(counts[8:10], initial=0))
    cal0, cal1 = sum(counts[10:12]), sum(counts[12:14])

    def raw(zeros, n):
        return 2 * zeros / (n * SHOTS) - 1

    def corrected(zeros, n):
        return mitigate_readout(zeros, n * SHOTS, zero_given_zero=cal0, zero_given_one=cal1,
                                calibration_shots=2 * SHOTS)

    # Both scales use the same calibration. No clipping or fitted target.
    readout = corrected(base[4], 4)
    combined = None
    if readout.resolved:
        combined = (3 * corrected(base[3], 3).value - corrected(fold[1], 1).value) / 2
    return dict(cal0=cal0, cal1=cal1, base3=base[3], base4=base[4], base6=base[6],
                base8=base[8], fold1=fold[1], fold2=fold[2], resolved=readout.resolved,
                raw_v=raw(base[8], 8), readout_v=readout.value,
                zne_v=(3 * raw(base[6], 6) - raw(fold[2], 2)) / 2, combined_v=combined)


def timing(sim, groups, backend, seed):
    """Measure equal-size batches for both signs. Exclude compilation and fitting."""
    methods = list(METHODS)
    batches = {m: [[g[i] for i in indices] for g in groups] for m, indices in METHODS.items()}
    for method in methods:
        sample(sim, batches[method], 50000)
    for repeat in range(8):
        start = repeat % len(methods)
        for position, method in enumerate(methods[start:] + methods[:start]):
            t0 = perf_counter_ns()
            sample(sim, batches[method], 50001 + 4 * repeat + position)
            elapsed = perf_counter_ns() - t0
            yield dict(backend=backend, compile_seed=seed, repeat=repeat + 1, order=position + 1,
                       method=method, pair_shots=8192, elapsed_ns=elapsed)


def study(repeats=REPEATS, timings=None):
    if type(repeats) is not int or not 1 <= repeats <= REPEATS:
        raise ValueError("repeats must be in 1..20")

    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeLimaV2, FakeManilaV2

    plans = voltage_plans()
    if any(abs(p.scale - 1) > 1e-12 for p in plans):
        raise ArithmeticError("RC experiment requires a unit voltage scale")
    versions = dict(qiskit=version("qiskit"), aer=version("qiskit-aer"),
                    runtime=version("qiskit-ibm-runtime"))
    for i, backend in enumerate((FakeLimaV2(), FakeManilaV2())):
        models = {"full": NoiseModel.from_backend(backend),
                  "assignment": NoiseModel.from_backend(backend, gate_error=False,
                                                        thermal_relaxation=False)}
        for j, seed in enumerate(SEEDS):
            batch = compile_batch(plans, backend, seed=seed)
            groups = [circuits(r) for r in batch]
            for k, (label, model) in enumerate(models.items()):
                sim = AerSimulator(method="density_matrix", noise_model=model, max_parallel_threads=1)
                for repeat in range(1, repeats + 1):
                    sample_seed = 30000 + ((i * len(SEEDS) + j) * 2 + k) * REPEATS + repeat
                    counts = sample(sim, groups, sample_seed)
                    for sign, r, group, data in zip(POLARITIES, batch, groups, counts, strict=True):
                        yield dict(mode="local_aer", backend=backend.name, noise=label,
                                   snapshot=backend.properties().last_update_date.isoformat(),
                                   compile_seed=seed, repeat=repeat, sample_seed=sample_seed,
                                   polarity=sign, measured_qubit=r.measured_qubit,
                                   cx=r.two_qubit_gates, folded_cx=group[8].count_ops()["cx"],
                                   depth=r.depth, folded_depth=group[8].depth(),
                                   shots_per_block=SHOTS, target_v=sign * 2 / 3,
                                   **estimates(data), **versions)
                if timings is not None and label == "full":
                    timings.extend(timing(sim, groups, backend.name, seed))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".15g") if isinstance(v, float) else v
                             for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--repeats", type=int, default=REPEATS, choices=range(1, REPEATS + 1))
    parser.add_argument("--timing", action="store_true", help="also time separate full-noise batches")
    args = parser.parse_args(argv)
    timings = [] if args.timing else None
    rows = list(study(args.repeats, timings))
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "zne.csv", rows)
    print(f"Local Aer only. {len(rows)} observations, {len(rows)*14*SHOTS:,} comparison shots.")
    if timings:
        save(args.out / "zne_timing.csv", timings)
        print(f"Separate timing sample: {len(timings)} batches plus 24 warm-up batches.")


if __name__ == "__main__":
    main()
