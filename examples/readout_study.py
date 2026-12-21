"""Measure two RC voltages with a finite HHL clock and explicit noise channels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector

import qtransient as qt
from qtransient.measurement import prepare_hhl_readout
from qtransient.noise import aer_sampler
from qtransient.probe import voltage_probe


DT = 100e-6
FLIP = 0.02
U_ERROR = 0.001
CX_ERROR = 0.01
SHOTS = (256, 4096, 65536)


def network():
    """Reverse a 1 A current after the second step."""
    c = qt.Circuit("RC pair")
    c.add_resistor("link", "a", "b", 1.0)
    for node in ("a", "b"):
        c.add_resistor("R" + node, node, "0", 2.0)
        c.add_capacitor("C" + node, node, "0", 25e-6)
    c.add_current_source("I", "b", "0", lambda t: 1.0 if t < 2.5 * DT else -1.0)
    return c


def channel_mean(plan):
    """Propagate the compiled gates and channels without drawing any shots."""
    from qiskit_aer.noise import depolarizing_error

    errors = {"u": depolarizing_error(U_ERROR, 1).to_quantumchannel(),
              "cx": depolarizing_error(CX_ERROR, 2).to_quantumchannel()}
    circuit = plan.circuit
    rho = DensityMatrix.from_int(0, 2 ** circuit.num_qubits)
    for inst in circuit.data:
        bits = [circuit.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "measure":
            p0 = float(rho.probabilities(bits)[0])
            return plan.scale * (2 * p0 - 1) * (1 - 2 * FLIP)
        rho = rho.evolve(inst.operation, qargs=bits)
        rho = rho.evolve(errors[inst.operation.name], qargs=bits)
    raise RuntimeError("missing final measurement")


def study(include_aer=False):
    """Use paired samples for ideal/flip rows and independent seeds across budgets."""
    for step in (1, 4):
        probe = voltage_probe(network(), DT, step, "b")
        for m in (2, 3):
            plan = prepare_hhl_readout(probe.matrix, probe.rhs, probe.component,
                                       clock_qubits=m)
            c = plan.circuit.remove_final_measurements(inplace=False)
            p0 = Statevector.from_instruction(c).probabilities([c.num_qubits - 1])[0]
            if abs(plan.scale * (2 * p0 - 1) - plan.ideal_value) > 1e-9:
                raise ArithmeticError("ideal circuit disagrees with the analytic HHL profile")
            if m == 2 and abs(plan.ideal_value - probe.reference_v) > 1e-10:
                raise ArithmeticError("on-grid HHL disagrees with sparse LU")

            for mode in (["ideal", "flips", "aer"] if include_aer else ["ideal", "flips"]):
                flip = 0.0 if mode == "ideal" else FLIP
                target = plan
                mean = plan.ideal_value * (1 - 2 * flip)
                if mode == "aer":
                    _, pm = aer_sampler(seed=17)
                    target = plan.compile(pm)
                    mean = channel_mean(target)
                for i, shots in enumerate(SHOTS):
                    seed = 100 * step + 10 * m + i
                    if mode == "aer":
                        sampler, _ = aer_sampler(one_qubit_error=U_ERROR, two_qubit_error=CX_ERROR,
                                                 readout_error=flip, seed=seed)
                        result = target.run(shots=shots, sampler=sampler)
                    else:
                        result = target.run(shots=shots, readout_error=flip, seed=seed)
                    # Hoeffding bound for a two-valued signal, with a 1e-9 tail per run.
                    tolerance = plan.scale * np.sqrt(2 * np.log(2e9) / shots)
                    if abs(result.value - mean) > tolerance:
                        raise ArithmeticError("sample differs substantially from the channel mean")
                    lo, hi = result.ci95
                    yield dict(step=step, time_s=probe.time_s, clock_qubits=m, channel=mode,
                               qubits=c.num_qubits, shots=shots, seed=seed, zeros=result.zeros,
                               readout_error=flip, u_error=U_ERROR if mode == "aer" else 0.0,
                               cx_error=CX_ERROR if mode == "aer" else 0.0,
                               scale_v=plan.scale, lu_v=probe.reference_v, ideal_v=plan.ideal_value,
                               mean_v=mean, estimate_v=result.value, lo_v=lo, hi_v=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark-run"))
    parser.add_argument("--aer", action="store_true", help="include optional gate noise")
    args = parser.parse_args()
    rows = list(study(args.aer))
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "readout.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})
    print(f"Checked {len(rows)} signed voltage estimates. Saved {path}")


if __name__ == "__main__":
    main()
