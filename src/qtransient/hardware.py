"""Compile signed voltage batches and decode ordered V2 sampler results.

Importing this module, compiling and decoding never submit jobs. Backend
metadata and transpilation can require network access for remote targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ._optional import require_qiskit

require_qiskit("qtransient.hardware")
from qiskit.transpiler import generate_preset_pass_manager

from .measurement import HHLReadout, SignedEstimate, _integer, _check_register


@dataclass(frozen=True)
class RoutedReadout:
    """One compiled plan and the physical resources used by its circuit."""

    plan: HHLReadout
    logical_qubits: int
    measured_qubit: int
    depth: int
    two_qubit_gates: int


def compile_batch(plans: Iterable[HHLReadout], backend, *, seed: int = 42
                  ) -> tuple[RoutedReadout, ...]:
    """Route each circuit with the same seed. Preserve input and publication order."""
    seed = _integer("seed", seed, 0)
    plans = tuple(plans)
    if not plans:
        raise ValueError("at least one readout is required")
    if any(p.circuit.num_qubits > backend.num_qubits for p in plans):
        raise ValueError("backend has too few qubits")
    manager = generate_preset_pass_manager(optimization_level=2, backend=backend,
                                           seed_transpiler=seed)
    routed = []
    for original in plans:
        plan = original.compile(manager)
        c = plan.circuit
        measurement = next(op for op in c.data if op.operation.name == "measure")
        index = c.find_bit(measurement.qubits[0]).index
        count = sum(len(op.qubits) == 2 and op.operation.name != "barrier" for op in c.data)
        routed.append(RoutedReadout(plan, original.circuit.num_qubits, index, c.depth(), count))
    return tuple(routed)


def decode_batch(plans: Iterable[HHLReadout], result, *, shots: int
                 ) -> tuple[SignedEstimate, ...]:
    """Decode one non-parameterized publication per plan, in submission order.

    V2 registers must contain exactly the requested shots. Each plan carries
    its own scale, so callers must associate the correct job with these plans.
    """
    shots = _integer("shots", shots, 1)
    plans, pubs = tuple(plans), tuple(result)
    if not plans or len(plans) != len(pubs):
        raise ValueError("expected one sampler result per readout")
    estimates = []
    for plan, pub in zip(plans, pubs):
        _check_register(plan.circuit, 1)
        bits = getattr(pub.data, "meas", None)
        if (bits is None or bits.num_bits != 1 or bits.num_shots != shots
                or bits.shape != ()):
            raise ValueError("expected a scalar one-bit meas register with the requested shots")
        counts = bits.get_int_counts()
        if any(_integer("outcome", key, 0) > 1 for key in counts):
            raise ValueError("invalid one-bit outcome")
        estimate = plan.from_counts(counts.get(0, 0), counts.get(1, 0))
        if estimate.shots != shots:
            raise ValueError("count total differs from requested shots")
        estimates.append(estimate)
    return tuple(estimates)
