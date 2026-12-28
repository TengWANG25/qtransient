"""One-bit assignment calibration for an already routed voltage circuit."""

from __future__ import annotations

from ._optional import require_qiskit

require_qiskit("qtransient.calibration")
from qiskit import ClassicalRegister, QuantumCircuit

from .hardware import RoutedReadout
from .measurement import HHLReadout, _check_register, _integer


def calibration_pair(routed: RoutedReadout) -> tuple[QuantumCircuit, QuantumCircuit]:
    """Prepare 0 and 1 on the measured physical wire, in that order.

    Both circuits use the routed width. They require native measurement
    and X on this wire. Do not re-route them. Errors in preparing the
    reference states can also affect the calibration.
    """
    if (not isinstance(routed, RoutedReadout) or not isinstance(routed.plan, HHLReadout)
            or not isinstance(routed.plan.circuit, QuantumCircuit)):
        raise ValueError("expected a routed voltage circuit")
    circuit = routed.plan.circuit
    _check_register(circuit, 1)
    wire = _integer("measured_qubit", routed.measured_qubit, 0)
    measurement = next(op for op in circuit.data if op.operation.name == "measure")
    if circuit.num_clbits != 1 or circuit.find_bit(measurement.qubits[0]).index != wire:
        raise ValueError("measured wire or bit differs from the routed readout")

    def reference(state):
        c = QuantumCircuit(circuit.num_qubits, name=f"cal_{state}")
        c.add_register(ClassicalRegister(1, "meas"))
        if state:
            c.x(wire)
        c.measure(wire, 0)
        return c

    return reference(0), reference(1)


def zero_count(pub, *, shots: int) -> int:
    """Validate one scalar V2 sampler publication and return its zero count."""
    shots = _integer("shots", shots, 1)
    data = getattr(pub, "data", None)
    bits = getattr(data, "meas", None)
    if (bits is None or getattr(data, "shape", ()) != () or getattr(bits, "shape", None) != ()
            or (hasattr(data, "keys") and tuple(data.keys()) != ("meas",))
            or _integer("width", getattr(bits, "num_bits", None), 1) != 1
            or _integer("returned shots", getattr(bits, "num_shots", None), 1) != shots
            or not callable(getattr(bits, "get_int_counts", None))):
        raise ValueError("expected one scalar one-bit meas register with the requested shots")
    counts = bits.get_int_counts()
    if not isinstance(counts, dict) or any(_integer("outcome", key, 0) > 1 for key in counts):
        raise ValueError("invalid one-bit counts")
    zeros = _integer("zeros", counts.get(0, 0), 0)
    ones = _integer("ones", counts.get(1, 0), 0)
    if zeros + ones != shots:
        raise ValueError("count total differs from requested shots")
    return zeros
