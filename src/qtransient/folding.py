"""Local CX folding on a circuit that has already been routed."""

from __future__ import annotations

from ._optional import require_qiskit

require_qiskit("qtransient.folding")
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, ControlFlowOp
from qiskit.circuit.library import CXGate

from .measurement import _integer


def fold_cx(circuit: QuantumCircuit, factor: int = 3) -> QuantumCircuit:
    """Return a copy with every native CX replaced by an odd number of copies.

    The control and target stay on the same physical wires. Each extra pair
    acts as the identity in the ideal circuit. The factor scales the CX count
    only. Avoid optimizing the result, which can cancel the added pairs.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise ValueError("expected a QuantumCircuit")
    factor = _integer("factor", factor, 1)
    if factor % 2 == 0:
        raise ValueError("factor must be odd")

    folded = circuit.copy_empty_like()
    found = False
    for instruction in circuit.data:
        op = instruction.operation
        if isinstance(op, ControlFlowOp):
            raise ValueError("CX folding requires a straight-line circuit")
        if (isinstance(op, CXGate) and op.base_class is CXGate
                and op.name == "cx" and op.ctrl_state == 1):
            found = True
            for _ in range(factor):
                folded.append(instruction)
        elif op.name == "cx" or (len(instruction.qubits) > 1 and not isinstance(op, Barrier)):
            raise ValueError(f"expected standard CX as the only multi-qubit gate, got {op.name}")
        else:
            folded.append(instruction)
    if not found:
        raise ValueError("expected at least one native CX")
    return folded
