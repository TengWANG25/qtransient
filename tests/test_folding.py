"""Folding must change CX exposure without changing the ideal computation."""

import numpy as np
import pytest

pytest.importorskip("qiskit")
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator

from qtransient.folding import fold_cx


@pytest.mark.parametrize("factor", [1, 3, np.int64(5)])
def test_routed_circuit_keeps_ideal_operator_and_wire_order(factor):
    logical = QuantumCircuit(3, 2, global_phase=0.26, metadata={"run": {"index": 5}})
    logical.h(0)
    logical.cx(0, 2)
    logical.rz(-0.71, 2)
    logical.barrier()
    logical.cx(2, 1)
    logical.sx(1)
    logical.measure([0, 2], [1, 0])
    backend = GenericBackendV2(5, seed=29, basis_gates=["sx", "rz", "x", "cx"])
    routed = transpile(logical, backend, initial_layout=[4, 2, 3], optimization_level=0)
    original = routed.copy()
    result = fold_cx(routed, factor)
    assert result is not routed and routed == original
    assert result.layout == routed.layout and result.layout is not None
    assert result.global_phase == routed.global_phase
    assert result.qubits == routed.qubits and result.clbits == routed.clbits
    assert result.qregs == routed.qregs and result.cregs == routed.cregs
    assert result.metadata == routed.metadata
    result.metadata["run"]["index"] = 6
    assert routed.metadata["run"]["index"] == 5
    assert result.count_ops()["cx"] == factor * routed.count_ops()["cx"]
    assert list(result.data) == [op for op in routed.data
                                 for _ in range(factor if op.operation.name == "cx" else 1)]
    before = Operator(routed.remove_final_measurements(inplace=False))
    after = Operator(result.remove_final_measurements(inplace=False))
    np.testing.assert_allclose(after.data, before.data, atol=1e-13)


def test_default_factor_and_labeled_native_cx():
    circuit = QuantumCircuit(2)
    circuit.append(CXGate(label="pair"), [1, 0])
    assert list(fold_cx(circuit).data) == list(circuit.data) * 3


@pytest.mark.parametrize("factor", [-3, 0, 2, 3.0, "3", True, None])
def test_factor_must_be_a_positive_odd_integer(factor):
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    with pytest.raises(ValueError, match="factor"):
        fold_cx(circuit, factor)


def test_missing_cx_and_invalid_input():
    with pytest.raises(ValueError, match="QuantumCircuit"):
        fold_cx(None)
    circuit = QuantumCircuit(2)
    circuit.barrier()
    with pytest.raises(ValueError, match="at least one"):
        fold_cx(circuit)


@pytest.mark.parametrize("gate", [CXGate(ctrl_state=0), Gate("cx", 2, []),
                                  Gate("barrier", 2, []), Gate("other", 3, [])])
def test_rejects_nonstandard_or_unsupported_gates(gate):
    circuit = QuantumCircuit(3)
    circuit.cx(1, 0)
    circuit.append(gate, range(gate.num_qubits))
    with pytest.raises(ValueError, match="standard CX"):
        fold_cx(circuit)


def test_rejects_control_flow():
    circuit = QuantumCircuit(2, 1)
    circuit.cx(1, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(0)
    with pytest.raises(ValueError, match="straight-line"):
        fold_cx(circuit)
