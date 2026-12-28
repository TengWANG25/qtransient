"""The two reference states must probe exactly the signed readout's wire."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("qiskit")
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import Clbit
from qiskit.primitives import StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2

from qtransient.calibration import calibration_pair, zero_count
from qtransient.hardware import RoutedReadout, compile_batch
from qtransient.measurement import HHLReadout, prepare_hhl_readout


def route(wire=6):
    c = QuantumCircuit(7)
    c.add_register(ClassicalRegister(1, "meas"))
    c.measure(wire, 0)
    return RoutedReadout(HHLReadout(c, 0, 1., 0.), 5, wire, 1, 0)


def test_routed_calibrations():
    plan = prepare_hhl_readout([[2, -1], [-1, 2]], [0, 1], 1, clock_qubits=2)
    compiled, = compile_batch([plan], GenericBackendV2(num_qubits=7, seed=3))
    for routed in (compiled, route(6), route(0)):
        original = routed.plan.circuit.copy()
        pair = calibration_pair(routed)
        assert original == routed.plan.circuit
        for state, c in enumerate(pair):
            assert c.num_qubits == 7
            assert [(r.name, r.size) for r in c.cregs] == [("meas", 1)]
            assert [op.operation.name for op in c.data] == ["x"] * state + ["measure"]
            assert all(op.qubits == (c.qubits[routed.measured_qubit],) for op in c.data)
        result = StatevectorSampler(seed=7).run(pair, shots=32).result()
        assert [zero_count(pub, shots=32) for pub in result] == [32, 0]


@pytest.mark.parametrize("wire", [0, -1, 7, 6., True, None])
def test_wrong_wire(wire):
    with pytest.raises(ValueError):
        calibration_pair(replace(route(), measured_qubit=wire))


@pytest.mark.parametrize("defect", ["missing", "duplicate", "extra_bit", "extra_register"])
def test_invalid_measurement(defect):
    routed = route()
    c = routed.plan.circuit
    if defect == "missing":
        c.clear()
    elif defect == "duplicate":
        c.measure(1, 0)
    elif defect == "extra_bit":
        c.add_bits([Clbit()])
    else:
        c.add_register(ClassicalRegister(1, "other"))
    with pytest.raises(ValueError):
        calibration_pair(routed)


def pub(counts, *, width=1, size=16, shape=()):
    bits = SimpleNamespace(num_bits=width, num_shots=size, shape=shape,
                           get_int_counts=lambda: counts)
    return SimpleNamespace(data=SimpleNamespace(meas=bits))


@pytest.mark.parametrize("bad", [
    None, SimpleNamespace(data=SimpleNamespace()), pub(None), pub({}), pub({0: 17}),
    pub({1: 15}), pub({2: 16}), pub({-1: 16}), pub({False: 16}), pub({"0": 16}),
    pub({0: 17, 1: -1}), pub({0: True, 1: 15}), pub({1: 16.}), pub({0: 16}, width=2),
    pub({0: 16}, shape=(1,)), pub({0: 16}, size=15), pub({0: 16}, size=16.),
])
def test_invalid_publication(bad):
    with pytest.raises(ValueError):
        zero_count(bad, shots=16)


def test_count_and_shot_validation():
    assert zero_count(pub({1: 13, 0: 3}), shots=16) == 3
    for shots in (0, -1, True, 16.):
        with pytest.raises(ValueError):
            zero_count(pub({0: 16}), shots=shots)


def test_publication_with_two_registers():
    c = route().plan.circuit
    c.add_register(ClassicalRegister(1, "other"))
    c.measure(0, 1)
    result = StatevectorSampler(seed=7).run([c], shots=16).result()
    with pytest.raises(ValueError, match="one scalar"):
        zero_count(result[0], shots=16)
