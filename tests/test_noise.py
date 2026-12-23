"""Check the optional Aer channels separately and through HHL readout."""

import sys

import numpy as np
import pytest

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit import QuantumCircuit

from qtransient.measurement import sample_hhl
from qtransient.noise import aer_sampler


@pytest.mark.parametrize("invalid", [
    {"one_qubit_error": -0.001}, {"one_qubit_error": np.nan},
    {"two_qubit_error": 1.01}, {"two_qubit_error": True},
    {"readout_error": "0.1"}, {"readout_error": np.inf},
    {"seed": -1}, {"seed": 2**32}, {"seed": True}, {"seed": 1.5},
])
def test_reject_invalid_noise_settings(invalid):
    with pytest.raises(ValueError, match=next(iter(invalid))):
        aer_sampler(**invalid)


def test_optional_dependency_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit_aer.noise", None)
    with pytest.raises(ImportError, match=r"qtransient\[noise\]"):
        aer_sampler()


@pytest.mark.parametrize("width, settings, expected", [
    (1, {"one_qubit_error": 0.6}, [0.3, 0.7]),
    (2, {"two_qubit_error": 0.6}, [0.55, 0.15, 0.15, 0.15]),
])
def test_depolarization_after_one_compiled_gate(width, settings, expected):
    pytest.importorskip("qiskit_aer")
    sampler, manager = aer_sampler(**settings, seed=13)
    circuit = QuantumCircuit(width)
    # Mix 60% uniform probability with either |1> or |00>.
    if width == 1:
        circuit.x(0)
    else:
        circuit.cx(0, 1)
    circuit.measure_all()
    compiled = manager.run(circuit)
    assert set(compiled.count_ops()) <= {"u", "cx", "barrier", "measure"}
    result = sampler.run([compiled], shots=8192).result()[0]
    counts = result.data.meas.get_int_counts()
    assert [counts.get(i, 0) / 8192 for i in range(2**width)] == pytest.approx(
        expected, abs=0.035
    )


@pytest.mark.parametrize("readout, accepted", [(0, 64), (1, 0)])
def test_assignment_flips_before_hhl_postselection(readout, accepted):
    pytest.importorskip("qiskit_aer")
    sampler, manager = aer_sampler(readout_error=readout, seed=7)
    result = sample_hhl(np.eye(2), [1, 0], clock_qubits=2, shots=64,
                        sampler=sampler, pass_manager=manager)
    assert result.ideal_acceptance == pytest.approx(1)
    assert result.accepted == result.hits == accepted


def test_mixed_noise_is_repeatable_with_fresh_samplers():
    pytest.importorskip("qiskit_aer")

    def run():
        sampler, manager = aer_sampler(one_qubit_error=0.001, two_qubit_error=0.01,
                                       readout_error=0.02, seed=27)
        return sample_hhl([[2, -1], [-1, 2]], [1, 0], component=1, clock_qubits=2,
                          shots=2048, sampler=sampler, pass_manager=manager)

    first = run()
    assert 0 < first.hits < first.accepted < first.shots
    assert first == run()
