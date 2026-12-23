"""Signed interference readout, normalization, counts and target compilation."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import random_spd

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap, generate_preset_pass_manager

from qtransient import HHLSolver
from qtransient.measurement import prepare_hhl_readout
from qtransient.noise import aer_sampler

G = [[2, -1], [-1, 2]]


def expectation(plan):
    circuit = plan.circuit
    measurement = circuit.data[-1]
    assert measurement.operation.name == "measure" and circuit.num_clbits == 1
    index = circuit.find_bit(measurement.qubits[0]).index
    state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
    p0, p1 = state.probabilities([index])
    return plan.scale * (p0 - p1)


@pytest.mark.parametrize("b", [[0, -1], [0, 1], [2, -1], [-2, 1], [-3, 4]])
@pytest.mark.parametrize("component", [0, 1])
def test_on_grid_readout_signed_volts(b, component):
    target = np.linalg.solve(G, b)[component]
    plan = prepare_hhl_readout(G, b, component, clock_qubits=2)
    assert plan.circuit.num_qubits == 5
    assert plan.scale == pytest.approx(np.linalg.norm(b))
    assert expectation(plan) == pytest.approx(target, abs=1e-10)
    assert plan.ideal_value == pytest.approx(target, abs=1e-10)


@pytest.mark.parametrize("n,m", [(1, 1), (2, 3), (3, 3), (5, 4)])
def test_off_grid_and_padded_cases_against_original_hhl_circuit(n, m):
    A = random_spd(n, kappa=4.5)
    b = np.random.default_rng(51).normal(size=n)
    # Compare with amplitudes of the original post-selected circuit before
    # normalization. That circuit reverses QPE and uses different rotations.
    hhl = HHLSolver(clock_qubits=m)
    hhl.prepare(A)
    # An isolated state preparation may drop an overall minus sign.
    # Supply the amplitudes directly so the comparison fixes that phase.
    initial = np.zeros(2 ** hhl.total_qubits)
    initial[:n] = b / np.linalg.norm(b)
    state = Statevector(initial).evolve(hhl.build_circuit(flat=True))
    start = 1 << (hhl.total_qubits - 1)
    for j in {0, n - 1}:
        plan = prepare_hhl_readout(A, b, j, clock_qubits=m)
        actual = state.data[start + j] * plan.scale
        assert actual == pytest.approx(plan.ideal_value, abs=1e-9)
        assert expectation(plan) == pytest.approx(plan.ideal_value, abs=1e-9)


@pytest.mark.parametrize("factor", [1e-180, 1e180])
def test_common_physical_scaling(factor):
    plan = prepare_hhl_readout(np.array(G) * factor, [0, -factor], 1, clock_qubits=2)
    assert expectation(plan) == pytest.approx(-2 / 3)
    assert plan.ideal_value == pytest.approx(-2 / 3)


def test_external_counts_and_analytic_reference_are_separate():
    plan = prepare_hhl_readout(G, [0, -2], 1, clock_qubits=2)
    r = replace(plan, ideal_value=42.0).from_counts(1, 3)
    assert (r.component, r.shots, r.zeros, r.value) == (1, 4, 1, -1.0)
    assert r.ci95[0] < r.value < r.ci95[1]
    assert plan.from_counts(0, 16).ci95 == pytest.approx((-2, 2 * (1 - 2 * .025**(1/16))))
    assert plan.from_counts(16, 0).ci95 == pytest.approx((2 * (2 * .025**(1/16) - 1), 2))


@pytest.mark.parametrize("bad", [(0, 0), (1, -1), (1.5, 2), (True, 1)])
def test_bad_external_counts(bad):
    plan = prepare_hhl_readout(G, [0, -1], 1, clock_qubits=2)
    with pytest.raises(ValueError):
        plan.from_counts(*bad)


def test_every_shot_contributes_and_flipping_reverses_the_signal():
    plan = prepare_hhl_readout(G, [0, -1], 1, clock_qubits=2)
    r = plan.run(seed=123, shots=4096)
    flip = plan.run(seed=123, shots=4096, readout_error=1.0)
    assert r == plan.run(seed=123, shots=4096)
    assert r.value == pytest.approx(-2 / 3, abs=0.08)
    assert r.zeros + flip.zeros == r.shots == 4096
    assert r.value == -flip.value
    assert flip.ci95 == pytest.approx((-r.ci95[1], -r.ci95[0]))


def test_nontrivial_layout_preserves_the_measured_bit():
    plan = prepare_hhl_readout(G, [0, -1], 1, clock_qubits=2)
    target = GenericBackendV2(num_qubits=6, coupling_map=CouplingMap.from_line(6), seed=123)
    pm = generate_preset_pass_manager(backend=target, initial_layout=[4, 2, 1, 3, 0],
                                      optimization_level=1, seed_transpiler=23)
    compiled = plan.compile(pm)
    assert plan.circuit.num_qubits == 5 and compiled.circuit.num_qubits == 6
    assert expectation(compiled) == pytest.approx(-2 / 3, abs=1e-9)
    run = compiled.run(sampler=StatevectorSampler(seed=23), shots=4096)
    assert run.value == pytest.approx(-2 / 3, abs=0.08)


def test_aer_signed_experiment_with_gate_noise():
    pytest.importorskip("qiskit_aer")
    plan = prepare_hhl_readout(G, [0, -1], 1, clock_qubits=2)
    sampler, pm = aer_sampler(seed=33, two_qubit_error=1, readout_error=.02)
    result = plan.run(shots=8192, sampler=sampler, pass_manager=pm)
    assert abs(result.value) < 0.06
    assert result.ideal_value == pytest.approx(-2/3)


@pytest.mark.parametrize("invalid", [
    dict(component=True), dict(component=2), dict(clock_qubits=12), dict(clock_qubits=-1),
])
def test_invalid_arguments(invalid):
    with pytest.raises(ValueError):
        prepare_hhl_readout(G, [0, -1], **invalid)


def test_catch_removed_register_before_submission():
    plan = prepare_hhl_readout(G, [0, -1])
    manager = SimpleNamespace(run=lambda _: QuantumCircuit(1, 1))
    with pytest.raises(ValueError, match="meas"):
        plan.compile(manager)
    with pytest.raises(ValueError, match="meas"):
        plan.run(sampler=object(), pass_manager=manager)


def test_reject_missing_measurement_and_oversized_local_simulation():
    plan = prepare_hhl_readout(G, [0, -1])
    incomplete = plan.circuit.copy()
    incomplete.data.pop()
    with pytest.raises(ValueError, match="exactly once"):
        replace(plan, circuit=incomplete).run()
    padded = QuantumCircuit(16)
    padded.add_register(plan.circuit.cregs[0])
    padded.measure(1, 0)
    with pytest.raises(ValueError, match="statevector"):
        replace(plan, circuit=padded).run()


@pytest.mark.parametrize("counts,width", [({2: 9}, 1), ({0: 8}, 1), ({1: 9}, 2), ({1: -1}, 1)])
def test_malformed_sampler_data(counts, width):
    data = SimpleNamespace(num_bits=width, num_shots=9, get_int_counts=lambda: counts)
    payload = SimpleNamespace(data=SimpleNamespace(meas=data))
    job = SimpleNamespace(result=lambda: [payload])
    sampler = SimpleNamespace(run=lambda pubs, shots: job)
    with pytest.raises(ValueError, match="sampler"):
        prepare_hhl_readout(G, [0, -1], 1).run(shots=9, sampler=sampler)
