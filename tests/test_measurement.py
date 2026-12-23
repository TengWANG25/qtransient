"""Comparisons with exact HHL probabilities and an offline Qiskit sampler."""

import numpy as np
import pytest

pytest.importorskip("qiskit", reason="needs the quantum extra")
from qiskit.primitives import StatevectorSampler
from qiskit.transpiler import generate_preset_pass_manager

from qtransient.measurement import sample_hhl


def test_exact_diagonal_example():
    # With a two-bit clock the inverse factors are 1 and 1/3 exactly.
    # Acceptance is (1 + 1/9)/2. Conditional weights are 9/10 and 1/10.
    r = sample_hhl(np.diag([1.0, 3.0]), [1, -1], component=1,
                   clock_qubits=2, shots=8192, seed=7)
    assert r.ideal_acceptance == pytest.approx(5 / 9)
    assert r.ideal_probability == pytest.approx(1 / 10)
    assert r.acceptance == r.accepted / r.shots
    assert r.probability == r.hits / r.accepted
    assert r.acceptance == pytest.approx(5 / 9, abs=0.04)
    assert r.probability == pytest.approx(1 / 10, abs=0.03)
    assert r.acceptance_ci95[0] < r.acceptance < r.acceptance_ci95[1]
    assert r.probability_ci95[0] < r.probability < r.probability_ci95[1]


def test_reproducible_sampling_and_extra_noise():
    A = np.array([[2.0, -1.0], [-1.0, 2.0]])
    kwargs = dict(shots=2048, seed=29, readout_error=0.03)
    assert sample_hhl(A, [1, 0], **kwargs) == sample_hhl(A, [1, 0], **kwargs)


@pytest.mark.parametrize("scale", [1e-180, 1e180])
def test_probabilities_do_not_require_classical_norm_recovery(scale):
    r = sample_hhl(scale * np.eye(2), [0, scale], component=1,
                   clock_qubits=2, shots=16, seed=7)
    assert r.ideal_probability == pytest.approx(1.0)
    assert r.probability == 1.0


def test_complete_randomization_includes_padding_and_clock():
    # Three entries take two system bits. Under complete randomization the
    # padded fourth basis state must remain in the denominator. Two clock
    # bits and the ancilla must have a specific pattern.
    r = sample_hhl(np.eye(3), [0, 0, 1], component=2, shots=16384,
                   readout_error=0.5, clock_qubits=2, seed=99)
    assert r.ideal_probability == pytest.approx(1.0)
    assert r.acceptance == pytest.approx(1/8, abs=0.02)
    assert r.probability == pytest.approx(1/4, abs=0.06)


def test_zero_successes_do_not_imply_zero_probability():
    r = sample_hhl(np.eye(2), [0, 1], component=1, clock_qubits=1,
                   shots=16, readout_error=1.0, seed=1)
    assert r.accepted == r.hits == 0
    assert r.probability is r.probability_ci95 is None
    # Exact two-sided 95% Clopper-Pearson upper endpoint for zero successes.
    assert r.acceptance_ci95 == pytest.approx((0.0, 1 - 0.025**(1/16)))


def test_supplied_sampler_and_pass_manager_are_used_offline():
    class LocalSampler(StatevectorSampler):
        submitted = False

        def run(self, pubs, *, shots=None):
            assert len(pubs) == 1
            assert shots == 64
            assert set(pubs[0].count_ops()) <= {"cx", "u", "measure", "barrier"}
            self.submitted = True
            return super().run(pubs, shots=shots)

    local = LocalSampler(seed=1)
    pm = generate_preset_pass_manager(optimization_level=0, basis_gates=["cx", "u"])
    r = sample_hhl(np.eye(2), [-1.0, 0.0], component=0, clock_qubits=2,
                   sampler=local, pass_manager=pm, shots=64)
    assert local.submitted
    assert r.shots == r.accepted == r.hits == 64
    assert r.probability_ci95 == pytest.approx((0.025**(1/64), 1.0))


@pytest.mark.parametrize("invalid", [
    dict(shots=0), dict(shots=True), dict(shots=1.1), dict(component=-1),
    dict(component=2), dict(clock_qubits=0), dict(clock_qubits=100),
    dict(readout_error=-0.1), dict(readout_error=1.1), dict(readout_error=np.nan),
    dict(seed=-1), dict(pass_manager=object()),
])
def test_invalid_arguments(invalid):
    with pytest.raises(ValueError):
        sample_hhl(np.eye(2), [1, 0], **invalid)


@pytest.mark.parametrize("b", [[0, 0], [1, np.nan], [1, 1j], [1], [[1], [0]]])
def test_invalid_rhs(b):
    with pytest.raises(ValueError):
        sample_hhl(np.eye(2), b)
