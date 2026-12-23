"""Finite-shot HHL experiments for a single real SPD linear system.

Use sample_hhl for conditional basis probabilities, or prepare_hhl_readout
for a signed component in the original units. Neither feeds sampled values
into the transient solver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral, Real

import numpy as np
from scipy.stats import binomtest

from ._optional import require_qiskit
from .linsolve._encoding import pad
from .linsolve.hhl import HHLSolver, MAX_CIRCUIT_QUBITS

require_qiskit("qtransient.measurement")
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.library import StatePreparation, UCRYGate
from qiskit.primitives import BaseSamplerV2, StatevectorSampler
from qiskit.transpiler import PassManager


@dataclass(frozen=True)
class HHLMeasurement:
    """Counts and marginal 95% intervals from one measurement experiment.

    Acceptance means observed ancilla=1 and clock=0. Hits additionally
    require the observed system register to equal the chosen component.
    The conditional probability and its interval are undefined (None)
    when there are no accepted shots. The ideal probabilities are predictions
    from finite-clock analytic HHL before sampling and readout errors.
    """

    component: int
    shots: int
    accepted: int
    hits: int
    readout_error: float
    ideal_acceptance: float
    ideal_probability: float

    @property
    def acceptance(self) -> float:
        return self.accepted / self.shots

    @property
    def probability(self) -> float | None:
        return self.hits / self.accepted if self.accepted else None

    @property
    def acceptance_ci95(self) -> tuple[float, float]:
        return _interval(self.accepted, self.shots)

    @property
    def probability_ci95(self) -> tuple[float, float] | None:
        return _interval(self.hits, self.accepted) if self.accepted else None


def _interval(hits: int, total: int) -> tuple[float, float]:
    ci = binomtest(hits, total).proportion_ci(confidence_level=0.95, method="exact")
    return float(ci.low), float(ci.high)


def _integer(name: str, value: int, lower: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")
    return int(value)


def _flip_bits(counts: np.ndarray, width: int, error: float, rng) -> np.ndarray:
    """Draw independent assignment errors for every shot, one bit at a time."""
    indices = np.arange(len(counts))
    for bit in range(width):
        flips = rng.binomial(counts, error)
        # Each outcome loses the flipped shots and receives the flips from
        # its partner. This samples a histogram without looping over shots.
        counts = counts - flips + flips[indices ^ (1 << bit)]
    return counts


def _problem(A, b, component, clock_qubits, extra):
    component = _integer("component", component, 0)
    clock_qubits = _integer("clock_qubits", clock_qubits, 1)
    rhs = np.asarray(b)
    if rhs.ndim != 1 or np.iscomplexobj(rhs) or not rhs.size:
        raise ValueError("b must be a nonempty real vector")
    rhs = np.asarray(rhs, dtype=float)
    if not np.isfinite(rhs).all() or not np.any(rhs):
        raise ValueError("b must be finite and nonzero")
    if component >= rhs.size:
        raise ValueError("component must index the unpadded right-hand side")
    width = max(1, (rhs.size - 1).bit_length()) + clock_qubits + extra
    if width > MAX_CIRCUIT_QUBITS:
        raise ValueError(f"measurement circuit exceeds {MAX_CIRCUIT_QUBITS} qubits")

    magnitude = float(np.max(np.abs(rhs)))
    solver = HHLSolver(clock_qubits=clock_qubits)
    solver.prepare(A)
    if solver.encoding.n != rhs.size:
        raise ValueError("b must have one entry per matrix row")
    return solver, rhs / magnitude, magnitude, component


def _check_register(circuit, width):
    if [(r.name, r.size) for r in circuit.cregs] != [("meas", width)]:
        raise ValueError("compilation must preserve the meas register")
    bits = [circuit.find_bit(op.clbits[0]).index for op in circuit.data
            if op.operation.name == "measure"]
    if sorted(bits) != list(range(width)):
        raise ValueError("each meas bit must be measured exactly once")


def _sample(circuit, width, shots, seed, readout_error, sampler, pass_manager):
    shots = _integer("shots", shots, 1)
    if seed is not None:
        seed = _integer("seed", seed, 0)
    if (
        isinstance(readout_error, bool)
        or not isinstance(readout_error, Real)
        or not 0 <= readout_error <= 1
    ):
        raise ValueError("readout_error must be a probability in [0, 1]")
    if pass_manager is not None and sampler is None:
        raise ValueError("supply the target sampler when using a pass_manager")

    if pass_manager is not None:
        circuit = pass_manager.run(circuit)
    _check_register(circuit, width)

    if ((sampler is None or isinstance(sampler, StatevectorSampler))
            and circuit.num_qubits > MAX_CIRCUIT_QUBITS):
        raise ValueError("compiled circuit exceeds the local statevector qubit limit")
    local_seed, flip_seed = np.random.SeedSequence(seed).spawn(2)
    if sampler is None:
        sampler = StatevectorSampler(seed=int(local_seed.generate_state(1)[0]))
    data = sampler.run([circuit], shots=shots).result()[0].data.meas
    if data.num_bits != width or data.num_shots != shots:
        raise ValueError("sampler returned an unexpected register width or shot count")
    counts = np.zeros(1 << width, dtype=np.int64)
    for key, count in data.get_int_counts().items():
        if (not isinstance(key, Integral) or not 0 <= key < len(counts)
                or not isinstance(count, Integral) or not 0 <= count <= shots):
            raise ValueError("sampler returned invalid counts")
        counts[key] = count
    if counts.sum() != shots:
        raise ValueError("sampler returned inconsistent counts")
    if readout_error:
        counts = _flip_bits(counts, width, readout_error, np.random.default_rng(flip_seed))

    return counts


def sample_hhl(
    A,
    b,
    component: int = 0,
    *,
    clock_qubits: int = 3,
    shots: int = 4096,
    seed: int | None = None,
    readout_error: float = 0.0,
    sampler: BaseSamplerV2 | None = None,
    pass_manager: PassManager | None = None,
) -> HHLMeasurement:
    """Sample one unrefined HHL solve on a small real SPD matrix.

    The default Qiskit StatevectorSampler runs locally. Supplying a V2
    sampler calls its run method once and waits for the result. This can
    submit a hardware job when the caller supplies a remote sampler.
    A pass manager may compile for that sampler, preserving the original
    classical bit order in a single register called "meas".

    The optional readout_error flips each measured bit independently with
    the given probability before post-selection, in addition to any sampler
    noise. The seed controls local sampling and these extra flips. Configure
    a supplied sampler's own randomness separately.
    """
    solver, rhs, _, component = _problem(A, b, component, clock_qubits, 1)
    circuit = solver.build_circuit(rhs, flat=True)
    # Use the normalized HHL state directly. Recovering a voltage magnitude
    # would add an unnecessary least-squares solve and possible scale overflow.
    state = solver._solve_state(pad(rhs, solver.encoding.dim) / np.linalg.norm(rhs))
    ideal = float(abs(state[component]) ** 2)
    circuit.measure_all()
    width = solver.total_qubits
    counts = _sample(circuit, width, shots, seed, readout_error, sampler, pass_manager)

    # System bits are least significant, then clock bits, then the ancilla.
    # Include padded system outcomes in the denominator, even under noise.
    start = 1 << (width - 1)
    return HHLMeasurement(
        component=component,
        shots=shots,
        accepted=int(counts[start:start + solver.encoding.dim].sum()),
        hits=int(counts[start + component]),
        readout_error=float(readout_error),
        ideal_acceptance=solver.info()["success_probability_mean"],
        ideal_probability=ideal,
    )


@dataclass(frozen=True)
class SignedEstimate:
    """One component in the original solution units, using every shot."""

    component: int
    shots: int
    zeros: int
    scale: float
    ideal_value: float

    @property
    def value(self) -> float:
        return self.scale * (2 * (self.zeros / self.shots) - 1)

    @property
    def ci95(self) -> tuple[float, float]:
        """Exact binomial interval transformed to the observed signal scale."""
        lo, hi = _interval(self.zeros, self.shots)
        return self.scale * (2 * lo - 1), self.scale * (2 * hi - 1)


@dataclass(frozen=True)
class HHLReadout:
    """Measured circuit and classical scale for one signed HHL component.

    Inspect or compile before submitting. Treat the circuit as read-only.
    The ideal value is a diagnostic prediction for this finite clock.
    It is never used to infer the measurement result.
    """

    circuit: QuantumCircuit
    component: int
    scale: float
    ideal_value: float

    def compile(self, pass_manager: PassManager) -> HHLReadout:
        """Return a target-compiled copy without running a job."""
        circuit = pass_manager.run(self.circuit.copy())
        _check_register(circuit, 1)
        return replace(self, circuit=circuit)

    def from_counts(self, zeros: int, ones: int) -> SignedEstimate:
        """Decode counts from the one-bit 'meas' register of this experiment."""
        zeros = _integer("zeros", zeros, 0)
        ones = _integer("ones", ones, 0)
        if not zeros + ones:
            raise ValueError("at least one shot is required")
        return SignedEstimate(self.component, zeros + ones, zeros, self.scale, self.ideal_value)

    def run(
        self, *, shots: int = 4096, seed: int | None = None,
        readout_error: float = 0.0, sampler: BaseSamplerV2 | None = None,
        pass_manager: PassManager | None = None,
    ) -> SignedEstimate:
        """Run one local experiment or call a supplied V2 sampler once.

        A remote sampler may submit a billable job. The seed controls
        default local sampling and extra symmetric flips of the measured
        bit. Configure any supplied sampler's own randomness separately.
        """
        zeros, ones = _sample(self.circuit, 1, shots, seed, readout_error, sampler, pass_manager)
        return self.from_counts(zeros, ones)


def prepare_hhl_readout(
    A, b, component: int = 0, *, clock_qubits: int = 3,
) -> HHLReadout:
    """Prepare an interference measurement for one signed component.

    The two branches of a label qubit carry normalized b and the selected
    basis vector. Shared phase estimation and a clock-controlled rotation
    encode the HHL inverse profile. The final parity bit measures the real
    cross term without post-selection. No jobs run during preparation.

    The physical scale is ||b|| / (lambda_max(A) * C), where C is the
    scaled HHL rotation constant. This differs from the full-vector
    solver's least-squares normalization off the phase grid.
    """
    solver, rhs, magnitude, component = _problem(A, b, component, clock_qubits, 2)
    enc = solver.encoding
    norm = float(np.linalg.norm(rhs))
    unit = pad(rhs, enc.dim) / norm
    scale = (magnitude / enc.scale) * (norm / solver.info()["rotation_constant"])
    if not isfinite(scale) or scale == 0:
        raise ValueError("readout scale is outside the floating-point range")

    # The high bit in this joint preparation sets the relative phase of
    # the reference, including when every entry of b changes sign.
    pair = np.zeros(2 * enc.dim)
    pair[:enc.dim] = unit
    pair[enc.dim + component] = 1
    q = enc.num_qubits
    system = list(range(q))
    clock = list(range(q, q + solver.clock_qubits))
    anc, label = solver.total_qubits - 1, solver.total_qubits
    circuit = QuantumCircuit(label + 1, name="signed HHL")
    circuit.append(StatePreparation(pair / np.sqrt(2)), system + [label])
    circuit.compose(solver._qpe(), qubits=system + clock, inplace=True)

    # E[Z_anc | k] = cos(theta_k) = a_k, including a_0 = 0.
    # The shared inverse QPE would cancel from the overlap.
    angles = np.arccos(np.r_[0.0, solver.rotation_amplitudes()])
    circuit.append(UCRYGate(angles.tolist()), [anc] + clock)
    circuit.h(label)
    circuit.cx(anc, label)
    meas = ClassicalRegister(1, "meas")
    circuit.add_register(meas)
    circuit.measure(label, meas[0])

    # Independent analytic prediction for the noise-free mean.
    coeff = enc.eigvecs.T @ unit
    ideal = enc.eigvecs[component] @ (solver.inverse_profile(enc.eigvals) * coeff)
    return HHLReadout(circuit, component, scale, float(ideal) * scale)
