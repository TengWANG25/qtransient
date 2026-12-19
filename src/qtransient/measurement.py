"""Experimental finite-shot measurements of a single HHL circuit.

This module estimates a conditional basis probability. It does not reconstruct
signed node voltages or feed sampled values into transient simulations.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from qiskit.primitives import BaseSamplerV2, StatevectorSampler
from qiskit.transpiler import PassManager
from scipy.stats import binomtest

from .linsolve._encoding import pad
from .linsolve.hhl import HHLSolver, MAX_CIRCUIT_QUBITS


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
    shots = _integer("shots", shots, 1)
    component = _integer("component", component, 0)
    clock_qubits = _integer("clock_qubits", clock_qubits, 1)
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

    rhs = np.asarray(b)
    if rhs.ndim != 1 or np.iscomplexobj(rhs) or not rhs.size:
        raise ValueError("b must be a nonempty real vector")
    rhs = np.asarray(rhs, dtype=float)
    if not np.isfinite(rhs).all() or not np.any(rhs):
        raise ValueError("b must be finite and nonzero")
    if component >= rhs.size:
        raise ValueError("component must index the unpadded right-hand side")
    width = max(1, (rhs.size - 1).bit_length()) + clock_qubits + 1
    if width > MAX_CIRCUIT_QUBITS:
        raise ValueError(f"measurement circuit exceeds {MAX_CIRCUIT_QUBITS} qubits")

    # Normalize before state preparation to avoid overflow or underflow on
    # right-hand sides with large or small common factors.
    rhs = rhs / np.max(np.abs(rhs))
    solver = HHLSolver(clock_qubits=clock_qubits)
    solver.prepare(A)
    circuit = solver.build_circuit(rhs, flat=True)
    # Use the normalized HHL state directly. Recovering a voltage magnitude
    # would add an unnecessary least-squares solve and possible scale overflow.
    state = solver._solve_state(pad(rhs, solver.encoding.dim) / np.linalg.norm(rhs))
    ideal = float(abs(state[component]) ** 2)
    circuit.measure_all()
    if pass_manager is not None:
        circuit = pass_manager.run(circuit)
        if [(r.name, r.size) for r in circuit.cregs] != [("meas", width)]:
            raise ValueError("compilation must preserve the meas register")

    local_seed, flip_seed = np.random.SeedSequence(seed).spawn(2)
    if sampler is None:
        sampler = StatevectorSampler(seed=int(local_seed.generate_state(1)[0]))
    data = sampler.run([circuit], shots=shots).result()[0].data.meas
    if data.num_bits != width or data.num_shots != shots:
        raise ValueError("sampler returned an unexpected register width or shot count")
    counts = np.zeros(1 << width, dtype=np.int64)
    for key, count in data.get_int_counts().items():
        if not 0 <= key < len(counts) or not isinstance(count, Integral) or count < 0:
            raise ValueError("sampler returned invalid counts")
        counts[key] = count
    if counts.sum() != shots:
        raise ValueError("sampler returned inconsistent counts")
    if readout_error:
        counts = _flip_bits(counts, width, readout_error, np.random.default_rng(flip_seed))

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
