"""Optional local noise models for finite-shot Qiskit measurements."""

from __future__ import annotations

from numbers import Integral, Real

from ._optional import require_qiskit

require_qiskit("qtransient.noise")
from qiskit.primitives import BaseSamplerV2
from qiskit.transpiler import PassManager, generate_preset_pass_manager


def aer_sampler(
    *,
    one_qubit_error: float = 0.0,
    two_qubit_error: float = 0.0,
    readout_error: float = 0.0,
    seed: int | None = None,
) -> tuple[BaseSamplerV2, PassManager]:
    """Return a local Aer V2 sampler and its matching pass manager.

    Supply both objects to the measurement function. The pass manager
    compiles to the u/cx basis at optimization level 1. After each u or
    cx, the corresponding gate parameter mixes the affected qubits with
    the maximally mixed state. These are Aer depolarizing parameters in
    [0, 1], where 1 means full depolarization. The readout parameter
    independently flips each measured bit with the given probability.

    This synthetic model has no device calibration. Leave any additional
    bit flips in the measurement function disabled to avoid double counting.
    The seed controls both transpilation and sampling. Aer chooses its
    simulation method automatically with a 256 MiB budget for quantum
    states. Noisy simulation can become slow as the circuit grows.
    """
    for name, value in (
        ("one_qubit_error", one_qubit_error),
        ("two_qubit_error", two_qubit_error),
        ("readout_error", readout_error),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a real number in [0, 1]")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer or None")
        seed = int(seed)

    try:
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
        from qiskit_aer.primitives import SamplerV2
    except ImportError as exc:
        raise ImportError(
            'aer_sampler requires Qiskit Aer. Install it with pip install "qtransient[noise]" '
            'or pip install ".[noise]" from a source checkout.'
        ) from exc

    noise = NoiseModel()
    if one_qubit_error:
        noise.add_all_qubit_quantum_error(depolarizing_error(float(one_qubit_error), 1), "u")
    if two_qubit_error:
        noise.add_all_qubit_quantum_error(depolarizing_error(float(two_qubit_error), 2), "cx")
    if readout_error:
        p = float(readout_error)
        noise.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))

    backend = {"noise_model": noise, "max_memory_mb": 256, "max_parallel_threads": 1}
    sampler = SamplerV2(seed=seed, options={"backend_options": backend})
    manager = generate_preset_pass_manager(
        optimization_level=1, basis_gates=["u", "cx"], seed_transpiler=seed
    )
    return sampler, manager
