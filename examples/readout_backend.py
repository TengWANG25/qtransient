"""Compile and run a signed readout against a local six-qubit Qiskit test backend."""

from qiskit.primitives import BackendSamplerV2
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap, generate_preset_pass_manager

from qtransient.measurement import prepare_hhl_readout


def compile_for_backend(plan, backend, seed=42):
    """Prepare the target circuit without submitting it."""
    manager = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                           seed_transpiler=seed)
    return plan.compile(manager)


def main():
    plan = prepare_hhl_readout([[2, -1], [-1, 2]], [0, -1], component=1, clock_qubits=2)
    backend = GenericBackendV2(num_qubits=6, coupling_map=CouplingMap.from_line(6),
                               seed=42, noise_info=False)
    compiled = compile_for_backend(plan, backend)
    print("Offline test backend", backend.name)
    print("Compiled depth", compiled.circuit.depth(), "operations", compiled.circuit.count_ops())
    sampler = BackendSamplerV2(backend=backend, options={"seed_simulator": 17})
    result = compiled.run(sampler=sampler, shots=4096)
    print(f"Observed {result.value:.4f} V with 95% interval {result.ci95}")
    print(f"Ideal {plan.ideal_value:.4f} V")
    if abs(result.value - plan.ideal_value) > 0.12:
        raise ArithmeticError("unexpected voltage after routing")


if __name__ == "__main__":
    main()
