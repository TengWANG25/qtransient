# Basis probabilities of HHL

For a signed node voltage, use the separate [interference experiment](readout.md).

This experimental interface samples the HHL circuit. It shows how many shots survive post-selection and what they tell about a node. Run [the two-node example](../examples/measure_hhl.py) locally.

```bash
python examples/measure_hhl.py
```

```python
from qtransient.measurement import sample_hhl

r = sample_hhl([[2, -1], [-1, 2]], [1, 0], component=1,
               clock_qubits=2, shots=8192, seed=7, readout_error=0.02)
print(r.accepted, r.acceptance, r.acceptance_ci95)
print(r.hits, r.probability, r.probability_ci95)
print(r.ideal_acceptance, r.ideal_probability)
```

### What a shot measures

The example injects 1 A into the first of two nodes, each connected to ground by a 1 Ω resistor. A third 1 Ω resistor connects the nodes. Their conductance matrix has diagonal entries of 2 S and off-diagonal entries of −1 S. Solving the two current-balance equations gives voltages of 2/3 and 1/3 V.

The [HHL circuit](../src/qtransient/linsolve/hhl.py) prepares the normalized right-hand side, estimates phases, rotates the ancilla and reverses phase estimation. The [measurement code](../src/qtransient/measurement.py) samples this full circuit with one ancilla, two clock bits in the example and a system register. Qiskit encodes the system in the least significant bits, followed by the clock and then the ancilla. See [IBM's bit ordering guide, Integers](https://quantum.cloud.ibm.com/docs/en/guides/bit-ordering#integers).

- **Acceptance** is the fraction of shots observed with ancilla 1 and all clock bits 0.
- **Hits** count accepted shots whose observed system index matches the requested zero-based component. The denominator for the conditional probability includes every accepted shot, even an index introduced by padding.
- **Conditional probability** is hits divided by accepted shots. For an ideal normalized output state with amplitudes proportional to a vector `x`, the probability at index `j` is `|x[j]|² / sum(|x|²)`. If no shots survive, the estimate and its interval are both `None`.

For this circuit the scaled eigenvalues are 1/3 and 1. Both lie on the two-clock-qubit grid. The input has equal weight on the two eigenvectors, and the rotation amplitudes are 1 and 1/3. Thus the ideal acceptance probability is (1 + 1/9)/2 = 5/9. The second node's conditional probability is (1/3)² divided by the sum of both squared voltages, or 1/5. For general inputs the analytic reference uses the same finite clock as the circuit, so it can differ from the normalized classical solution.

Basis counts cannot recover voltage signs or the magnitude of the original vector. The procedure examines one unrefined linear solve. It cannot advance an EMT trajectory or establish a waveform error bound.

### Sampling uncertainty and assignment errors

The default [StatevectorSampler](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.primitives.StatevectorSampler) draws shots locally. The optional error model independently flips each measured bit with probability `readout_error` **before** post-selection, including clock and ancilla bits. This changes which shots are accepted as well as which node is observed. The model includes no gate errors, relaxation or readout calibration.

Both intervals use [SciPy's exact Clopper–Pearson method](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html). The conditional interval uses the number of accepted shots as the trial count. These are individual 95% intervals under independent trials with fixed probabilities. They describe sampling uncertainty in the observed distribution. Bias from the readout channel, clock error, drift and correlations between shots are outside their scope.

For the example above, the following local runs used Qiskit 2.6.3, 8,192 shots and seed 7. The paired runs reused the same underlying simulator draws.

| Extra bit-flip probability | Accepted shots | Second node fraction | 95% interval |
| ---: | ---: | ---: | ---: |
| 0 | 4,518 | 0.1972 | 0.1857–0.2091 |
| 0.02 | 4,335 | 0.2152 | 0.2031–0.2278 |

### Other samplers

Pass a Qiskit V2 sampler and, if required, a target-specific pass manager. This offline example compiles to a local gate set.

```python
from qiskit.primitives import StatevectorSampler
from qiskit.transpiler import generate_preset_pass_manager
from qtransient.measurement import sample_hhl

pm = generate_preset_pass_manager(optimization_level=0, basis_gates=["cx", "u"])
result = sample_hhl([[2, -1], [-1, 2]], [1, 0], component=1,
                    clock_qubits=2, shots=1024,
                    sampler=StatevectorSampler(seed=7), pass_manager=pm)
```

Supplying a remote sampler can submit a billable job. The function runs the sampler once and waits for the result. The caller handles provider access, target compilation and sampler options. Compilation must preserve the bit order in the single classical register `meas`. Any extra flips are applied on top of sampler noise. The `seed` argument controls the default simulator and the extra flip model. Configure any supplied sampler's random seed separately.

Tests cover local simulation only. The logical circuit width limit is 14 qubits with at most five system qubits. The number of controlled rotations grows exponentially with clock size, so start with a small clock.
