# Readout of a signed voltage with finite shots

This experiment distinguishes current injection from withdrawal. The
[older basis measurement](measurement.md) cannot, because it gives the same
probabilities when all currents reverse. The experiment here interferes the current
state with a known reference. The average of a single bit gives a signed
estimate in volts. [Tutorial 7](../notebooks/07_readout.ipynb) lets you
reverse the current and change the shot budget.

## Try a single step

```python
from qtransient.measurement import prepare_hhl_readout

plan = prepare_hhl_readout([[2, -1], [-1, 2]], [0, -1], component=1, clock_qubits=2)
r = plan.run(shots=4096, seed=7)
print(r.zeros, r.shots, r.value, r.ci95)
print(plan.ideal_value, plan.scale)
```

With Qiskit 2.6.3 the local run gave −0.6636 V. The two-clock
prediction and sparse LU solution are both −2/3 V. The example uses
one measured bit, one system qubit, two clock qubits, one rotation
ancilla and one branch label. Five qubits are sufficient.

For an actual transient, use the [RC example](quantum_solvers.md#measure-one-signed-voltage).
The [probe](../src/qtransient/probe.py) uses the existing fixed-step
trapezoidal solver from time zero through the selected positive step.
It retains the matrix, reduced injection vector including history, node
order and reference voltage. A fresh probe repeats this work and stores
the simulator's trajectory in memory. Ground and ideal voltage sources
cannot be selected. A zero right-hand side gives zero voltage directly,
so skip state preparation. Samples never change subsequent steps.

## Derivation for this implementation

Take a real, symmetric positive definite conductance matrix $G$, a
nonzero current vector $b$ and a zero-based node index $j$. Let
$L$ be the largest eigenvalue of $G$ and $C$ be the dimensionless
rotation constant used by the [HHL solver](../src/qtransient/linsolve/hhl.py).
The solver pads the matrix and uses $G/L$ for phase estimation.

1. Prepare the normalized current $u=b/\Vert b\Vert_2$ and basis vector $e_j$
   together, with equal weights on the two values of a label qubit.
   A joint state preparation fixes the **relative** sign of the two branches.
2. Apply the same phase estimation $Q$ to both branches. For $m$ clock
   qubits use $a_0=0$ and $a_k=\min(1,C(2^m-1)/k)$ for $k>0$.
3. For clock outcome $k$, rotate an ancilla initially in zero by
   $R_y(\arccos a_k)$. Its conditional $Z$ expectation is $a_k$.
   The [uniformly controlled rotation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.UCRYGate)
   acts on every clock value coherently.
4. Apply a Hadamard to the label, XOR the ancilla into it and measure
   only the label. This reads the product of label $X$ and ancilla $Z$
   before the final two gates. Map zero to +1 and one to −1.

Let $D$ be diagonal on the clock with entries $a_k$, and write $F$ for
the clock-zero block of $Q^\dagger D Q$. Expanding the two branches
gives the real cross term

$$
\mathbb E[Y]=\operatorname{Re}\langle e_j|F|u\rangle,
\qquad \widehat v_j=S(2n_0/N-1),
\qquad S=\frac{\Vert b\Vert_2}{LC}.
$$

Here $N$ counts **all** shots and $n_0$ counts zeros. Summing over
clock outcomes weights each $a_k$ by its phase-estimation probability.
This is the same inverse profile as the original HHL circuit before
post-selection normalization. An inverse phase estimation acting on both
branches would cancel from the overlap. The [regression tests](../tests/test_readout.py)
also compare the measured expectation to the original circuit's accepted
amplitude on padded and off-grid systems.

If every scaled eigenvalue is represented exactly and the rotation
does not clip the inverse, $F=CLG^{-1}$ and the noiseless mean equals
the selected voltage. Off the grid, `plan.ideal_value` predicts the
finite-clock mean. The full-vector solver uses a different least-squares
normalization. Its off-grid values can differ. The analytic prediction
is a diagnostic and never enters the count decoder.

The logical circuit is limited to 14 qubits, including the label and
ancilla, and at most five system qubits. Matrix diagonalization, state
preparation and rotation synthesis all have classical costs. These
experiments do not demonstrate quantum speedup.

## What more shots can change

The [study driver](../examples/readout_study.py) uses a 1 Ω link.
Each node has a 2 Ω resistor and 25 µF capacitor to ground. The 100 µs
trapezoidal step gives a 0.5 S capacitor conductance. The circuit starts
de-energized. A current of 1 A leaves node b at steps 1 and 2 and reverses
at step 3. We probe b at 100 µs and 400 µs. Its LU voltages are −2/3 and
100/81 V. The scaled eigenvalues are 1/3 and 1, exactly represented by
two clock qubits. With three clock qubits, the first eigenvalue falls
between grid points and the first-step mean shifts to −0.680562 V.

The [36 archived runs](../benchmarks/readout.csv) combine two steps,
two clocks, three channels and three shot budgets. The following subset
uses step 1, two clock qubits and 65,536 shots.

| Simulation | Predicted mean (V) | Estimate (V) | Individual 95% interval (V) |
| --- | ---: | ---: | ---: |
| Ideal gates and readout | −0.66667 | −0.66858 | [−0.67426, −0.66284] |
| 2% readout flips | −0.64000 | −0.64160 | [−0.64746, −0.63569] |
| Gate noise and 2% flips | −0.58847 | −0.58768 | [−0.59386, −0.58144] |

For independent shots with fixed probability $p_0$, the variance of the
estimate is $4S^2p_0(1-p_0)/N$. Increasing the budget from 256 to 65,536
therefore divides its standard deviation by 16. Each interval transforms
[SciPy's exact Clopper–Pearson endpoints](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html)
for $p_0$ to volts. Coverage concerns the mean of the observed channel.
Bias, drift, correlated shots, time discretization and simultaneous
coverage of a waveform fall outside that interpretation.

### Reproduce the results

```bash
python -m pip install -e ".[noise]"
python examples/readout_study.py --aer --out benchmark-run
python examples/readout_backend.py
```

The archived run used Windows, Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1,
Qiskit 2.6.3 and Aer 0.18.4. Omitting `--aer` runs 24 cases with the core
dependencies. The CSV records zero counts, seeds, physical scales, gate
parameters, reference, ideal and channel means, estimates and intervals.
Gate decompositions and seeded draws can vary by version. For each case
the driver checks the statevector against the inverse profile. It also
flags sample deviations larger than $S\sqrt{2\log(2\times10^9)/N}$
as a regression check, separate from the reported intervals.

- **Ideal** uses Qiskit's local StatevectorSampler. **Flips** reuses
  those draws and independently flips the one output bit with probability
  $p=0.02$. This multiplies the mean by $1-2p$.
- **Aer** compiles to `u` and `cx` at optimization level 1 with compiler
  seed 17. The synthetic [depolarizing channels](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.depolarizing_error.html)
  mix the affected qubits with the maximally mixed state with weights
  0.001 and 0.01 after each respective gate. A symmetric [readout error](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.ReadoutError.html)
  flips the measured bit with probability 0.02. The study computes the
  predicted mean by applying the channels to a density matrix gate by
  gate and then accounting for assignment flips. The simulation uses
  no device calibration, thermal model or correlated noise.

```python
from qtransient.noise import aer_sampler

sampler, pm = aer_sampler(one_qubit_error=0.001, two_qubit_error=0.01,
                          readout_error=0.02, seed=17)
compiled = plan.compile(pm)
print(compiled.circuit.depth(), compiled.circuit.count_ops())
r = compiled.run(sampler=sampler, shots=4096)
print(r.value, r.ci95)
```

The optional `readout_error` on `run` adds another flip channel. Leave it
at zero if the sampler already models the desired readout process.

## Using a backend

The [offline backend example](../examples/readout_backend.py) routes the
five-qubit circuit onto a six-qubit line with
[GenericBackendV2](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.providers.fake_provider.GenericBackendV2)
and [BackendSamplerV2](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.primitives.BackendSamplerV2).
With noise information disabled it can warn about missing calibration
properties, or fall back to a local basic simulator without Aer.

For a provider target, supply a backend to `compile_for_backend(plan, backend)`
from that example. Inspect the returned circuit, its layout, depth, two-qubit
gates and single classical register `meas`. Compilation submits no job.
Use the same target for a provider-supplied V2 sampler. Calling
`compiled.run(sampler=sampler, shots=...)` submits once and waits. A
remote sampler may incur charges. Account access, job limits and device
settings stay with the caller. No physical processor was used in this study.

For a job managed separately, recover the same estimate from its one-bit
counts. Preserve the original plan, qubit layout, seed or job identifier,
and backend calibration details with your results.

```python
# For an existing V2 job with one circuit and one parameter setting
counts = job.result()[0].data.meas.get_int_counts()
estimate = plan.from_counts(counts.get(0, 0), counts.get(1, 0))
print(estimate.value, estimate.ci95)
```
