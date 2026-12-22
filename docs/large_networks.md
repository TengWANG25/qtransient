# Power flow through 16,384 buses

How much of a large network can a small simulated quantum solver handle?
In the [72 recorded cases](../benchmarks/large_networks.csv), a hybrid
method kept eight unknowns for signed HHL and eliminated the rest with
classical sparse LU. With 12 clock qubits it met the power balance target
on all eight networks for both DC and AC. **Full sparse LU had the shortest
median runtime in every comparison.**

## Try DC and AC on the same grid

```python
import qtransient as qt

case = qt.powerflow.grid_case(128, 128)
dc_solver = qt.SchurSolver(qt.SignedHHLSolver(12, refine_iters=4), size=8)
dc = qt.powerflow.dc_power_flow(case, solver=dc_solver, tol=1e-8)

inner = qt.DilationSolver(qt.SignedHHLSolver(12, refine_iters=4))
ac_solver = qt.SchurSolver(inner, size=8)
ac = qt.powerflow.newton_power_flow(case, solver=ac_solver, tol=1e-8, max_iter=10)

for run in (dc, ac):
    info = run.solver
    print(run.method, run.converged, run.mismatch[-1])
    print(info["eliminated_size"], info["total_qubits"], info["quantum_calls"])
```

DC solves once for the non-reference bus angles. The AC Newton method
also solves for voltage magnitudes at PQ buses and prepares a new
Jacobian at each iteration. Its reduced matrix is generally nonsymmetric.
The [dilation wrapper](../src/qtransient/linsolve/dilation.py) turns that
eight-variable system into a symmetric system of order 16. See
[signed HHL](signed_hhl.md) for the phase grid and circuit.

Omit `solver` for full sparse LU or use `qt.SchurSolver(qt.LUSolver(), size=8)`
to isolate the effect of elimination. On a small system, pass the inner
solver directly to skip elimination. Analytic HHL still builds a dense
eigensystem and inverse map. The study limits direct HHL to the four
PYPOWER DC cases and the 14-bus AC case.

A [separate retry study](power_flow_retries.md) revisits all nine misses
with row scaling and more inner corrections at the original clock widths.
It records successful and failed controls and checks the returned voltages
against the original bus equations.

## What the classical work costs

These [128 by 128 mesh results](../benchmarks/large_networks.csv) use
12 clock qubits, up to four inner corrections per linear solve and ideal
readout. The mesh has 32,512 branches.

| Quantity | DC | AC Newton |
| --- | ---: | ---: |
| Full linear system order | 16,383 | 24,575 |
| Unknowns eliminated per system | 16,375 | 24,567 |
| Sparse LU factorizations | 1 | 4 |
| Eliminated block solves for setup | 8 | 32 |
| Eliminated block solves during solution | 2 | 8 |
| Largest eliminated L and U arrays, bytes | 13,253,104 | 27,956,096 |
| Modeled circuit qubits | 16 | 17 |
| Logical HHL calls including corrections | 5 | 20 |
| Final mismatch, pu | 5.69e-16 | 1.58e-10 |
| Full sparse LU median, ms | 58.81 | 417.14 |
| Schur with LU median, ms | 68.55 | 455.85 |
| Schur with signed HHL median, ms | 70.42 | 542.42 |

The eight-by-eight Schur matrix takes 512 bytes. The DC elimination
alone stored more factor data than full DC LU, which used 12,302,552
bytes. Removing variables can change the sparsity of the factors.
[Tutorial 8](../notebooks/08_scaling.ipynb) varies grid size and lets
you change the retained count.

## Which configurations passed?

The [study driver](../examples/large_networks.py) combines PYPOWER
`case14`, `case57`, `case118` and `case300` with [synthetic square
meshes](synthetic.md) of side 16, 32, 64 and 128. The meshes use repeated
local generation and demand patterns. Results on those regular grids
alone give little information about more varied networks.

| CSV method | DC passes | AC passes | Missed cases |
| --- | ---: | ---: | --- |
| `lu` | 8/8 | 8/8 | None |
| `schur_lu` | 8/8 | 8/8 | None |
| `schur_hhl_6` | 4/8 | 7/8 | All four PYPOWER DC cases and AC case300 |
| `schur_hhl_12` | 8/8 | 8/8 | None |
| `direct_12` | 1/4 | 1/1 | DC case57, case118 and case300 |
| `direct_18_r4` | 0/1 | — | DC case300 |
| `direct_18_r8` | 1/1 | — | None |
| `direct_19_r4` | 1/1 | — | None |

The number after `hhl` or `direct` is the clock width. All HHL runs
allow four inner residual corrections except `direct_18_r8`, which allows
eight. A dash indicates an untested combination.

The full 299-variable DC matrix of case300 has one negative eigenvalue
and a condition number near 105,980. Direct signed HHL with 12 clock
qubits missed by a wide margin, with mismatch 0.143 pu. Even with 18
clock qubits and four corrections, the mismatch was 8.49e-8 pu. Increasing
the correction limit to eight brought it to 1.97e-12 pu. With the same
network, the eight-variable Schur matrix had no negative eigenvalues
and a condition number of 41.17. Its 12-clock mismatch was 1.65e-13 pu.
That change in difficulty came with a classical factorization of order 291.

### How the study checks the answer

- A pass requires `mismatch_pu` strictly below 1e-8. [DC](../src/qtransient/powerflow/solve.py)
  checks the largest absolute active power mismatch at non-reference buses.
  [AC](../src/qtransient/powerflow/newton.py) checks active mismatch at PV
  and PQ buses and reactive mismatch at PQ buses in the original nonlinear
  equations. Newton starts from case voltages with generator setpoints,
  uses backtracking and allows ten steps. Generator Q limits are disabled.
- The driver checks full LU against PYPOWER DC and AC Newton on the
  four supplied cases, allowing 1e-6 degrees in angle and 1e-8 pu in
  magnitude. On synthetic meshes it checks DC against the constructed
  angles within 1e-8 degrees. The large synthetic AC reference is
  qtransient's converged sparse Newton solution. A [separate test](../tests/test_synthetic.py)
  compares a smaller 5 by 8 AC mesh against PYPOWER.
- `angle_error_deg` and `vm_error_pu` give maximum differences from
  full LU, with wrapped angle differences and magnitudes only for AC.
  The driver requires convergence and agreement within 1e-5 degrees
  and 1e-7 pu for `schur_lu`, `schur_hhl_12`, `direct_18_r8` and
  `direct_19_r4`. It keeps failed exploratory cases in the table.

## Choosing a partition

For $Ax=b$, call the eliminated indices $E$ and the retained indices $R$.
The [Schur solver](../src/qtransient/linsolve/schur.py) factors $A_{EE}$
and uses its solves to form the following equations.

$$
S=A_{RR}-A_{RE}A_{EE}^{-1}A_{ER},
\qquad Sx_R=b_R-A_{RE}A_{EE}^{-1}b_E.
$$

The implementation builds $S$ one column at a time and recovers
$x_E$ by solving $A_{EE}x_E=b_E-A_{ER}x_R$. It never constructs an
explicit inverse. The default selection spaces the retained indices
evenly across the linear system, rounding down. You can override it
with `indices=[...]` in the desired order. These zero-based positions
follow the solver's unknowns. DC orders PV then PQ angles. Newton
appends the PQ magnitudes. External bus numbers may differ.

A singular eliminated block causes preparation to fail even if the
full matrix is invertible. A poorly chosen pivot can also magnify
roundoff. For a standalone solve, check the original equations with
a normwise backward error, as in [Grigori, Demmel and Xiang, Eq. 3.16](https://netlib.org/lapack/lawnspdf/lawn226.pdf#page=16).

```python
import numpy as np
import qtransient as qt

A = np.array([[2.0**-54, 1.0], [1.0, 1.0]])
b = np.array([1.0, 2.0])
for retained in (1, 0):
    solver = qt.SchurSolver(qt.LUSolver(), indices=[retained])
    solver.prepare(A)
    x = solver.solve(b)
    scale = np.linalg.norm(A, 1) * np.linalg.norm(x, 1) + np.linalg.norm(b, 1)
    print(retained, x, np.linalg.norm(b - A @ x, 1) / scale)
```

In this double-precision example, retaining index 1 forces elimination
on the tiny first diagonal entry. The computed backward error is about
0.111. Retaining index 0 gives zero to working precision. Both reduced
systems use LU. Check the full mismatch and compare against a reference
before interpreting small reduced residuals.

## Reading the resource columns

- `matrix_size` is the original order. `retained_size` and
  `eliminated_size` describe the partition. `dilated_size` is the
  augmented order before padding. `kappa` and `negative_eigenvalues`
  refer to the matrix encoded by HHL.
- `factorizations` counts LU factorizations, including reduced LU.
  `setup_rhs` and `solve_rhs` count right-hand sides solved with the
  eliminated factors. `factor_nnz` and `factor_bytes` cover the stored
  L and U entries and their value, index and pointer arrays for the full
  LU or the eliminated block. Schur rows omit any inner LU storage.
  `schur_bytes` measures the dense reduced matrix. These figures
  exclude temporary arrays and solver workspaces.
- `clock_resolved` tests whether the signed levels per sign cover
  `kappa`. It cannot predict convergence by itself. `refine_iters`
  caps corrections per HHL solve. `quantum_calls` counts applications
  of the analytic map, and `expected_postselection_attempts` sums
  reciprocal success probabilities for one accepted sample per call.
  Full vector readout would require additional work.
- `total_qubits` includes the system, clock and ancilla.
  `rotations_per_call` counts controlled rotations before decomposition.
  `map_bytes` measures the cached real matrix. `statevector_bytes`
  estimates the space for one complex128 statevector of that width.
  The large runs use no statevector or quantum device.
- Newton sums work over attempted corrections, including any rejected
  step. It reports maxima for widths, storage, condition numbers and
  negative eigenvalue counts. Clock resolution must hold at every step.
  `iterations` counts accepted steps in AC and one solve in DC. Blank
  fields indicate unavailable or inapplicable metrics.

## Reproduce the study

From a checkout with the test extra installed, run the following command.
Warnings about under-resolved clocks are expected for some configurations.

```bash
python examples/large_networks.py --repeats 3 --out benchmark-run
```

The archived `median_s` is the median of three consecutive end-to-end
power flow calls per configuration. It includes matrix assembly,
solver preparation, solution and resource reporting. Case construction,
independent reference checks and CSV writing are outside the timer.
Other fields describe the final repetition.

The recorded run used Windows on an Intel Core Ultra 7 265K with
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, Python 3.12.10, NumPy 2.5.5,
SciPy 1.18.1, Qiskit 2.6.3 and PYPOWER 5.1.21. These short timings
describe a local classical simulation. They establish no quantum speedup.
