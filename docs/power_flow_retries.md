# Retrying power flow at the original clock width

The [original experiment](large_networks.md) met the 10⁻⁸ pu target in 63 of
72 configurations. Eight DC configurations and one AC configuration missed
it. All nine passed in a **separate simulation** with row scaling and more
residual corrections. The original [72 rows](../benchmarks/large_networks.csv)
remain unchanged.

## Try the hardest DC example

```python
from pypower import api as pp
import qtransient as qt

case = qt.powerflow.from_ppc(pp.case300(), "case300")
hhl = qt.SignedHHLSolver(clock_qubits=12, max_qubits=9, refine_iters=64)
solver = qt.DiagonalScaling(hhl, mode="row_max")
run = qt.powerflow.dc_power_flow(case, solver=solver, tol=1e-8)
print(run.converged, run.mismatch[-1], run.solver["quantum_calls"])
```

On this 299-variable system the initial unscaled, four-correction run
had a 0.143 pu mismatch. The example above used 56 ideal HHL applications
and reached 6.63 × 10⁻¹¹ pu. Scaling reduced the estimated condition number
from about 105,980 to 6,553. That still exceeds the 2,047 positive levels
of a 12-qubit signed clock. The warning is expected. Clock resolution
alone cannot establish convergence.

## What each comparison changes

[The driver](../examples/retry_power_flow.py) reruns all 72 configurations
and starts three new solves for every miss. It keeps the input data,
clock width, number of retained variables and initial voltages fixed.
The calculation uses the same 10⁻⁸ pu tolerance and the same cap of ten
Newton steps for AC. Each retry starts from the original case and receives
no previous solution. No failed direct solve is replaced by LU.

For row scaling, form $D_{ii}=1/\sqrt{\max_j |A_{ij}|}$, solve
$DADy=Db$, and return $x=Dy$. This one pass works with zero or negative
diagonal entries when every row has a nonzero coefficient. The default
`DiagonalScaling(solver)` still requires a positive diagonal. For hybrid
runs, sparse LU first eliminates all but eight variables. Scaling acts on
the Schur complement before symmetric dilation for AC. Each Newton
iteration prepares a fresh system.

The correction limit controls the number of residual solves after the
initial HHL application. The solver can stop earlier when the relative
residual of the inner system reaches 10⁻¹². That internal criterion alone
does not establish the accuracy of the original bus equations.

| Settings on the nine misses | Passed | HHL calls | Estimated postselection attempts |
| --- | ---: | ---: | ---: |
| Original, up to 4 corrections | 0/9 | 90 | 103,822 |
| Row scaling, up to 4 corrections | 8/9 | 64 | 191,460 |
| No scaling, up to 64 corrections | 8/9 | 504 | 193,340 |
| Row scaling, up to 64 corrections | 9/9 | 146 | 194,852 |

Totals cover each separate group of nine rows in the [trial data](../benchmarks/power_flow_retries.csv).
A policy that first runs the original settings and retries just these nine
with both changes spends 90 + 146 = 236 HHL calls on the nine configurations.
The controls are additional experiments. For the direct 18-clock case300 run,
scaling with 64 corrections reduced calls from five to four but increased
estimated attempts from about 10,096 to 168,085. More accuracy can cost more
even when fewer calls suffice.

HHL here uses a classically computed dense eigensystem and ideal solution
readout. Expected attempts sum inverse postselection probabilities. They
exclude full-vector readout, preprocessing and other classical work.
These results establish neither a hardware measurement nor a speedup.

## How to check a result

- A pass requires the solver to report convergence and both the solver
  mismatch and the [independent bus check](../examples/check_balance.py)
  to be strictly below 10⁻⁸ pu. The latter reconstructs terminal powers
  from the original branch, tap, shift, shunt and generator records.
  It checks active power at PQ and PV buses and, for AC, reactive power at
  PQ buses. The study uses connected cases with explicit bus roles and
  disables generator reactive limits.
- For the combined retries, the largest independently reconstructed
  imbalance was 6.63 × 10⁻¹¹ pu. The largest wrapped angle difference from
  full LU was 5.42 × 10⁻⁹ degrees. The AC voltage magnitude difference
  was below 10⁻¹³ pu. The original study cross-checks LU against PYPOWER
  on the supplied test cases. The synthetic networks already passed.
- The 64-correction setting was selected while investigating these misses.
  To check how it transfers, we also applied the same rule to PYPOWER
  `case24_ieee_rts`, `case30` and `case39`. The [additional results](../benchmarks/additional_power_flows.csv)
  contain 27 initial configurations and six retries. The original settings
  passed 25. Only six-clock hybrid DC on case30 and case39 missed. Increasing
  the correction limit recovered both, with or without scaling. Scaling alone
  recovered neither. These three networks do not establish a universal rule.

## Reproduce the comparison

From the source tree with Python 3.10 or later, run

```bash
python -m pip install ".[test]"
python examples/retry_power_flow.py --check --out benchmark-run
```

The two CSV files record each method and attempt separately. `--check`
compares the 72 baseline identifiers and outcomes with the original archive.
It requires the combined retries to meet both power checks and agree with
LU within 10⁻⁵ degrees and 10⁻⁷ pu in magnitude. The two single-change
controls and the three additional networks retain their measured outcomes.
Expect warnings about under-resolved clock registers. The archived runs used
Python 3.12, NumPy, SciPy, PYPOWER and Qiskit on Windows with one BLAS thread.
