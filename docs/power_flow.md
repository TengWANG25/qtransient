# Power flow across four network sizes

This earlier study uses positive definite HHL. For the signed solver,
see the [v0.8 comparison](large_networks.md), which includes the
indefinite DC system of case300 and hybrid AC Newton solves.

Use the sparse Newton solver as a classical AC reference. Use the DC and
fast decoupled interfaces for experiments with approximate linear solvers.

```python
from pypower.api import case300
from qtransient import powerflow as pf

case = pf.from_ppc(case300(), "case300")
result = pf.newton_power_flow(case, tol=1e-10)
print(result.converged, result.iterations, result.mismatch[-1])
```

Install the test extra and run `python examples/power_flow_study.py --out benchmark-run`.
The [driver](../examples/power_flow_study.py) checks the classical AC result
against PYPOWER's Newton power flow. It then separately compares DC analytic
HHL against DC sparse LU. See the [full table](../benchmarks/power_flow.csv).

| PYPOWER case | AC Newton steps | DC HHL | DC HHL with diagonal scaling |
| --- | ---: | --- | --- |
| 14 | 3 | Passed | Passed |
| 57 | 3 | Passed | Passed |
| 118 | 3 | Passed | Missed tolerance |
| 300 | 5 | Indefinite | Indefinite |

All four AC cases started from the supplied voltages with online generator
setpoints at reference and PV buses. The Newton tolerance was 1e-10 per
unit. Maximum voltage magnitude and wrapped angle differences from
PYPOWER were below 1e-9 per unit and
1e-7 degrees, respectively. Generator reactive limits are disabled. Active
network losses include shunts. A MATPOWER type-4 bus contributes no injection,
shunt or incident branch. Its output slot is retained for indexing, and
its voltage is outside the solved system.

The DC study uses 12 clock qubits and up to four inner refinements. A pass
requires maximum non-reference active power mismatch below 1e-8 per unit.
For case118 scaling reduced the condition number from about 2,896 to 597
but left a 0.0145 per unit mismatch. The reduced DC matrix of case300 has
a minimum eigenvalue of approximately -1.398. Its mixed-sign spectrum
precludes the original positive definite HHL encoding. The driver skips
both quantum runs and retains the classical result.

## Preparing an AC case

Use `pf.load_matpower("case118.m")` for literal MATPOWER version 2 data. The
parser never executes MATLAB. It rejects indexed writes and repeated
assignments to the required fields. For scripts that calculate or convert
values, use `pf.from_ppc` with evaluated data. Case files are not bundled.
`pf.load_psse_raw("grid.raw")` reads a [PSS/E file](psse.md), and
`pf.to_circuit` turns a case into a [circuit with three phases](case_to_circuit.md).

Use integer bus identifiers and MATPOWER types 1 (PQ), 2 (PV), 3 (reference)
and 4 (isolated). A generator at a PQ bus contributes its scheduled power.
Its voltage target does not override the initial bus magnitude.

Each connected island of active buses needs a reference. If an island has
no reference bus with an online generator, the solver promotes its first
PV bus with an online generator, in input order. If neither exists, the
solver raises `ValueError` even when the initial mismatch is zero. Mark
an intentionally excluded bus as type 4.

With `flat_start=True`, both AC methods initialize PQ magnitudes at 1 pu
and free angles at the first reference angle in each island. All prescribed
reference angles are retained. Fast decoupled AC stops with
`converged=False` if a proposed magnitude is zero or negative. Check
`converged` before using the result. The [regression tests](../tests/test_powerflow_regressions.py)
include a two-bus example with its reference shifted by 180 degrees.

## Newton equations

The implementation follows the polar power balance described in the
[MATPOWER manual, section 4.1](https://matpower.app/manual/matpower/ACPowerFlow.html).
For voltages $v$ and current $i=Yv$, power is $S=v\odot\overline{i}$.
Differentiate it using $dS=\mathrm{diag}(\overline i)dv+
\mathrm{diag}(v)\overline{Ydv}$. Angle changes give
$dv=j\mathrm{diag}(v)d\theta$, and magnitude changes give
$dv=\mathrm{diag}(v/|v|)d|v|$. See the
[polar derivative formulas](https://matpower.org/docs/ref/matpower7.1/lib/dSbus_dV.html)
and [Newton residual definition](https://matpower.org/docs/ref/matpower7.1/lib/newtonpf.html).

Keep the active equations at PV and PQ buses and reactive equations at PQ
buses. Each iteration factors the resulting generally nonsymmetric Jacobian
using sparse LU and tests a full correction, then up to 12 halvings. A step
must keep PQ voltage magnitudes positive and decrease the largest absolute
imbalance. A failed search returns the last accepted state with
`converged=False`. Inspect `result.solver["stop"]`. Fast decoupled AC uses
voltage-scaled mismatches, so residual histories have different meanings.
