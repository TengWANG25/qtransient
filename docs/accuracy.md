# Voltage error bounds for EMT runs

Choose an unknown node, a time grid and an absolute solver-error target in volts.
For a fixed circuit, `voltage_gain` computes how much a sequence of current
residuals can change that voltage. It needs no source samples. The adaptive
controller uses this gain to decide whether to correct each solve.

**Scope.** The reference is the exact solution of the same discrete equations
with identical sources and initial state. The bound excludes time discretization,
component modeling, input uncertainty and floating-point roundoff. A 1 mV
budget at one node says nothing directly about current error, peak timing or
voltages at other nodes. Test the time step separately against an analytical
solution or a finer grid.

## Using the controller

```python
import qtransient as qt

ckt = qt.Circuit("RLC")
ckt.add_voltage_source("V", "src", "0", qt.step(1))
ckt.add_resistor("R", "src", "a", 1)
ckt.add_inductor("L", "a", "out", 1e-3)
ckt.add_capacitor("C", "out", "0", 100e-6)

dt, end = 10e-6, 5e-3
gain = qt.voltage_gain(ckt, dt, end, "out")
print(gain.peak_ohm, gain.residual_limit_a(1e-3))

target = qt.VoltageTolerance("out", atol_v=1e-3, max_refinements=6, on_failure="raise")
run = qt.simulate(ckt, dt, end, solver=qt.HHLSolver(clock_qubits=6), accuracy=target)
ref = qt.simulate(ckt, dt, end)
report = run.accuracy
print(report.met, report.error_bound_v, run.max_error(ref, ["out"]))
print(report.refinements.sum(), run.solver["quantum_calls"])
```

The standalone gain calculation is optional. `simulate` computes its own gain
from the actual matrix, time step, output and rounded number of steps. Supplying
a tolerance opts into a classical sparse LU factorization and up to one
transpose solve per time step of the horizon, before stepping begins. For
this reason, the feature is useful for analysis even when plain LU is faster.
The cost appears under `run.solver["gain_time_s"]` and in `run.wall_time`.

At each step the controller checks the maximum absolute current imbalance.
If necessary it solves for the negative residual and adds the correction. It
stops when the limit is met, the correction cap is reached, or the next
correction fails to reduce the residual 2-norm while still outside the limit.
It discards a stalled correction. The count includes all attempted corrections.
Use `refine_iters=0` on the solver to keep one correction loop.

- `run.residual_inf_a` contains the maximum absolute current residual at each
  sample in amperes. `run.residual` is the relative 2-norm for comparison.
- `report.met` means every step satisfied the sufficient current limit.
  `report.unmet_steps` indexes `run.t`. A miss leaves the voltage target
  unconfirmed. The actual error may still be smaller than requested.
- `on_failure="warn"`, the default, warns once and retains the trajectory.
  `"raise"` stops before updating the history at the first missed step.
- `report.error_bound_v` uses the largest measured current residual in the
  run. `report.gain.lag_ohm` stores the absolute row sum for each lag,
  beginning at lag zero. `report.refinements` aligns with `run.t`, including
  the initial sample, which needs none.

## Derivation for the discrete model

This is a derivation for the implementation in [emt.py](../src/qtransient/emt.py)
and [accuracy.py](../src/qtransient/accuracy.py). The starting point is the
companion-model nodal equation in Dommel's method. For background on residual
correction in quantum EMT, see [Zhou, Feng and Zhang, 2021, Section III-B, Eq. (11) and Fig. 8](https://par.nsf.gov/servlets/purl/10267290#page=2).
The gain calculation below is specific to this implementation.

Let $G$ be the reduced nodal conductance and $R=G^{-1}$. Let $D$ contain the
oriented incidence columns of the dynamic branches on the unknown rows.
The symmetric matrix $g$ contains the companion conductances. It is
diagonal for independent branches. A [group of coupled inductors](mutual.md)
contributes a block $(\Delta t/2)L^{-1}$. The diagonal matrix $S$ has signs
$+1$ for inductors and $-1$ for capacitors. Every coupled block acts on
inductors alone, so $S$ and $g$ commute. At step $k$, write
$r_k=G\hat v_k-\hat b_k$ for the residual of the approximate solve. Define
$e_k$ as its voltage error and $h_k$ as the error in the branch history
entering that step. Identical initial conditions give $h_1=0$.

Subtract the two nodal equations and the two trapezoidal history updates.

$$
e_k=R(r_k-Dh_k),\qquad
h_{k+1}=S(h_k+2gD^{\mathsf{T}}e_k).
$$

For the selected unit vector $u$, set

$$
A=S(I-2gD^{\mathsf{T}}RD),\quad B=2SgD^{\mathsf{T}}R,\quad
C=-u^{\mathsf{T}}RD,\quad F=u^{\mathsf{T}}R.
$$

The scalar voltage error is a convolution of the signed nodal residuals
with row vectors $H_0=F$ and $H_j=CA^{j-1}B$ for $j\ge1$.
For $N$ solves, the triangle inequality gives

$$
\max_{1\le k\le N}|u^{\mathsf{T}}e_k|
\le \underbrace{\left(\sum_{j=0}^{N-1}\Vert H_j\Vert_1\right)}_{\Gamma_N\ \mathrm{in\ ohms}}
\max_{1\le k\le N}\Vert r_k\Vert_\infty.
$$

The controller therefore sets a uniform limit of $\varepsilon_V/\Gamma_N$
amperes. Arbitrary residuals can attain the bound by aligning their signs
with the coefficients at the final sample. Actual solver residuals need
not have those signs. The bound can be conservative. For two inexact
trajectories use the difference of their residuals or add their two bounds.

The code avoids forming $R$ or $A$. It solves $G^{\mathsf{T}}y_0=u$, starts
$z=-D^{\mathsf{T}}y_0$, and computes successive rows in transposed form.

$$
w=Sz,\qquad G^{\mathsf{T}}y_j=D(2gw),\qquad z\leftarrow w-D^{\mathsf{T}}y_j.
$$

Here $y_j=H_j^{\mathsf{T}}$. Only the norms are kept. Tests compare them
with independent current impulses and a mixed RLC example where a
sign-aligned sequence attains $25/9$ V at a residual limit of 1 A.
See [test_voltage_gain.py](../tests/test_voltage_gain.py).

## Stability and limitations

For passive fixed branches, $G-DgD^{\mathsf{T}}$ is positive semidefinite
because it contains the resistive contributions. With $X=G^{-1/2}Dg^{1/2}$,
this gives $XX^{\mathsf{T}}\preceq I$, hence $0\preceq X^{\mathsf{T}}X\preceq I$.
The scaled homogeneous update $g^{-1/2}Ag^{1/2}=S(I-2X^{\mathsf{T}}X)$ has
2-norm at most one. Thus with zero forcing, history errors cannot grow in
this weighted norm. Undamped modes can persist. For a single shunt capacitor
the gain is $(2N-1)/g$, which grows with the horizon. The finite-run bound
does not establish infinite-time stability of a solver with feedback.

The model assumes fixed topology and time step. Change either and the gain
must be recomputed. The implementation uses ordinary floating point and
cannot certify tolerances close to rounding error. No hardware runtime or
readout advantage is inferred.

## Measuring error propagation

```python
study = qt.compare_histories(ckt, dt, end, qt.HHLSolver(6), "out")
print(study.max_isolated_error_v, study.max_feedback_error_v)
```

The LU trajectory supplies identical reference right-hand sides to an
isolated sequence of candidate solves. A second pass feeds the candidate's
own branch histories back into the solver. Both passes use the same sampled
source values. A seeded stochastic solver starts anew in each pass, but
warm starts within a pass can still affect the result. The two errors are
maxima over time and can occur at different samples. Their ratio is a
case-specific diagnostic, distinct from the gain derived above. The LU
trace in this comparison includes the isolated solves in its elapsed time.
Use standalone simulations for timing.
