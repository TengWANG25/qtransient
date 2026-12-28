# Voltage error bounds with switching

This is a derivation for the backward Euler model implemented in
[`switching.py`](../src/qtransient/switching.py). It gives a sufficient
bound on the error from approximate linear solves. The reference solves
the **same discrete equations** exactly at every step. It has the same
schedule, prescribed source values, initial state and positive step widths.
A separate [ngspice comparison](spice.md) checks time integration and modeling.

## Assumptions

Only passive resistor values and connections may change. Each connected
component of the stamped circuit must have a path to ground or a prescribed
voltage. Ideal voltage nodes are eliminated. The inductance matrix is constant, symmetric and positive definite.
It may include [mutual terms](mutual.md). Capacitances are positive,
constant and uncoupled. Event times are prescribed in advance.
Both trajectories start from the same zero-energy state. The inequalities
assume exact arithmetic for the residual, gains and history updates.
Floating-point roundoff is outside this guarantee.

## Step equations

Write $A_L,A_C$ for the oriented branch incidence matrices restricted to
unknown nodes, with $L$ the inductance matrix and $C$ the diagonal matrix of capacitances.
Let $G_R$ include all conducting resistors and source series conductances.
For an interval of width $h$, define

$$
G_D=A_L hL^{-1}A_L^T + A_C(C/h)A_C^T,\qquad G=G_R+G_D.
$$

Let $e$ be the error in unknown nodal voltage, $p$ the inductor current
error and $q$ the capacitor voltage error. A superscript $-$ denotes the
previous sample. The residual $r=G\hat v-\hat b$ uses the approximate
trajectory's own history. Subtracting the exact equations gives

$$
p=p^- + hL^{-1}A_L^T e,\qquad q=A_C^T e,
$$

$$
G e = r-A_L p^- + A_C (C/h)q^-.
$$

The signs follow from currents directed from the first terminal to the
second. Prescribed voltages cancel. Recomputing the capacitor history
with the new $h$ preserves $q^-$ at a step change.

## Bounding the state carried into the next step

Define the weighted state $s=(L^{1/2}p,C^{1/2}q)$. Its squared norm is
twice the energy in the error variables. Split each linear update into
the response to the previous state with $r=0$ and the response to $r$
with the previous state set to zero.

For the first response, multiply the current balance by $2h e^T$ and use
$2a^T(a-b)=\Vert a\Vert_2^2-\Vert b\Vert_2^2+\Vert a-b\Vert_2^2$. This gives

$$
\Vert s\Vert_2^2-\Vert s^-\Vert_2^2 + \Vert s-s^-\Vert_2^2 + 2h e^T G_R e = 0.
$$

Thus the previous error cannot grow in this norm. For the second response,
$e=G^{-1}r$ and

$$
\Vert s\Vert_2^2 = h e^T G_D e
\le h r^T G^{-1}r
\le h \mathbf{1}^T |G^{-1}|\mathbf{1}\thinspace\Vert r\Vert_\infty^2.
$$

The final inequality applies the triangle inequality entry by entry. The
vertical bars denote entrywise absolute value. Magnetic coupling can give
$G^{-1}$ negative entries, so dropping those bars can underestimate error.

For **uncoupled** branches the absolute values can be omitted. In that
case a nonnegative injection cannot yield a negative minimum voltage. At such a minimum all outgoing branch currents
would be nonpositive. Current balance would force each neighbor to share
the minimum, contradicting the path to a fixed zero-error node. Applying
this argument to each basis injection shows that $G^{-1}$ has nonnegative
entries.

The triangle inequality now propagates the norm across the entire schedule.
With $a_j=\sqrt{h_j\mathbf{1}^T |G_j^{-1}|\mathbf{1}}$ and
$\rho_k=\max_{1\le j\le k}\Vert r_j\Vert_\infty$,

$$
\Vert s_k\Vert_2 \le \sum_{j=1}^k a_j\Vert r_j\Vert_\infty
\le \rho_k\sum_{j=1}^k a_j.
$$

The sum runs through switching boundaries. For a lone capacitor driven
by a constant residual, the voltage error grows as $t\thinspace r/C$. Resetting
the accumulated state at a switch or summing squared increments would
miss this coherent accumulation.

## Turning the bound into a stopping rule

For monitored node $m$ let $z_k=G_k^{-T}u_m$, where $u_m$ is its unit
vector. Apply the triangle inequality to the direct term $z_k^T r_k$ and
Cauchy–Schwarz to the two history terms in the step equation. The result is

$$
|e_{m,k}|\le g_k\rho_k,\qquad
g_k=\Vert z_k\Vert_1+
\sqrt{z_k^T G_{D,k} z_k/h_k}\sum_{j<k}a_j.
$$

`switched_voltage_gain` returns $g_k$ in ohms as `step_ohm` with a leading
zero. Each constant-matrix segment needs a classical sparse LU factorization
and one solve for $z$. Without coupling, one additional solve gives
$G^{-1}\mathbf{1}$. With mutual inductance and $n$ unknowns, $n$ additional
solves yield columns of the inverse one at a time. The calculation sums
their absolute entries as it goes. This work adds to solver cost.

`simulate_switched` uses the uniform current limit
$\mathrm{atol}_V/\max_k g_k$ and checks residuals in the original units
even with diagonal scaling. `result.accuracy.met` means every step met
that sufficient limit. `error_bound_v` is $\max_k g_k\rho_k$. A missed
limit can still leave a small measured voltage error. The bound can be
conservative over many steps because it allows errors to reinforce one
another and discards dissipation.

[The regression tests](../tests/test_switched_bound.py) exercise the
capacitor equality case, inductor memory and a dense impulse-response
calculation independent of the gain implementation. [The fault
study](../benchmarks/fault_clearing.csv) compares four simulated HHL
configurations with sparse LU.
