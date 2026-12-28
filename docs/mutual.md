# Magnetically coupled inductors

For a three-phase transformer use [`add_transformer`](transformer.md). It sets
up the coils below from the numbers of the nameplate.

Use `Circuit.add_mutual_inductance(first, second, mutual_h)` to specify
the **signed mutual inductance in henries** of two existing windings.
The first terminal of each inductor is the dot reference. A positive
value gives aiding flux for positive branch currents entering both dots.
Reversing one winding reverses the corresponding mutual signs for an
equivalent electrical model.

## An open secondary

```python
import numpy as np
import qtransient as qt
from qtransient.switching import simulate_switched

c = qt.Circuit("Two windings")
c.add_voltage_source("Vs", "in", "0", 3.0)
c.add_inductor("primary", "in", "0", 0.5)
c.add_inductor("secondary", "out", "0", 1.0)
c.add_mutual_inductance("primary", "secondary", 0.4)

fixed = qt.simulate(c, dt=0.01, t_end=0.1)
switched = simulate_switched(c, dt=0.01, t_end=0.1, events=[])
for run in (fixed, switched):
    np.testing.assert_allclose(run.i("secondary"), 0, atol=1e-12)
    np.testing.assert_allclose(run.v("out")[1:], 2.4)
```

The secondary has one grounded terminal and no external load. Its current
is zero. In this model the primary voltage is $L_1\thinspace di_1/dt$, and the
secondary voltage is $M\thinspace di_1/dt$. The ratio $M/L_1=0.8$ therefore predicts
2.4 V at each noninitial sample. Changing $M$ to −0.4 H reverses the
secondary voltage. Magnetic coupling does not provide a path to ground.
A completely floating secondary still needs a voltage reference.

## Specifying several windings

For each interacting pair, add one mutual term in either order.
Unspecified pairs have zero mutual inductance. If a design supplies a
dimensionless coupling coefficient $k_{ij}$, convert it using
$M_{ij}=k_{ij}\sqrt{L_i L_j}$. Each pair must satisfy $|k_{ij}|<1$.
For example, declaring three equal self inductances of 1 H and all three
mutual values of −0.5 H passes that pairwise check. The resulting matrix
maps $(1,1,1)^T$ to zero, so simulation and gain setup reject it.

Each connected group has a symmetric matrix $L$ with self inductances
on its diagonal and signed mutual inductances in both corresponding
off-diagonal positions. The compiler checks the whole group after all
pairs are declared. It normalizes the matrix to unit diagonal and rejects
it if its smallest eigenvalue is at most the largest eigenvalue times
the group size times machine epsilon. This model assumes constant,
positive definite inductance and linear, reciprocal coupling. It excludes
perfect coupling, saturation, hysteresis and core loss. Add winding
resistance separately as an electrical branch.

## Equations used by the package

The following derivation starts from $v=L\thinspace di/dt$ for the vectors of
oriented branch voltages and currents. For step width $h$, trapezoidal
integration gives

$$
i_k=i_{k-1}+\frac{h}{2}L^{-1}(v_k+v_{k-1}).
$$

The [switched integrator](switching.md) uses backward Euler,

$$
i_k=i_{k-1}+hL^{-1}v_k.
$$

Writing $B$ for the oriented branch incidence matrix and $Y$ for the
matrix multiplying $v_k$, the group contributes $B Y B^T$ to the nodal
matrix before prescribed voltages are eliminated. The implementation
uses dense Cholesky solves within each coupled group and sparse matrices
for the surrounding network. Large coupled groups can make an otherwise
sparse nodal system dense. The switched method recomputes the block at
each segment and preserves every winding current across events.

The [fixed-grid voltage gain](accuracy.md) uses the same symmetric blocks
in the adjoint recurrence. For the [switched gain](switched_accuracy.md),
mutual terms can give $G^{-1}$ negative entries. The implementation sums
the absolute entries of $G^{-1}$ by solving for each column in turn.
For $n$ unknown nodes, the coupled bound needs $n+1$ classical solves per
segment, including the solve for the monitored node. Both bounds address
linear-solver error for prescribed sources and events on the same time grid.

[Regression tests](../tests/test_mutual.py) check the open-secondary
ratio, a three-winding model solved directly in current coordinates,
opposite-sign residuals and scaled analytic HHL against sparse LU.
