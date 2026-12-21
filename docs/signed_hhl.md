# Solving systems with both signs of eigenvalue

The original `HHLSolver` expects a real symmetric positive definite
matrix. A negative eigenvalue makes that encoding unsuitable. The
[300-bus DC case](large_networks.md) is an example. The separate
[SignedHHLSolver](../src/qtransient/linsolve/signed_hhl.py) resolves
positive and negative phases on the same clock. It accepts real symmetric
matrices that pass a numerical nonsingularity check.

```python
import numpy as np
from qtransient import SignedHHLSolver

A = np.diag([-3.0, 1.0])
for mode in ("analytic", "circuit"):
    solver = SignedHHLSolver(clock_qubits=3, mode=mode)
    solver.prepare(A)
    x = solver.solve([1.0, 1.0])
    np.testing.assert_allclose(x, [-1/3, 1.0], atol=1e-10)
    print(mode, x, solver.info()["expected_postselection_attempts"])
```

The eigenvalues lie exactly on this clock. The success probability is
$(1/9+1)/2=5/9$, giving 1.8 expected attempts per accepted state.
Measuring every entry of the solution would require additional work.

## Clock convention and derivation

The solver uses phase estimation, a reciprocal rotation and inverse
phase estimation as in [Harrow, Hassidim and Lloyd, pp. 2–3](https://arxiv.org/pdf/0811.3171#page=2).
The following finite grid, clipping rule and evaluation formula describe
this package's implementation.

Scale the matrix by its spectral radius. Pad unused coordinates with +1
in these units and zero the corresponding current or mismatch entries.
For $m$ clock qubits set $N=2^m$ and $L=N/2-1$. Evolution time
$2\pi L/N$ sends a scaled eigenvalue $x$ to a phase of $Lx/N$ turns.
Read raw bins $1,\ldots,L$ as positive integers and
$N-L,\ldots,N-1$ as negative integers by subtracting $N$.
The zero and half-turn bins have zero amplitude because neither has
an unambiguous nonzero sign. For signed bin $k$ use the amplitude

$$
a_k=\operatorname{sgn}(k)\min(1, CL/|k|).
$$

The default $C=\max(1,\lfloor L/\kappa\rfloor)/L$ uses the
spectral condition number $\kappa$. A clock with $L<\kappa$ cannot
place the smallest magnitude at a nonzero grid point. The solver warns
and records `clock_resolved=False`. Resolving this scale is insufficient
by itself to guarantee a given residual.

For positive $x$ let $r=Lx$. The probability of a phase-estimation
outcome $k$ is the squared Fourier sum

$$
P_k(r)=\frac{\sin^2(\pi(r-k))}{N^2\sin^2(\pi(r-k)/N)}.
$$

After uncomputing the clock, the amplitude on the accepted branch is
$f(x)=\sum_{k=1}^L a_k(P_k-P_{-k})$. The analytic implementation uses
the difference-of-squares identity to combine opposite bins before
summation. With $u=\pi r/N$ and $v=\pi k/N$,

$$
P_k-P_{-k}=\left(\frac{\sin(\pi r)}{N\sin(u-v)\sin(u+v)}\right)^2
\sin(2u)\sin(2v).
$$

At integer $r$ the corresponding bin is exact. Negative inputs use
$f(-x)=-f(x)$. The existing solver recovers the solution magnitude
by least squares and optionally refines the residual. The
[tests](../tests/test_signed_hhl.py) check this expression against a
direct sum and Qiskit statevectors, including negative definite,
mixed-sign and padded systems.

## Nonsymmetric Newton matrices

For a real nonsymmetric square matrix $J$, the
[dilation wrapper](../src/qtransient/linsolve/dilation.py) implements
[Harrow et al., Eq. (1)](https://arxiv.org/pdf/0811.3171#page=2).

$$
\begin{bmatrix}0&J\\J^T&0\end{bmatrix}
\begin{bmatrix}y\\x\end{bmatrix}=
\begin{bmatrix}b\\0\end{bmatrix}.
$$

If $J$ is invertible, the bottom equation forces $y=0$ and the top
gives $Jx=b$. A singular value decomposition pairs each singular value
with its negative in the enlarged spectrum. This doubles the dimension
while preserving the 2-norm condition number. For a large problem,
apply classical elimination first and dilate the smaller system.

```python
import qtransient as qt

case = qt.powerflow.grid_case(16, 16)
inner = qt.DilationSolver(qt.SignedHHLSolver(12, refine_iters=4))
run = qt.powerflow.newton_power_flow(case, solver=qt.SchurSolver(inner, size=8))
print(run.converged, run.mismatch[-1], run.solver["dilated_size"])
```

## Computational limits

Signed HHL defaults to five system qubits. Analytic mode accepts 2–20
clock qubits. For padded dimension $d$, it diagonalizes a dense matrix,
stores a dense $d$ by $d$ solution map and evaluates $O(d2^m)$ phase
terms. The clock work arrays scale as $O(2^m)$. A subsequent ideal map
application costs $O(d^2)$. The circuit builder is limited to 14 total
qubits including the rotation ancilla. It implements $2^m-2$ logical
controlled rotations per call before gate synthesis. The [resource
table](../benchmarks/large_networks.csv) estimates one complex128
statevector as $16\times 2^{q+m+1}$ bytes with $q$ system qubits.
Analytic runs never allocate that statevector. Actual device depth,
state loading, repetitions for full readout and error correction are
outside this estimate.

The [signed voltage experiment](readout.md) from v0.7 addresses a
different sign. It measures one signed output component for a positive
definite system. The signed clock here encodes matrix eigenvalues.
This study uses ideal solution readout throughout.
