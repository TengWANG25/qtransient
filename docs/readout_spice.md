# Which voltage should the quantum circuit recover?

The five-qubit circuit recovers **+2/3 V** for the positive current ramp.
The continuous RC model gives **+0.747669 V** at the same instant. Almost
the entire 81.002 mV gap comes from integrating the first 100 µs in one
step. Reversing the ramp reverses both voltages.

This distinction matters when assessing a hardware experiment. Compare
the measured mean with the ideal circuit mean, the circuit mean with the
discrete solve, and the discrete solve with the continuous model. Each
comparison answers a different question.

## Reproduce the check

Install the [ngspice console executable](https://ngspice.sourceforge.io/download.html)
and run these commands from the source checkout.

```sh
python -m pip install -e ".[test]"
python examples/validate_readout.py --out benchmark-run
python -m pytest tests/test_readout_spice.py -q
```

The [driver](../examples/validate_readout.py) looks for `ngspice_con`
on Windows and `ngspice` elsewhere. Use `--ngspice PATH` to choose a
different console executable. The output directory contains two standalone
decks, `readout_positive.cir` and `readout_negative.cir`, plus
`readout_spice.csv`. To inspect a trace, run `ngspice -n -b readout_positive.cir`
from that directory with the appropriate executable. Each deck writes
time in seconds and node b voltage in volts to `trace.txt`.

The [archived CSV](../benchmarks/readout_spice.csv) used Windows,
Python 3.12.10, Qiskit 2.6.3, NumPy 2.5.5, SciPy 1.18.1 and ngspice 47.
The [tests](../tests/test_readout_spice.py) replay the circuit calculations
using stored ngspice endpoints. The live ngspice check runs when the console
executable is on `PATH`.

## Continuous reference derived for this example

Connect nodes a and b by 1 Ω. Each node has 2 Ω and 25 µF in parallel
to ground. Both capacitors start discharged. The current source from
ground to b ramps from zero to $I=\pm1$ A over $T=100$ µs. All four
observation grids end at $T$.

With $C=25$ µF, adding and subtracting the two nodal equations gives
modes $u_+=v_b+v_a$ and $u_-=v_b-v_a$. For conductances $g_+=0.5$ S
and $g_-=2.5$ S, respectively, each mode satisfies

$$
C\dot u_g + g u_g = I t/T,\qquad u_g(0)=0.
$$

Integrating with the factor $\exp(gt/C)$ and averaging the two modes gives

$$
u_g(T)=\frac{I}{g}\left[1-\frac{1-\exp(-x_g)}{x_g}\right],
\qquad x_g=\frac{gT}{C},
\qquad v_b(T)=\frac{u_+(T)+u_-(T)}{2}.
$$

An independently specified ngspice deck uses a piecewise linear source,
trapezoidal integration, zero initial capacitor voltages and a maximum
step of 20 ns. The driver reads the final sample directly. With
`reltol=1e-8`, `abstol=1e-12` and `vntol=1e-10` the endpoint differed
from the formula by **1.729 nV** in each run. The driver allows 100 nV
and rejects incomplete traces or excessive step sizes. See the
[ngspice 47 manual](https://ngspice.sourceforge.io/docs/ngspice-47-manual.pdf),
§4.1.4 on piecewise linear sources, §11.3.10 on transient analysis and
§13.5.107 on table output.

## Discrete voltage and circuit mean

For a step $h$, the [trapezoidal model](../src/qtransient/emt.py)
adds $2C/h$ to each diagonal of the conductance matrix. For $h=T$
the capacitor history vanishes and the system in SI units is

$$
\begin{bmatrix}2&-1\\-1&2\end{bmatrix}
\begin{bmatrix}v_a\\v_b\end{bmatrix}
=\begin{bmatrix}0\\I\end{bmatrix}.
$$

This gives the first-step target $v_b=2I/3$ in volts. Its scaled
eigenvalues $1/3$ and $1$ lie exactly on the two-qubit phase grid.
For the [signed readout](readout.md#derivation-for-this-implementation),
the scale is 1 V and the ideal probabilities of a zero are $5/6$ for
injection and $1/6$ for withdrawal.

On each finer grid, sparse LU supplies the full history up to the final
[voltage probe](../src/qtransient/probe.py). Only this last system enters
the quantum circuit. The driver removes the final measurement, computes
the zero probability on that wire using Qiskit's
[Statevector.probabilities](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector#probabilities)
and checks the scaled mean against the finite-clock formula within
$10^{-10}$ V. These are noiseless statevector simulations with no shot
sampling, physical device execution or feedback into later time steps.

All table entries are absolute differences in **mV** at 100 µs. Both
polarities give the same magnitudes to the precision shown. The two
clock sizes use five and nine logical qubits in total.

| Step (µs) | LU vs continuous | Circuit vs LU, 2 clock qubits | Circuit vs LU, 6 clock qubits |
| ---: | ---: | ---: | ---: |
| 100 | 81.002 | <0.001 | <0.001 |
| 50 | 8.440 | 53.325 | <0.001 |
| 25 | 2.866 | 39.335 | <0.001 |
| 12.5 | 0.709 | 18.093 | 3.888 |

Halving the step reduces the integration error while moving the smaller
scaled eigenvalue through $1/3$, $3/7$, $5/9$ and $9/13$. A six-qubit
clock places the first three ratios on its grid of multiples of $1/63$.
The fourth falls between grid points. On this last grid the finite-clock
error exceeds the integration error even with six clock qubits. A larger
shot budget cannot remove either source of bias.

The CSV records signed voltages in volts and absolute differences in
columns containing `_vs_`. Use `circuit_vs_exact_v` for the total
discrepancy. Adding absolute errors can overestimate it when the two
signed errors partially cancel.
