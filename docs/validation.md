# How close is the waveform to the continuous-time solution?

A run can satisfy a **1 mV solver target** and still miss the continuous-time
waveform by much more. In the two-section line at a 20 µs step, adaptive HHL
differed from sparse LU by at most **0.0338 mV** at the load. Against the
continuous-time solution, the maximum differences were **22.242 mV** for HHL
and **22.253 mV** for LU. All three waveforms were sampled at the same times.

## Reproduce the comparison

From a checkout with the test extra installed, run

~~~bash
python examples/validate_emt.py --out benchmark-run
python -m pytest tests/test_validation.py -q
~~~

The [driver](../examples/validate_emt.py) writes `validation.csv`. The
[recorded results](../benchmarks/validation.csv) use Python 3.11.9, NumPy
2.4.6, SciPy 1.17.1 and Qiskit 2.6.3. Both cases come from the
[EMT benchmark](../examples/emt_accuracy.py).

- **Line.** A [two-section lumped line](../examples/line_energization.py)
  energized at the peak of a 1 V, 60 Hz sinusoid for 20 ms. Observe load
  voltage at `n4` and current in `L1` towards `n2`.
- **Series RLC.** A 1 V step applied to 1 Ω, 1 mH and 100 µF in series for
  5 ms. Observe capacitor voltage at `n2` and current in `L` towards `n2`.

Both circuits start with zero stored energy. Each row uses six HHL clock
qubits, the analytic map, ideal readout and up to six adaptive corrections
per step. The [controller](accuracy.md) limits solver-induced voltage error
at the specified node. Voltage and current columns report the maximum
absolute difference across all samples including the endpoints. The table
uses mV. The CSV uses V, A and s.

| Case | Step (µs) | LU vs continuous (mV) | HHL vs LU (mV) | HHL vs continuous (mV) |
| --- | ---: | ---: | ---: | ---: |
| Line | 20 | 22.253 | 0.0338 | 22.242 |
| Line | 10 | 10.972 | 0.1099 | 10.986 |
| Line | 5 | 5.447 | 0.1381 | 5.480 |
| RLC | 20 | 25.597 | 0.0650 | 25.662 |
| RLC | 10 | 12.706 | 0.1154 | 12.773 |
| RLC | 5 | 6.330 | 0.0108 | 6.332 |

At any given sample, subtracting the continuous voltage from the HHL voltage
gives the sum of the HHL-minus-LU and LU-minus-continuous differences.
Their signs and the times at which they reach their maxima can differ.
Adding the two maximum absolute differences gives an upper bound. Calculate
the third maximum directly from the traces.

## Independent state equations

The following derivation uses the component values and source waveforms of
these two specific circuits. The [reference functions](../src/qtransient/validation.py)
assemble their own continuous-time equations and evaluate
$x(t)=\exp(At)x(0)$ separately at each requested time, in floating point.
They use neither the EMT conductance matrix nor its history updates.

For the series RLC case, let $i$ be the series current and $v$ the
capacitor voltage. Represent the 1 V step for $t \geq 0$ by a constant
state $u$. Kirchhoff's voltage law and capacitor current give

$$
L\dot i = u - Ri - v,\qquad C\dot v=i,\qquad \dot u=0,
\quad (i,v,u)(0)=(0,0,1).
$$

For the line, take $i_1,i_2$ in the direction of the load and
$v_1,v_2$ at the two capacitors. The capacitor currents follow from
current balance. Each inductor voltage is the corresponding series
voltage drop after subtracting the resistance drop.

$$
\begin{aligned}
L_1\dot i_1 &= u - R_s i_1 - v_1, & C_1\dot v_1 &= i_1-i_2,\\
L_2\dot i_2 &= v_1-R_2 i_2-v_2, & C_2\dot v_2 &= i_2-v_2/R_\mathrm{load}.
\end{aligned}
$$

Both inductors are 5 mH and both capacitors are 20 µF. The resistances
$R_s,R_2,R_\mathrm{load}$ are 1, 2 and 50 Ω, respectively. A two-state
oscillator supplies the cosine, with $\omega=2\pi\,60$ rad/s,
$\dot u=-\omega w$, $\dot w=\omega u$, $u(0)=1$ and $w(0)=0$.

For example, evaluate the continuous-time line solution at three times
in seconds, or pass an existing line run's `result.t`.

~~~python
from qtransient.validation import line_reference, series_rlc_reference

line = line_reference([0.0, 20e-6, 1.38e-3])
print(line.voltage_v, line.current_a)
rlc = series_rlc_reference([0.0, 10e-6, 5e-3])
print(rlc.voltage_v, rlc.current_a)
~~~

These functions reproduce fixed component values. A change to the circuit,
initial state or waveform requires a corresponding change in the reference
equations. The [tests](../tests/test_validation.py) compare the RLC reference
with its closed-form underdamped step response and the line reference with
an adaptive Runge–Kutta integration of flux linkages and charges driven by
the cosine directly.

## Why the unshifted error halves

In the physical reference the applied source reaches 1 V immediately at
$t=0^+$. The [EMT simulation](../src/qtransient/emt.py) stores zero voltages
and currents at $t=0$ and first applies the source at $t=h$. The first
trapezoidal step therefore integrates approximately half of the applied
voltage over that first interval. No time shift compensates for this difference.

The driver reports $p=\log_2(E_h/E_{h/2})$, where $E$ is the maximum LU
error against the continuous-time samples. The first row of each case has
no coarser comparison. The measured orders near one include this startup
effect. They describe these two switched inputs. A separate
[time-shifted RLC test](../tests/test_emt_classical.py) checks second-order
behavior after compensating for the half-step delay.

These checks concern numerical agreement for two ideal lumped circuits.
They do not measure modeling error against a physical line, compare with a
commercial simulator or validate operation on quantum hardware.
