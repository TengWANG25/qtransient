# Statistical switching and quantum amplitude estimation

A breaker that energizes a line closes at a random point on the voltage
wave. A statistical switching study repeats the simulation for many closing
angles and summarizes the peak overvoltages by the 2% value, the crest value
that has a 2% probability of being exceeded
([IEEE Std 1313-1993](https://doi.org/10.1109/IEEESTD.1993.119218)). This
guide runs that study for the two-section line of
[line_energization.py](../examples/line_energization.py), compares classical
Monte Carlo with ideal quantum amplitude estimation (QAE), and estimates what
a real QAE oracle would cost.

## Reproduce the study

```bash
python examples/statistical_switching.py --out benchmark-run/statistical_switching
python examples/qae_oracle_cost.py --out benchmark-run/oracle
```

Without `--out`, the scripts write to
[benchmarks/statistical_switching](../benchmarks/statistical_switching) and
[benchmarks/oracle](../benchmarks/oracle), where the archived results are.
The first takes about 30 s and the second a few seconds.

```python
import qtransient as qt

def build(angle_deg):
    ckt = qt.Circuit("energization")
    ckt.add_voltage_source("Vs", "src", "0", qt.sine(1.0, 60.0, phase_deg=angle_deg))
    ckt.add_resistor("Rs", "src", "n1", 1.0)
    ckt.add_inductor("L1", "n1", "n2", 5e-3)
    ckt.add_capacitor("C1", "n2", "0", 20e-6)
    return ckt

peaks = qt.closing_angle_peaks(build, range(0, 360, 5), 20e-6, 0.02, nodes=["n2"])
u2 = qt.two_percent_value(peaks)
```

`closing_angle_peaks` runs one EMT simulation per angle, or, for a linear
network whose only source is the switched sine, superposes the 0° and 90°
runs, since sin(ωt + φ) = cos(φ) sin(ωt) + sin(φ) sin(ωt + 90°). For the line
the superposition agrees with full runs to 2.2e-15 p.u.

## Monte Carlo against amplitude estimation

Results for the load-end voltage, from
[statistical_switching_summary.csv](../benchmarks/statistical_switching/statistical_switching_summary.csv):

- Over 7200 closing angles the peak ranges from 0.9775 to 1.4807 p.u., and the
  2% value is 1.4800 p.u.
- A classical Monte Carlo study with 1000 full EMT runs at random angles gives
  a 2% value of 1.480 p.u. and P(peak > 1.480 p.u.) = 0.023, against 0.02 with
  a standard error of 0.0044.
- For QAE ([Brassard et al., 2002](https://doi.org/10.1090/conm/305/05215)),
  the closing angle takes 256 equally likely values on 8 qubits, and 6 of them
  exceed the 2% value (p = 0.0234). `qt.qae_probabilities` gives the exact
  outcome distribution of ideal canonical QAE; a statevector simulation of the
  same circuit agrees with it to 2.7e-14.

Median error of the estimated P(peak > 2% value) over 4000 repetitions, at
equal numbers of simulation runs. QAE with M = 2^m uses its state preparation
2M − 1 times. From [qae_vs_monte_carlo.csv](../benchmarks/statistical_switching/qae_vs_monte_carlo.csv):

| Simulation runs | QAE qubits | QAE median error | Monte Carlo median error |
| --- | --- | --- | --- |
| 31 | 12 | 1.5e-02 | 2.3e-02 |
| 127 | 14 | 1.9e-03 | 8.1e-03 |
| 511 | 16 | 1.9e-03 | 4.0e-03 |
| 1023 | 17 | 9.1e-05 | 3.0e-03 |
| 2047 | 18 | 9.1e-05 | 2.4e-03 |

![Peak against closing angle, the exceedance curve, and QAE against Monte Carlo](../benchmarks/statistical_switching/statistical_switching.png)

The QAE error falls much faster with the number of runs than the Monte Carlo
error, in line with the 1/N against 1/√N scaling that theory predicts
([Montanaro, 2015](https://doi.org/10.1098/rspa.2015.0301)). It moves in steps
because QAE's estimates lie on the grid sin²(πy/M).

This is not a speedup. The oracle that marks the overvoltage cases is a table
filled in by 256 classical EMT runs. A real advantage would need the EMT
simulation itself to run inside the oracle as a reversible quantum circuit.
Even then, a quadratic speedup is not expected to beat classical computers on
early fault-tolerant machines unless error correction becomes much cheaper
([Babbush et al., 2021](https://doi.org/10.1103/PRXQuantum.2.010103)).

## What would a reversible oracle cost?

`qtransient.resources` estimates the circuit that runs the EMT simulation of
a linear network as a reversible computation, for a closing angle held in
superposition. It does not build the circuit.

- `state_space` extracts the exact recurrence of the trapezoidal update,
  h[k+1] = A h[k] + B e[k+1] and y[k+1] = C h[k] + D e[k+1], where h holds the
  history currents of the inductors and capacitors. For the line it
  reproduces `simulate` to 1e-12 V ([test_resources.py](../tests/test_resources.py)).
- `fixed_point_peaks` runs the recurrence in fixed point. With 18 fractional
  bits (22-bit words, with 3 integer bits and a sign bit) all 256 exceedance
  decisions stay correct. With 17 bits, 4 are wrong.
- `oracle_cost` counts Toffoli gates and logical qubits. Each multiplication by
  a constant is done by shift and add, with one adder per signed digit and
  n − 1 Toffolis per n-bit adder ([Gidney, 2018](https://doi.org/10.22331/q-2018-06-18-74)).
  cos(φ) and sin(φ) come from a table lookup
  ([Babbush et al., 2018](https://doi.org/10.1103/PhysRevX.8.041015)). Every
  step also compares the output with the 2% value and updates a counter.
  Everything is computed and then uncomputed.

From [oracle_cost.csv](../benchmarks/oracle/oracle_cost.csv):

| Strategy | Word bits | Toffolis per step | Toffolis per oracle call | Logical qubits |
| --- | --- | --- | --- | --- |
| Keep every state | 22 | 2,724 | 5.4e6 | 88,219 |
| Keep a state every 32 steps and recompute the rest ([Bennett, 1989](https://doi.org/10.1137/0218053)) | 22 | 2,724 | 1.1e7 | 5,763 |

For scale, the design of [Gidney and Ekerå (2021)](https://doi.org/10.22331/q-2021-04-15-433)
for factoring 2048-bit RSA integers uses about 6,200 logical qubits and
2.6e9 Toffolis, run in 8 hours on 20 million physical qubits. That is about
9.1e4 Toffolis per second, so one oracle call here would take about 2 minutes.

Time to reach a target error in P(peak > 2% value) with 81% confidence, the
confidence of QAE's error bound, with QAE at 9.1e4 Toffolis per second and
Monte Carlo at run times measured on the cloud machine used for the archived
[time_to_accuracy.csv](../benchmarks/oracle/time_to_accuracy.csv). The script
measures them again on your computer.

| Target error | QAE | Monte Carlo, full runs (29 ms each) | Monte Carlo, batched (26 µs each) |
| --- | --- | --- | --- |
| 1e-2 | 4.2 hours | 11 s | 0.01 s |
| 1e-3 | 34 hours | 20 minutes | 1 s |
| 1e-4 | 23 days | 32 hours | 100 s |

![Time to reach a target error: QAE against classical Monte Carlo](../benchmarks/oracle/qae_oracle_time.png)

QAE needs far fewer runs, but each run costs about 1e7 Toffolis. It overtakes
full qtransient runs only below an error of about 8e-6, and between errors of
1e-6 and 3e-2 it would need an oracle at least 125 times cheaper to catch
batched classical sampling. Measurement-based uncomputation could remove most
of the uncompute half of the count, a factor of about 2, far from 125. For
this linear network the classical answer is also exact with two runs, by
superposition. A quantum advantage would need a problem where each classical
sample is expensive, such as a large or nonlinear network with many random
parameters, and an oracle far cheaper than this one.

## Limitations

Amplitude estimation here is ideal canonical QAE on an oracle given as a
lookup table. The resource estimate covers linear networks, counts logical
Toffolis and qubits only, and includes no layout, routing or magic-state
factories.
