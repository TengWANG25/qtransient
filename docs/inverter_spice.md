# PWM inverter compared with ngspice

For the default 48 V inverter, the largest absolute difference in branch
current between qtransient and ngspice fell from **104.300 mA** to
**27.121 mA** as the nominal step fell from 20 µs to 5 µs. The largest
difference occurred in branch `bc` on each grid. This comparison uses the
classical sparse LU solver and includes the initial transient.

## Reproduce the study

From the source checkout, install the test dependencies and obtain the
[ngspice console executable](https://ngspice.sourceforge.io/download.html).
Use `ngspice` on Unix or `ngspice_con` on Windows. If the executable is
outside `PATH`, add `--ngspice PATH` to the second command.

```sh
python -m pip install -e ".[test]"
python examples/validate_inverter.py --out benchmark-run
python -m pytest tests/test_inverter_spice.py -q
```

The [driver](../examples/validate_inverter.py) writes a standalone
`inverter.cir` and a summary in `inverter_spice.csv`. To inspect the raw
trace, run `ngspice -n -b inverter.cir` inside the output directory, using
the appropriate executable. The columns of `currents.txt` are time in
seconds and the three inductor currents in amperes, in `ab`, `bc`, `ca`
order. Positive current flows from the first pole to the second.

The [recorded results](../benchmarks/inverter_spice.csv) used ngspice 47,
64-bit Windows, Python 3.11.9, NumPy 2.4.6 and SciPy 1.17.1. Each entry
below is the maximum absolute current difference in **mA** across all
stored samples over 40 ms. The CSV uses amperes.

| Nominal step (µs) | Integration steps | ab | bc | ca |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 2,240 | 103.536 | 104.300 | 85.612 |
| 10 | 4,240 | 53.065 | 53.302 | 44.157 |
| 5 | 8,240 | 26.895 | 27.121 | 22.341 |

## What each simulator computes

Both circuits have an ideal 48 V bus, three complementary switch pairs
and identical 2 mH, 6 Ω series branches in a delta. Each inductor pair
has positive mutual inductance of 0.4 mH. The ngspice deck uses three
pairwise `K` statements with coupling coefficient 0.2 and the first
terminal dotted on each coil. All currents start at zero.

The [qtransient model](../src/qtransient/inverter.py) opens the inactive
switch completely. Its [backward Euler integrator](switching.md) inserts
all 240 change times into the nominal grid. Each new switch state applies
after the boundary sample. The ngspice deck uses six voltage-controlled
switches with 0.1 Ω on and 100 MΩ off, so the inactive leg device can leak.
Each control ramps between −1 V and +1 V in 2 ns and crosses zero at the
commanded edge. Reversing the control terminals drives the low switch.

The driver constructs the ngspice controls independently of the
qtransient event list. For each of 40 carrier periods, it centers the
pulse at $t_j=(j+0.5)/1000$ s, for $j=0,\ldots,39$. The half-width in
seconds is

$$
w_j=0.00025\thinspace[1+0.8\sin(2\pi\thinspace50t_j+\phi)].
$$

The three shifts are $0,-2\pi/3,+2\pi/3$. This reconstructs the 50 Hz
reference sampled at the midpoint of each 1 kHz carrier period.

The external simulation uses trapezoidal integration, `uic`, a maximum
step of 0.5 µs, `reltol=1e-7`, `abstol=1e-11`, `vntol=1e-9`, `trtol=7`
and `chgtol=1e-10`. The driver checks the output for early termination
and gaps, supplies the known zero initial currents if needed, and
linearly interpolates the ngspice currents onto the qtransient grid.
Inductor currents are continuous across these switching edges. The
comparison excludes pole voltages, which can jump at commutation.

See the [ngspice 47 manual](https://ngspice.sourceforge.io/docs/ngspice-47-manual.pdf),
§3.3.12 (coupled inductors), §§3.3.15–16 (switches), §4.1.4 (piecewise
linear sources), §11.3.10 (transient analysis) and §13.5.107 (table output).

## A closed-form check for the balanced delta

The following derivation applies to this symmetric, zero-energy model.
Write $i_{ab},i_{bc},i_{ca}$ for the oriented currents, $S$ for their sum,
$L$ for the self-inductance and $M$ for each mutual inductance. Summing
the three branch equations cancels the pole voltages and gives
$(L+2M)\dot S+RS=0$. Since $S(0)=0$, the current sum stays zero. Each
coil voltage therefore reduces to $(L-M)\dot i$.

Let $s_a$ be one when the upper device conducts and zero otherwise.
The current leaving pole a is $i_{ab}-i_{ca}$, so its potential is
$48s_a-r(i_{ab}-i_{ca})$, with $r=0.1$ Ω. Subtracting the corresponding
potential at b and using $S=0$ gives the branch equation

$$
(L-M)\dot i_{ab}+(R+3r)i_{ab}=48(s_a-s_b).
$$

Cyclic permutation gives the other two equations. During each gate
interval the forcing is constant. With effective inductance 1.6 mH
and resistance 6.3 Ω, the update over duration $h$ is

$$
i(t+h)=i_\infty+[i(t)-i_\infty]\exp(-6.3h/0.0016),
\qquad i_\infty=48(s_a-s_b)/6.3.
$$

The driver's `exact_delta(t)` propagates this solution between the
commanded edges, then evaluates the requested timestamps. The deck and
the formula share the independently reconstructed pulse times. Across
the three grids, the largest difference between ngspice and this
ideal-open solution was **3.234 µA**.

The [regression tests](../tests/test_inverter_spice.py) check pulse
timing, branch signs, current sum, the stored results and convergence
without requiring ngspice. The live test runs when the console executable
is on `PATH`. The driver allows 100 µA between ngspice and the closed-form
solution and 120, 60 and 30 mA between the two simulators at the three
steps. Each branch's error must fall to between 40% and 60% of its
previous value when the step halves. These limits apply only to this
model. The study does not assess unbalanced loads, dead time, nonlinear
devices or agreement with measured converter currents.
