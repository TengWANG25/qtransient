# Transmission lines

`add_line` puts a transmission line between two ends, for one conductor or for three phases. Voltage and current travel along it as waves. What happens at one end reaches the other end one travel time later, comes back as a reflection and so on. The interface is experimental and can still change.

## A first line

A 230 kV line of 100 km is open at its far end. Phase a touches ground there at 40 ms. A relay sees the current, trips all three poles after 20 ms and closes them again after another 40 ms. Each pole opens at a current zero, which leaves a charge on the two healthy phases.

```python
import qtransient as qt

peak = 230e3 * (2 / 3)**0.5
net = qt.Circuit("230 kV line")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(peak, 60, angle), r_series=3.8)
    net.add_inductor(f"L{phase}", f"grid {phase}", f"bus {phase}", 0.1)
    net.add_switch(f"breaker {phase}", f"bus {phase}", f"near {phase}")
net.add_line("line", ["near a", "near b", "near c"], ["far a", "far b", "far c"], length_km=100,
             r_ohm_per_km=(0.05, 0.363), l_h_per_km=(1.2945e-3, 3.51e-3), c_f_per_km=(8.9e-9, 6.16e-9))
net.add_switch("fault", "far a", "0", on_ohm=1, closed=False)

times = []
def relay(now):
    if not times and abs(now.i("line.start.a")) > 1000:
        times.append(now.t)
    if len(times) == 1 and now.t > times[0] + 20e-3:
        times.append(now.t)
        for phase in "abc":
            now.trip(f"breaker {phase}")
            now.switch(f"breaker {phase}", True, at=now.t + 40e-3)

run = qt.simulate(net, dt=10e-6, t_end=0.13, control=relay,
                  events=[qt.SwitchEvent(40e-3, "fault", True), qt.SwitchEvent(80e-3, "fault", False)])
for title, part in (("First closing:", run.t < 40e-3), ("Reclosing:", run.t > 105e-3)):
    print(title, *(f"{abs(run.v(f'far {phase}')[part]).max() / peak:.2f}" for phase in "abc"))
```

```text
First closing: 1.16 2.17 1.94
Reclosing: 2.20 1.51 3.14
```

The numbers are the highest voltages of phases a, b and c at the far end, in per unit. The trapped charge raises the highest one from 2.17 to 3.14.

![Voltage at the far end during the run, and at both ends right after the fault](../examples/line_reclosing.png)

The lower part shows the waves. After the fault the near end keeps its voltage for 0.34 ms. Then the wave of the positive sequence arrives, and the slower one of the zero sequence follows. The [script behind the figure](../examples/line_reclosing.py) also prints the switching times. With [`start="steady"`](steady_start.md) the line is in operation from the first sample, and the fault can come right away. Real breakers stay open longer. A three-phase fault at 220 kV typically needs at least [280 ms](https://www.manualslib.com/manual/1331120/Ge-P4a.html?page=205) without voltage until its arc has gone.

## The arguments

| Argument | Meaning |
| --- | --- |
| `start`, `end` | Node at each end, or three nodes each for phases a, b and c |
| `length_km` | Length in kilometres |
| `r_ohm_per_km` | Resistance in ohms per kilometre. Default 0 |
| `l_h_per_km` | Inductance in henries per kilometre |
| `c_f_per_km` | Capacitance in farads per kilometre |

A three-phase line needs two numbers for each of the last three, as in the example. The first belongs to the positive sequence, the second to the zero sequence. An overhead line for 230 kV typically has [0.05 Ω, 1.29 mH and 8.9 nF](https://opal-rt.atlassian.net/wiki/x/mIP1C) per kilometre in the positive sequence.

`print(net.summary())` shows the travel times and surge impedances that follow. Check them first, because a wrong unit shows up there.

```text
W line     near a,near b,near c -> far a,far b,far c  100 km, 0.3394 and 0.465 ms, 381.4 and 754.9 ohm
```

Other data convert as follows.

| Given | `l_h_per_km` | `c_f_per_km` |
| --- | --- | --- |
| Reactance `x` in ohms and susceptance `b` in siemens per kilometre at the frequency `f` | `x / (2 * pi * f)` | `b / (2 * pi * f)` |
| Travel time `tau` in seconds and surge impedance `z` in ohms of a line of `km` kilometres | `z * tau / km` | `tau / (z * km)` |

## Choose the time step

**No longer than the shortest travel time.** Waves cover at most 300 m in a microsecond, so a step of 50 µs needs a line of [at least 15 km](https://www.pscad.com/webhelp/PSCAD/Transmission_Lines_and_Cables/Transmission_Lines_and_Cables.htm). Model a shorter line with a resistor, an inductor and capacitors at both ends.

**Best with whole numbers of steps per travel time.** Otherwise the waves are interpolated between two samples, which smooths them a little on every crossing. The [validation script](../examples/validate_line.py) shows the difference. It runs a similar fault, trip and reclosing with travel times of 0.34 and 0.46 ms and compares them with a solution that has no time step.

| Time step | Steps per crossing | Largest error of the line current | Highest voltage |
| --- | --- | --- | --- |
| 50 µs | 6.8 and 9.2 | 97 A | 706.5 kV |
| 25 µs | 13.6 and 18.4 | 48 A | 720.7 kV |
| 20 µs | 17 and 23 | 8.3 A | 723.8 kV |
| 10 µs | 34 and 46 | 3.2 A | 728.8 kV |
| 5 µs | 68 and 92 | 1.3 A | 728.4 kV |
| Exact solution | | of 1.94 kA | 728.9 kV |

The current at 20 µs is six times more accurate than at 25 µs.

## Lines and pi sections

A chain of pi sections has the same resistance, inductance and capacitance in total. It reflects a little at every section and approaches the line only with many of them. This table repeats the [first simulation](../examples/first_simulation.py), where a line with an open end is energized at the voltage peak of phase a.

| Model | Time step | Highest voltage |
| --- | --- | --- |
| 10 pi sections | 10 µs | 2.306 pu |
| 20 pi sections | 5 µs | 2.292 pu |
| 40 pi sections | 2.5 µs | 2.266 pu |
| 80 pi sections | 1.25 µs | 2.258 pu |
| `add_line` | 10 µs | 2.255 pu |
| `add_line` | 1 µs | 2.256 pu |

## Read the currents

| Name | Current |
| --- | --- |
| `line.start`, `line.end` | Into a line with one conductor, at both ends |
| `line.start.a` to `line.end.c` | Into each phase of a three-phase line, at both ends |

The currents count into the line at both ends. With power flowing from `start` to `end` they are therefore nearly opposite. A control reads the same names with `now.i`.

## The model

Each end of the line is a resistor to ground in parallel with a current source. The source follows from what left both ends one travel time $\tau$ earlier ([Dommel, 1969](https://doi.org/10.1109/TPAS.1969.292459)). A quarter of the line's resistance $R$ sits at each end and half of it in the middle. For the voltage $v$ and the current $i$ into the line at one end, and $v'$ and $i'$ at the other end, this gives

$$
i(t) = \frac{v(t)}{Z} - \frac{1+h}{2} w'(t-\tau) - \frac{1-h}{2} w(t-\tau),\qquad
w = \frac{v}{Z} + h i,\qquad w' = \frac{v'}{Z} + h i',
$$

$$
\tau = \ell\sqrt{lc},\qquad Z_c = \sqrt{l/c},\qquad Z = Z_c + \frac R4,\qquad h = \frac{Z_c - R/4}{Z_c + R/4},
$$

with the length $\ell$ and the resistance, inductance and capacitance per kilometre of the arguments. The phases of a three-phase line are fully transposed. The mean of the three phases then travels with the data of the zero sequence and the rest with those of the positive sequence.

Before t = 0 there are no waves on the line. The nodal matrix stays constant, so every solver accepts a line, also the simulated quantum solvers. A jump of the voltage, for example from a closing switch, travels as a ramp of one time step whose middle arrives at the right time.

## Checks

The exact solution in the table above splits the time axis wherever a wave front can arrive. Between two fronts it solves the equations with polynomials of degree 18. It shares no code with the package, and the [recorded results](../benchmarks/line.csv) hold every time step.

The [tests](../tests/test_line.py) also run

- lattice diagrams of lossless lines, which both time loops follow to rounding errors,
- a lossy three-phase line with an unbalanced load, whose steady state agrees with the phasor formulas to nine digits,
- waves of one sequence only, which arrive at the time and with the height of that sequence,
- a wave front between two samples, whose time integral at the far end is exact, and
- a line that a breaker disconnects, which keeps its charge.

To repeat the comparison with the exact solution, run

```sh
python -m pip install -e ".[test]"
python examples/validate_line.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran six cases with its [Bergeron model](https://www.pscad.com/webhelp-v502-ol/Master_Library_Models/Transmission_Lines_Cables/Distributed_Line_Models/bergeron_options.htm), with interpolated travel times and without its damping approximation. A 230 kV source behind 3.8 Ω and 100 mH energizes the line from rest. Each run covers 30 ms at a 50 µs step. For 100 km the waves need 6.8 and 9.2 steps. With `start="pscad"`, which [forms the first sample as PSCAD does](pscad.md#how-pscad-forms-the-first-sample), both programs give the same values up to rounding errors.

| Case | Largest difference of all node voltages |
| --- | --- |
| One conductor with an open end | 0.6 µV of 219 kV |
| Three phases with an open end | 1.2 µV of 402 kV |
| Unbalanced load with a capacitor | 0.6 µV of 198 kV |
| Ground fault at the far end | 1.2 µV of 420 kV |
| The same load behind 22 km, with 1.5 and 2.02 steps per crossing | 0.6 µV of 188 kV |
| `YNd1` transformer to 33 kV with an unbalanced load | 0.8 µV of 274 kV |

A change of the positive sequence resistance by a thousandth of itself would move a voltage by 0.4 V or more in every case.

The data of a PSCAD line, which are per metre, convert as follows.

| PSCAD | `add_line` |
| --- | --- |
| Resistance `R` in Ω/m | `r_ohm_per_km = 1000 * R` |
| Travel time `T` in s/m and surge impedance `Z` in Ω | `l_h_per_km = 1000 * Z * T`, `c_f_per_km = 1000 * T / Z` |
| Inductive reactance `XL` in Ω/m and capacitive reactance `XC` in MΩ·m at the frequency `f` | `l_h_per_km = 1000 * XL / (2 * pi * f)`, `c_f_per_km = 1e-3 / (2 * pi * f * XC)` |

The [PSCAD output](../examples/pscad/results) is archived with [every difference](../examples/pscad/pscad_line_summary.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_line_with_pscad.py --out benchmark-run
```

The [script that built the cases](../examples/pscad/run_line_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_line_benchmark.bat` to start it.

## Limits

- **Data for one frequency.** Resistance and inductance do not depend on the frequency, as in PSCAD's Bergeron model, which represents [the fundamental frequency only](https://www.pscad.com/webhelp-v502-ol/Master_Library_Models/Transmission_Lines_Cables/Distributed_Line_Models/bergeron_options.htm) accurately. Such lines mostly [magnify the higher harmonics and exaggerate the peaks](https://doi.org/10.1109/TPAS.1982.317332) (Marti, 1982).
- **Resistance at three points.** For the 100 km line above this changes voltages and currents at 60 Hz by less than 0.01 % compared with a resistance that is spread evenly. A line whose resistance exceeds its surge impedance is refused. Split it into shorter ones.
- **Transposed phases.** The three phases are equal, and parallel circuits do not couple.
- **Fronts of one time step.** The sample next to a front can miss the exact value by the whole height of the front.
- **Only with `simulate`.** The [voltage bound](accuracy.md) and `simulate_switched` do not accept lines.
