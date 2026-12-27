# Start in steady state

By default all voltages and currents are zero at the start, so a run first energizes the network. With `start="steady"` it starts in steady state, as if the sources had been on for a long time. Version 1.0.0rc6 on PyPI does not have this option yet, so install the development version:

```sh
python -m pip install git+https://github.com/TengWANG25/qtransient
```

The option is experimental and can still change.

## A fault on a line in operation

A 230 kV line of 100 km feeds a load of 97 MW. At 10 ms phase a touches ground at the far end.

```python
import qtransient as qt

near, far = ["near a", "near b", "near c"], ["far a", "far b", "far c"]
net = qt.Circuit("line in operation")
for i, k, angle in zip(near, far, (0, -120, 120)):
    net.add_voltage_source(f"V {i}", f"source {i}", "0", qt.sine(188e3, 60, angle), r_series=3.8)
    net.add_inductor(f"L {i}", f"source {i}", i, 0.1)
    net.add_resistor(f"R {k}", k, f"load {k}", 360)
    net.add_inductor(f"X {k}", f"load {k}", "0", 0.46)
net.add_line("line", near, far, length_km=100, r_ohm_per_km=(0.05, 0.363),
             l_h_per_km=(1.2945e-3, 3.51e-3), c_f_per_km=(8.9e-9, 6.16e-9))
net.add_switch("fault", "far a", "0", on_ohm=1, closed=False)

run = qt.simulate(net, dt=20e-6, t_end=60e-3, start="steady", events=[qt.SwitchEvent(10e-3, "fault", True)])
amps = abs(run.i("line.start.a"))
print(f"phase a: up to {amps[run.t < 10e-3].max():.0f} A before the fault and {amps.max():.0f} A after it")
```

```text
phase a: up to 400 A before the fault and 2572 A after it
```

You need no snapshot. In PSCAD a run from rest has to settle first and [save one](https://www.pscad.com/webhelp/EMTDC/Program_Structure/initialization_and_initial_conditions.htm). EMTP can [start from phasors](https://emtp.com/documents/EMTP-Documentation/doc/simoptions/simoptions.pdf) as well.

## Switch off a cable

A study that begins before the network has settled can give a wrong answer. In this [example](../examples/cable_switch_off.py) a 230 kV cable of 50 km is in operation without a load. A shunt reactor takes 80 % of its charging current. At 50 ms a breaker gets the command to switch both off, and each pole opens at its next current zero.

![Current in pole a of the breaker, from rest and from the steady state](../examples/cable_switch_off.png)

- **From the steady state** the three poles open 1.4, 4.2 and 7.0 ms after the command.
- **From rest** poles b and c open within 2 ms, but pole a only after 908 ms. The run switches cable and reactor on at t = 0, when the voltage of phase a is zero. Since then the current of its reactor has a constant part, which decays with a time constant of 0.7 s. Until most of it is gone, the current of pole a does not cross zero.

Missing zeros are real, but only after a cable was switched on. On the 400 kV cable line Lillebælt, which is also compensated for 80 %, the breaker [cannot open again for 4.5 s](https://www.ipstconf.org/papers/Proc_IPST2013/13IPST142.pdf) then. A cable that has been in operation for a while is switched off at once. In this example a run from rest needs 4.2 s until the current is within 1 % of the steady state.

## Sources that change later

The steady state follows from what every source was before t = 0. `qt.sine`, `qt.constant` and plain numbers have been the same for ever. `qt.step` has had the value that it has at t = 0. If you write a function of your own, give it the attribute `before_start`:

```python
import qtransient as qt

grid = qt.sine(325, 50)

def sag(t):
    """The voltage falls to 40 % from 20 ms to 60 ms."""
    return grid(t) * (0.4 if 20e-3 <= t < 60e-3 else 1)

sag.before_start = grid

net = qt.Circuit("voltage sag")
net.add_voltage_source("V", "grid", "0", sag, r_series=0.2)
net.add_inductor("L", "grid", "load", 1e-3)
net.add_resistor("R", "load", "0", 10)
run = qt.simulate(net, dt=50e-6, t_end=0.1, start="steady")
for begin, end in ((0, 20e-3), (30e-3, 60e-3)):
    print(round(abs(run.v("load"))[(run.t >= begin) & (run.t < end)].max()), "V")
```

```text
318 V
127 V
```

- **Several waves** go into a list and add up, for example `source.before_start = [qt.sine(325, 50), qt.sine(16, 250)]` for a fifth harmonic.
- **At t = 0** the function must agree with `before_start`. Let it change later. A switch may already change at t = 0, by an [event](control.md).

## What is in steady state

| Element | At t = 0 |
| --- | --- |
| Resistors, inductors, capacitors, coupled windings, sources | In steady state |
| [Transformers](transformer.md) and [lines](line.md) | In steady state, with their flux and the waves on their way |
| Switches | In steady state, open or closed as you added them |
| [Batteries](battery.md) | At the voltage of their state of charge. `rise_s` has no effect |
| [Grid-following inverters](grid_following.md) | The bridge gives no current yet, but the controls know the voltage and its angle. With constant set-points the power is there within a cycle |
| [Grid-forming inverters](grid_forming.md) | The bridge waits until `start_s`. With `start_s=0` it takes over the voltage of the network at once |
| [Induction motors](induction_motor.md), [single-phase motors](single_phase_motor.md), [generators](synchronous_generator.md) | No current yet. They start as in a run from rest and settle until `hold_s` |
| [Diodes](control.md#diodes) and [user-defined models](models.md) | No current yet. They act from the first step on |

## How it works

For every frequency $\omega$ of the sources a voltage or current is $\mathrm{Re}(X e^{j \omega t})$ with a complex number $X$. A run approximates the derivative with the trapezoidal rule. For samples that are $h$ apart, $(x_1 - x_0)/h = (\dot x_1 + \dot x_0)/2$ gives

$$
\dot X = j \Omega X ,\qquad \Omega = \frac{2}{h} \tan\frac{\omega h}{2} .
$$

The start uses $\Omega$ instead of $\omega$ for inductors and capacitors. At 60 Hz and 20 µs the two differ by only 5 parts per million. For lines it uses the same interpolation of the travelling waves as the run. So the first sample already lies on the solution that the run itself would reach, and nothing has to settle.

Each frequency leads to one sparse system of linear equations with complex numbers, which sparse LU solves. The results add up. The phases need not be balanced. For the 230 kV line [below](#checks) the start takes 2 ms on one thread of a cloud machine. From rest this line needs 2.0 s until it has settled, which take at least 3 s to compute.

**Constant sources.** Inductors and lines without resistance are short circuits, and capacitors carry no current. Two rules settle what is left open, and both give what a run from rest arrives at. A part of the network that only capacitors connect to the rest has no charge. Inductors in parallel share a current like $1/L$.

**Quantum solvers.** Sparse LU always computes the start. The steps after it use the solver that you choose, and the bound of [`accuracy`](accuracy.md) holds from there as well.

## Checks

The [validation script](../examples/validate_steady_start.py) compares four runs with exact solutions, which start from phasors with $\omega$ and share no code with the package. The last column shows how long a run from rest needs until its currents are within 1 % of the steady state.

| Run at a 20 µs step | Largest error before the fault | Largest error in the whole run | From rest |
| --- | --- | --- | --- |
| 230 kV line without a load. It trips for a fault and recloses | 4 µA of 64.5 A | 7.8 A of 1.92 kA | 2.0 s |
| 230/33 kV transformer with a ground fault | 9.4 mV of 30.2 kV | 0.73 V of 46.1 kV | 0.8 ms |
| 13.8 kV/480 V transformer with a bolted fault | 0.07 mV of 390 V | 0.42 A of 89.6 kA | 0.5 ms |
| 48 V feeder with a fault that clears | under 1e-12 V of 44.3 V | 33 mV of 79.1 V | 8.3 ms |

The [recorded results](../benchmarks/steady_start.csv) hold four time steps and more quantities. The errors shrink with the step. Without a fault each of these networks repeats its samples for one second within 2e-9 of the peak.

The [tests](../tests/test_steady_start.py) also compare

- four networks with their own samples one cycle later, among them one with sources of three frequencies and one with an unbalanced load,
- a long run from rest with the steady state,
- a network of constant sources with a calculation by hand,
- the loop for events and controls with the one for fixed circuits, and
- HHL with sparse LU.

To repeat the comparison with the exact solutions, run

```sh
python -m pip install -e ".[test]"
python examples/validate_steady_start.py --out benchmark-run
```

## Limits

- **Motors, generators, inverters and diodes are not in steady state.** They join the network at t = 0. Let a fault come after they have settled.
- **You set the voltages of the sources, not the powers.** A start from the result of a [power flow](power_flow.md) is not possible yet.
- **Converters that a control switches** have a ripple in steady state. The start does not know it and leaves the switches as you added them.
- **Not every network has a steady state.** A run stops with an error if only inductors lie across a constant voltage, if a constant current finds no way except through capacitors, or if a network without losses is in resonance with a source.
- **`simulate_switched`**, the older [first-order loop](switching.md), always starts from rest.
