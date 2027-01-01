# Events, controls and diodes

`qt.simulate` also runs circuits that change during the run. There are three ways to change one, and they work together.

- **Events** happen at times known before the run: `events=[qt.SwitchEvent(8e-3, "fault", True)]`. An opening can also [wait for a current zero](#plan-a-breaker-operation).
- **Controls** are Python functions. The simulator calls them after every sample. They read voltages and currents and act on switches, resistors and sources.
- **Diodes** turn on and off by themselves.

The interface is experimental and can still change.

## A first controller

This controller keeps an inductor current between 19 A and 21 A. It closes the switch below the band and opens it above. While the switch is open the current flows through the diode.

```python
import qtransient as qt

net = qt.Circuit("hysteresis control")
net.add_voltage_source("V", "in", "0", 100)
net.add_switch("S", "in", "sw", closed=False)
net.add_diode("D", "0", "sw")
net.add_inductor("L", "sw", "out", 5e-3)
net.add_resistor("R", "out", "0", 2)

def controller(now):
    if now.i("L") < 19:
        now.switch("S", True)
    elif now.i("L") > 21:
        now.switch("S", False)

run = qt.simulate(net, dt=1e-6, t_end=20e-3, control=controller)
amps = run.i("L")[run.t > 10e-3]
print(round(amps.min(), 1), "to", round(amps.max(), 1), "A")
```

```text
19.0 to 21.0 A
```

The [front page](../README.md#close-a-control-loop) has a digital controller with pulse width modulation. Its [script](../examples/closed_loop_converter.py) also draws the waveforms.

## What a control can do

A control takes one argument. We call it `now`, because it stands for the circuit at the present sample.

| Call | Effect |
| --- | --- |
| `now.t`, `now.step`, `now.dt` | Time in seconds, number of the sample, time step |
| `now.v(node)`, `now.vdiff(n1, n2)` | Voltage in volts |
| `now.i(element)` | Current in amperes, with the direction of `run.i(element)` |
| `now.closed(name)` | Whether a switch is closed or a diode conducts |
| `now.switch(name, closed)` | Close or open a switch right after this sample |
| `now.switch(name, closed, at=t)` | The same at a later time `t`, which can lie between two samples |
| `now.trip(name)` | Open a switch at its next current zero, like an AC breaker |
| `now.cancel(name)` | Forget the changes of a switch or resistor that are still ahead |
| `now.resistance(name, ohms, at=None)` | Change a resistor |
| `now.source(name, value)` | Set a voltage or current source |
| `now.set(name, value)` | Change a set-point of a [grid-following](grid_following.md) or [grid-forming](grid_forming.md) inverter, such as `"PV.p"` or `"BESS.v_pu"`, or of a [generator](synchronous_generator.md), such as `"G1.p_w"`, the load of a [motor](induction_motor.md), such as `"M1.load_pu"`, the number of [single-phase motors](single_phase_motor.md), such as `"AC.units"`, or an attribute of a [user-defined model](models.md), such as `"servers.watts"` |
| `now.signal(name)` | Signal of an inverter, a [battery](battery.md), a motor, a generator or a user-defined model at this sample, such as `"PV.v"`, `"B.soc"` or `"M1.rpm"`, or the last recorded value |
| `now.record(name, value)` | Keep a value in `run.signals[name]` |

`control` also takes a list of functions, which are called in that order. `add_switch` makes a switch with an on-state resistance. Any resistor can be switched as well.

`qtransient.control` has two helpers for digital controllers. `every(period)` calls a control once per period, which must be a multiple of the time step. `PI(kp, ki, low, high)` is a proportional-integral controller whose integral stops growing at the limits. A `PI` keeps its state, so make a new one for each run.

**Order at a sample.** Changes set for this time come first, then the controls. The controls read the voltages and currents from just before the change, and the results store the same values. The next sample is the first to show the effect. At t = 0 every reading is zero.

**Sources.** A source that a control sets moves in a straight line and reaches the value at the next sample. It therefore follows the control one time step late. A [user-defined model](models.md) has no such delay.

**Results.** `run.events` lists every change of a switch, resistor or diode with its exact time. `run.signals` holds the recorded values. Each one stays until the next. For long runs of large networks [choose which other results the run keeps](case_to_circuit.md#large-networks).

## Plan a breaker operation

An AC breaker interrupts a current at one of its zeros, some time after its contacts part. `at_current_zero=True` lets an event do the same: the switch waits from the time of the event until its current is zero. Here a breaker clears a fault after three cycles. The capacitor is the stray capacitance of the bus.

```python
import qtransient as qt

net = qt.Circuit("13.8 kV bus")
net.add_voltage_source("V", "source", "0", qt.sine(11.3e3, 60), r_series=0.05)
net.add_inductor("L", "source", "bus", 1.7e-3)
net.add_capacitor("C", "bus", "0", 0.1e-6)
net.add_resistor("load", "bus", "0", 1000)
net.add_switch("breaker", "bus", "feeder")
net.add_switch("fault", "feeder", "0", on_ohm=0.01, closed=False)

for wait in (True, False):
    run = qt.simulate(net, dt=2e-6, t_end=0.1, start="steady", events=[
        qt.SwitchEvent(20e-3, "fault", True),
        qt.SwitchEvent(70e-3, "breaker", False, at_current_zero=wait)])
    print(f"{wait}: opens at {1e3 * run.events[-1].time_s:.2f} ms, "
          f"up to {abs(run.v('bus')).max() / 1e3:.0f} kV")
```

```text
True: opens at 70.49 ms, up to 20 kV
False: opens at 70.00 ms, up to 366 kV
```

Without the option the switch cuts off 3.2 kA at once. The inductance of the grid drives this current on into the small capacitor, and the voltage rises to 32 times the peak of the source. With the option there is no current left to drive, and the voltage of the bus swings to 1.8 times this peak. PSCAD's [breaker](https://www.pscad.com/webhelp-v502-ol/Master_Library_Models/Breakers_And_Faults/Breakers/1p_break.htm) waits as well if *Open Possible at any Current?* is set to *No*.

- **Three phases.** Every pole is a switch of its own. Give each one an event, and each opens at the zero of its own current.
- **While it waits.** A later event for the same switch counts. One that closes it cancels the opening, and one without the option opens it at once.
- **No zero.** A DC current may have no zero, and neither may one that only dies out. Then the switch stays closed, and a warning at the end of the run names it.

The option needs version 1.0.0rc16 or later. If the time of the opening depends on the run, use `now.trip` in a control.

## Trip a breaker

A relay sees the fault current, and the breaker opens two cycles later at the next current zero. `now.trip` waits for this zero, so a DC current that never reaches zero keeps the switch closed.

```python
import qtransient as qt

net = qt.Circuit("7.2 kV feeder")
net.add_voltage_source("V", "source", "0", qt.sine(7200 * 2**0.5, 60), r_series=0.4)
net.add_inductor("L", "source", "bus", 4e-3)
net.add_switch("breaker", "bus", "feeder")
net.add_resistor("load", "feeder", "0", 60)
net.add_switch("fault", "feeder", "0", on_ohm=0.5, closed=False)

seen = []
def relay(now):
    if not seen and abs(now.i("breaker")) > 1000:
        seen.append(now.t)
    if seen and now.t >= seen[0] + 2 / 60:  # two cycles until the contacts part
        now.trip("breaker")

run = qt.simulate(net, dt=20e-6, t_end=0.12, control=relay,
                  events=[qt.SwitchEvent(50.2e-3, "fault", True)])
for event in run.events:
    print(f"{event.time_s * 1e3:.2f} ms", event.resistor, "closes" if event.closed else "opens")
```

```text
50.20 ms fault closes
86.08 ms breaker opens
```

## Diodes

`add_diode(name, anode, cathode, on_ohm=1e-3, off_ohm=1e6, forward_v=0.0)` has the current

$$
i = \frac{v}{R_\text{off}} + \frac{\max(v - V_f, 0)}{R_\text{on}}
$$

at the voltage $v$ from anode to cathode. A three-phase rectifier with a smoothing capacitor takes six of them.

```python
import qtransient as qt

net = qt.Circuit("three-phase rectifier")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"s{phase}", "0", qt.sine(325, 50, angle))
    net.add_inductor(f"L{phase}", f"s{phase}", phase, 1e-3)
    net.add_diode(f"D{phase}+", phase, "plus")
    net.add_diode(f"D{phase}-", "minus", phase)
net.add_capacitor("C", "plus", "minus", 1e-3)
net.add_resistor("load", "plus", "minus", 10)

run = qt.simulate(net, dt=20e-6, t_end=0.2)
volts = run.vdiff("plus", "minus")[run.t > 0.18]
print(round(volts.mean(), 1), "V mean,", round(volts.max() - volts.min(), 1), "V ripple")
```

```text
519.2 V mean, 16.7 V ripple
```

[`add_rectifier`](rectifier.md) builds such a bridge in one call, also with snubbers or for a single phase, and reports its line currents.

## How a change is computed

Between changes the loop takes the trapezoidal steps of the fixed simulation. A control that does nothing gives the same waveforms as a run without it, up to rounding.

**When.** The loop cuts a step at every switching time that it knows beforehand. A diode turns when its voltage crosses $V_f$. A tripped switch opens when its current crosses zero. Linear interpolation between the ends of a step finds these crossings, as Kuffel et al. (1997) do for network and controls.

**What carries over.** Inductor currents, capacitor voltages and the states of machines and other models do not jump. Their values at the change come from the step that it cuts. This step goes from $x_0$ to $x_1$ in the time $h$, with the slopes $\dot x_0$ and $\dot x_1$ at its ends. At the share $s$ of the way

$$
x = x_0 + s (x_1 - x_0) - \frac{s (1-s)}{2} h (\dot x_1 - \dot x_0) .
$$

This parabola belongs to the trapezoidal rule. On the straight line, without the last term, each change would make every wave of the angular frequency $\omega$ smaller, on average by the share $(\omega h)^2/12$. That is little, but it adds up. A diode bridge has twelve changes per cycle, and a motor beside it would [take about 2 % too much reactive power](induction_motor.md#beside-diode-bridges) at a step of 50 µs.

**Which diodes.** After a change the state of every diode has to agree with its voltage. This is a linear complementarity problem. The diode current above rises steadily with the voltage, so the problem has one solution. The loop finds it with the block pivoting of Júdice and Pires (1994), which turns all diodes with a wrong state at once and falls back to one at a time. It does this in a short backward Euler step right after the change. Such a step should ideally be small (Lei, 2022).

**After the change.** The trapezoidal rule answers a jump with a voltage that alternates in sign from sample to sample. Martí and Lin (1989) stop this with two backward Euler steps, each half a time step wide. Backward Euler is first order, so these steps cost accuracy (Tant and Driesen, 2018). The loop therefore makes them short, and three more solutions cancel their error. The time $r$ that remains until the next sample or known change has eight parts $\delta = r/8$. With the slope $f_k$ at $x_k$ the five solutions are

$$
\begin{aligned}
x_1 &= x_0 + \delta f_1 \cr
x_2 &= x_1 + \delta f_2 \cr
x_3 &= x_2 + \sqrt 3 (x_2 - x_1) + \delta f_3 \cr
x_4 &= x_3 + \tfrac{1}{2} (3 \sqrt 3 - 5) (x_3 - x_2) + \delta f_4 \cr
x_5 &= x_4 + \delta (f_4 + f_5) .
\end{aligned}
$$

They belong to the times $\delta$, $2\delta$, $(3 + \sqrt 3)\delta$, $6\delta$ and $8\delta$ after the change. The last three are second order. For $\dot x = \lambda x$ and $z = \lambda r$ the whole way gives

$$
x_5 = \frac{1 + \tfrac{3}{8} z + \tfrac{1}{32} z^2}{(1 - \tfrac{1}{8} z)^5}\ x_0 .
$$

This differs from $e^z x_0$ by about $0.009 z^3$, a ninth of the error of a trapezoidal step, and it vanishes for a fast mode. Together the five solutions are a diagonally implicit Runge-Kutta method (Alexander, 1977). Noda et al. (2009) proposed such a method for transient simulation. Here the two backward Euler steps come first for a reason. If a switch cuts off an inductor current, $x_1$ is the current that the network still allows. Nothing after $x_2$ uses $x_0$, so the old current does not come back.

Another change can cut this way short. Within its first quarter the loop then takes the straight line, because the slopes right after a jump can be very large, and after that a parabola as above.

If a change leaves less than half of its step, the five solutions are too close to each other to damp a fast mode. The next step then begins in the same way. In one of the [tests](../tests/test_control.py) a diode turns off just before a sample. The coil in front of it should have no voltage from then on. Without this rule its voltage would alternate between 0.3 V and −0.3 V in a 100 V circuit.

**Matrices.** A backward Euler step of width $w$ has the conductances $w/L$ and $C/w$. These are the trapezoidal values $h/(2L)$ and $2C/h$ for $h = 2w$, so all parts share one assembly. The five solutions after a change need one matrix. The loop keeps the factors for up to 256 combinations of switch state and width. A change that falls between two samples needs new factors for the shortened steps around it. Networks with up to 100 unknown nodes use dense Cholesky factors, larger ones sparse LU.

## Checks

The [validation script](../examples/validate_control.py) compares eight cases with solutions that do not use the package's equations. The [recorded results](../benchmarks/control.csv) hold every time step.

| Case | Compared with | Step | Largest difference |
| --- | --- | ---: | --- |
| 48 V feeder, fault between two samples | Matrix exponential | 20 µs | 37 mV of 79 V |
| PWM inverter with a delta load | Closed form | 20 µs | 1.3 mA of 6.7 A |
| Half-wave rectifier | Closed form | 20 µs | 30 µA of 7.2 A |
| Breaker after a fault | Closed form | 20 µs | 30 mA of 6.9 kA, opening time within 6 ns |
| Planned opening at a current zero, voltage of the bus | Matrix exponentials | 2 µs | 0.12 kV of 20 kV |
| 48 V to 12 V converter in closed loop | Matrix exponentials | 0.5 µs | 41 µA of 67 A, 7 µV of 12 V |
| The same converter at light load | Matrix exponentials | 0.5 µs | 0.24 mA of 67 A, 9 µV of 13 V |
| Three-phase diode rectifier | ngspice 42 | 20 µs | 10 mV of 670 V, 10 mA of 217 A |

Half the step makes each difference at least three times smaller. `simulate_switched`, which uses backward Euler, is off by 1.56 V in the first case and by 104 mA in the second at the same step.

The feeder and the inverter are the circuits of the [switching guide](switching.md) and the [inverter guide](inverter.md). The planned opening is the [example above](#plan-a-breaker-operation) with an event between two samples. For the converter, matrix exponentials carry the state from one switching instant to the next, and a root search finds where the diode turns off. The same control law runs on both sides. At light load the inductor current is zero during part of each period until the second load connects.

ngspice runs the rectifier as a separate deck with Gear integration and a largest step of 0.5 µs. Behavioural current sources stand for the diodes. The sources rise within 5 ms, so nothing jumps at the start. In our trials ngspice stopped before the end with the trapezoidal method and with tighter tolerances, because its time step became too small.

The [tests](../tests/test_control.py) also solve random diode networks for every combination of diode states and compare a control that does nothing with the fixed loop on four circuits. An event with `at_current_zero=True` has to give the same results as `now.trip` at the same sample, bit by bit.

To repeat the study, run

```sh
python -m pip install -e ".[test]"
python examples/validate_control.py --out benchmark-run
```

## Speed

| Run | Steps | Changes | Time |
| --- | ---: | ---: | ---: |
| Converter in closed loop, 4 ms at 0.5 µs | 8,000 | 1,600 | 348 ms |
| PWM inverter, 40 ms at 20 µs | 2,000 | 483 | 78 ms |
| Three-phase diode rectifier, 100 ms at 20 µs | 5,000 | 64 | 104 ms |
| Feeder with relay and breaker, 120 ms at 20 µs | 6,000 | 2 | 75 ms |

These are the shortest times of 28 runs on one thread of a cloud machine with an Intel Xeon processor at 2.1 GHz, with Python 3.13, NumPy 2.5 and SciPy 1.18. `simulate_switched` takes 890 ms for the inverter. A line with 1,927 nodes, a control and no changes takes 0.13 ms per step. Large networks also need new factors after each change between two samples.

## Limits

- **Solver.** Events, diodes and controls that change a switch or a resistor need the default sparse LU solver. A control that only sets sources and set-points runs with every solver, also with a simulated [quantum solver](quantum_solvers.md). None of these runs takes a voltage tolerance. [`simulate_switched`](switching.md) accepts the quantum solvers and a voltage tolerance for events, but no controls.
- **Samples.** A control sees the samples only. It misses an overcurrent that comes and goes between two of them. A diode that would conduct for less than a step can be missed as well.
- **Current chopping.** `now.switch` and a `SwitchEvent` open a switch even if it carries current. If this current flows through an inductor and has no other path, it is forced to zero at once. The voltage spike in the samples then depends on the time step. Give the current a path, such as a diode, or let the switch wait for a current zero with `now.trip` or [`at_current_zero=True`](#plan-a-breaker-operation).
- **Jumps of a source.** A step in a waveform, such as `qt.step`, is not treated as a change. It enters as a ramp over one time step, and so do all sources at t = 0 in a run from rest. Connect the source with a switch instead, which can also close at t = 0.
- **Wave fronts.** A jump that travels along a [transmission line](line.md) reaches the other end as a ramp of one time step. It is not treated as a change there.
- **Ideal devices.** Switches and diodes have no switching losses, reverse recovery or dead time. A control can add a dead time by setting the edges of two switches apart.

## References

- R. Alexander, "Diagonally Implicit Runge-Kutta Methods for Stiff O.D.E.'s," *SIAM Journal on Numerical Analysis*, vol. 14, no. 6, pp. 1006-1021, 1977. https://doi.org/10.1137/0714068
- J. J. Júdice and F. M. Pires, "A block principal pivoting algorithm for large-scale strictly monotone linear complementarity problems," *Computers & Operations Research*, vol. 21, no. 5, pp. 587-596, 1994. https://doi.org/10.1016/0305-0548%2894%2990106-6
- P. Kuffel, K. Kent and G. Irwin, "The implementation and effectiveness of linear interpolation within digital simulation," *International Journal of Electrical Power & Energy Systems*, vol. 19, no. 4, pp. 221-227, 1997. https://doi.org/10.1016/S0142-0615%2896%2900045-2
- S. Lei, "On Time Stepping Schemes Considering Switching Behaviors for Power System Electromagnetic Transient Simulation," arXiv:2203.14000, 2022. https://arxiv.org/abs/2203.14000
- J. R. Martí and J. Lin, "Suppression of numerical oscillations in the EMTP power systems," *IEEE Trans. Power Systems*, vol. 4, no. 2, pp. 739-747, 1989. https://doi.org/10.1109/59.193849
- T. Noda, K. Takenaka and T. Inoue, "Numerical Integration by the 2-Stage Diagonally Implicit Runge-Kutta Method for Electromagnetic Transient Simulations," *IEEE Trans. Power Delivery*, vol. 24, no. 1, pp. 390-399, 2009. https://doi.org/10.1109/TPWRD.2008.923397
- J. Tant and J. Driesen, "On the Numerical Accuracy of Electromagnetic Transient Simulation With Power Electronics," *IEEE Trans. Power Delivery*, vol. 33, no. 5, pp. 2492-2501, 2018. https://doi.org/10.1109/TPWRD.2018.2797259
