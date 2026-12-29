# Events, controls and diodes

`qt.simulate` also runs circuits that change during the run. There are three ways to change one, and they work together.

- **Events** happen at times known before the run: `events=[qt.SwitchEvent(8e-3, "fault", True)]`.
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

**Results.** `run.events` lists every change of a switch, resistor or diode with its exact time. `run.signals` holds the recorded values. Each one stays until the next.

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

**Which diodes.** Inductor currents and capacitor voltages carry over. After a change the state of every diode has to agree with its voltage. This is a linear complementarity problem. The diode current above rises steadily with the voltage, so the problem has one solution. The loop finds it with the block pivoting of Júdice and Pires (1994), which turns all diodes with a wrong state at once and falls back to one at a time. It does this in a short backward Euler step right after the change. Such a step should ideally be small (Lei, 2022).

**After the change.** The trapezoidal rule answers a jump with a voltage that alternates in sign from sample to sample. Martí and Lin (1989) stop this with two backward Euler steps, each half a time step wide. Backward Euler is first order, so these steps cost accuracy (Tant and Driesen, 2018). The loop therefore makes them short, a tenth of the time step $\Delta t$ each. A backward Euler step of width $w$ is off by about $w^2 x''/2$, where $x''$ is the second derivative of the current or voltage. Two short steps leave $0.01 \Delta t^2 x''$, two half steps $0.25 \Delta t^2 x''$.

The time $r$ that remains until the next sample or known change is covered by one step of the two-stage diagonally implicit Runge-Kutta method (Alexander, 1977), which Noda et al. (2009) proposed for transient simulation. For $\dot x = f(x)$ it reads

$$
x_1 = x_0 + \gamma r f(x_1),\qquad
x_2 = x_0 + (1-\gamma) r f(x_1) + \gamma r f(x_2),\qquad
\gamma = 1 - \tfrac{1}{\sqrt 2}.
$$

It is second order and damps fast modes. Both parts are needed. If a switch cuts off an inductor current $i_0$, the Runge-Kutta step alone ends with the voltage $\sqrt 2 L i_0/(\gamma r)$ instead of zero, and the trapezoidal rule would carry it on as an oscillation. The short steps come first and remove the jump.

If a change leaves less than $0.3 \Delta t$ of its step, all three parts are too short to damp a fast mode. The next step then begins with the short steps as well. In one of the [tests](../tests/test_control.py) a diode turns off just before a sample. The coil in front of it should have no voltage from then on. Without this rule its voltage would alternate between 2.6 V and −2.6 V in a 100 V circuit.

**Matrices.** A backward Euler step of width $w$ has the conductances $w/L$ and $C/w$. These are the trapezoidal values $h/(2L)$ and $2C/h$ for $h = 2w$, so all parts share one assembly. The loop keeps the factors for up to 256 combinations of switch state and width. A change that falls between two samples needs new factors for the shortened steps around it. Networks with up to 100 unknown nodes use dense Cholesky factors, larger ones sparse LU.

## Checks

The [validation script](../examples/validate_control.py) compares seven cases with solutions that do not use the package's equations. The [recorded results](../benchmarks/control.csv) hold every time step.

| Case | Compared with | Step | Largest difference |
| --- | --- | ---: | --- |
| 48 V feeder, fault between two samples | Matrix exponential | 20 µs | 33 mV of 79 V |
| PWM inverter with a delta load | Closed form | 20 µs | 1.4 mA of 6.7 A |
| Half-wave rectifier | Closed form | 20 µs | 29 µA of 7.2 A |
| Breaker after a fault | Closed form | 20 µs | 28 mA of 6.9 kA, opening time within 6 ns |
| 48 V to 12 V converter in closed loop | Matrix exponentials | 0.5 µs | 1.4 mA of 67 A, 0.16 mV of 12 V |
| The same converter at light load | Matrix exponentials | 0.5 µs | 5.0 mA of 67 A, 1.1 mV of 13 V |
| Three-phase diode rectifier | ngspice 42 | 20 µs | 9 mV of 670 V, 11 mA of 217 A |

Half the step makes each difference at least three times smaller. `simulate_switched`, which uses backward Euler, is off by 1.56 V in the first case and by 104 mA in the second at the same step.

The feeder and the inverter are the circuits of the [switching guide](switching.md) and the [inverter guide](inverter.md). For the converter, matrix exponentials carry the state from one switching instant to the next, and a root search finds where the diode turns off. The same control law runs on both sides. At light load the inductor current is zero during part of each period until the second load connects.

The archived ngspice 42 run used a separate rectifier deck with Gear integration and a maximum step of 0.5 µs. The script now uses 0.125 µs. With ngspice 47 on Windows, reducing that maximum from 0.5 to 0.125 µs changed the largest line-current difference at a qtransient step of 5 µs from 6.43 to 0.785 mA. Halving the reference step once more changed the sampled reference currents by less than 1.1 µA. The convergence criterion is unchanged. Behavioural current sources stand for the diodes. The sources rise within 5 ms, so nothing jumps at the start. In our trials ngspice stopped before the end with the trapezoidal method and with tighter tolerances, because its time step became too small.

The [tests](../tests/test_control.py) also solve random diode networks for every combination of diode states and compare a control that does nothing with the fixed loop on four circuits.

To repeat the study, run

```sh
python -m pip install -e ".[test]"
python examples/validate_control.py --out benchmark-run
```

## Speed

| Run | Steps | Changes | Time |
| --- | ---: | ---: | ---: |
| Converter in closed loop, 4 ms at 0.5 µs | 8,000 | 1,600 | 166 ms |
| PWM inverter, 40 ms at 20 µs | 2,000 | 483 | 42 ms |
| Three-phase diode rectifier, 100 ms at 20 µs | 5,000 | 64 | 56 ms |
| Feeder with relay and breaker, 120 ms at 20 µs | 6,000 | 2 | 49 ms |

These are medians of seven runs on one thread, in a virtual machine on a desktop computer with an Intel Core Ultra 7 265K, Python 3.10, NumPy 2.2.6 and SciPy 1.15.3. `simulate_switched` takes 574 ms for the inverter. For a line with 1,926 nodes and no changes, a control that does nothing raises the time for 2,000 steps from 213 ms to 311 ms. Large networks also need new factors after each change between two samples.

## Limits

- **Solver.** Events, diodes and controls that change a switch or a resistor need the default sparse LU solver. A control that only sets sources and set-points runs with every solver, also with a simulated [quantum solver](quantum_solvers.md). None of these runs takes a voltage tolerance. [`simulate_switched`](switching.md) accepts the quantum solvers and a voltage tolerance for events, but no controls.
- **Samples.** A control sees the samples only. It misses an overcurrent that comes and goes between two of them. A diode that would conduct for less than a step can be missed as well.
- **Current chopping.** `now.switch` opens a switch even if it carries current. If this current flows through an inductor and has no other path, it is forced to zero at once. The voltage spike in the samples then depends on the time step. Give the current a path, such as a diode, or use `now.trip`.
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
