# Grid-forming inverters

`add_grid_forming_inverter` puts a three-phase inverter into a network that makes a voltage of its own, for example the inverter of a battery. It can supply an island alone, share the load with generators and other inverters, or work on a grid. The model is averaged, so it has the controls and the filter of the inverter but no switching ripple. Grid-forming inverters need version 1.0.0rc6 or later. The interface is experimental and can still change.

A [grid-following inverter](grid_following.md) measures the voltage of the grid and feeds a current into it. A grid-forming one [holds the voltage behind its filter nearly constant](https://www.nerc.com/comm/RSTC_Reliability_Guidelines/White_Paper_GFM_Functional_Specification.pdf) for the first instants after a disturbance, like a generator. Droops then change it slowly: more active power lowers the frequency, more reactive power the voltage.

## A first island

A 1 MVA inverter supplies a load of 400 kW. There is no other source.

```python
import qtransient as qt

net = qt.Circuit("island")
for phase in "abc":
    net.add_resistor(f"R{phase}", phase, "0", 480**2 / 400e3)
net.add_grid_forming_inverter("BESS", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60)

run = qt.simulate(net, dt=50e-6, t_end=1)
for name, scale, unit in (("p", 1e3, "kW"), ("v", 1, "V"), ("hz", 1, "Hz")):
    print(name, round(run.signals["BESS." + name][-1] / scale, 2), unit)
```

```text
p 400.03 kW
v 480.02 V
hz 59.76 Hz
```

The bridge waits for 50 ms and then raises its voltage within 100 ms. The load decides about the power. With a droop of 1 % the frequency falls by 0.6 Hz at rated power, so 40 % of it lower the frequency by 0.24 Hz.

## A data center leaves the grid

Servers of 1 MW, a chiller with a motor of 500 hp and 100 kW of other loads hang on a 480 V bus. A short circuit takes the voltage of the 13.8 kV grid away. A relay sees the low voltage and opens a static switch. From then on a battery with an inverter of 2 MVA is the only source. In one run this inverter is grid-forming. In the other it is grid-following, and its set-point is the power that the loads take.

![Voltage and frequency of the bus and speed of the chiller with both inverters](../examples/data_center_island.png)

With the grid-forming inverter the voltage is below 70 % for 11 ms and back above 90 % after 22 ms. Computers usually [ride through 20 ms without any voltage and half a second at 70 %](https://powerquality.blog/2022/02/04/iti-cbema-curve-application-note/). The current reaches its limit of 1.2 times the rated one, and the frequency settles at 59.56 Hz.

The grid-following inverter delivers the right power, but it has nothing to follow except the voltage that it makes itself. The frequency drifts beyond 200 Hz and the chiller slows down. A real inverter would trip.

The [script behind the figure](../examples/data_center_island.py) contains the network, the relay and the sources of its data.

## Share a load

Inverters with the same droop in per unit share the active power in proportion to their ratings, without any communication. The impedances between them do not matter, because the frequency is the same everywhere. The reactive power is shared less exactly, because the voltages differ.

```python
import qtransient as qt

net = qt.Circuit("two inverters")
for phase in "abc":
    net.add_resistor(f"R{phase}", phase, "0", 480**2 / 900e3)
    net.add_inductor(f"L{phase}", phase, f"far {phase}", 30e-6)
net.add_grid_forming_inverter("big", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60)
net.add_grid_forming_inverter("small", ["far a", "far b", "far c"], rated_va=500e3, rated_v=480, frequency_hz=60)

run = qt.simulate(net, dt=50e-6, t_end=1.5)
for name in ("big", "small"):
    print(f"{name}: {run.signals[name + '.p'][-1] / 1e3:.0f} kW at {run.signals[name + '.hz'][-1]:.2f} Hz")
```

```text
big: 600 kW at 59.64 Hz
small: 300 kW at 59.64 Hz
```

A [synchronous generator](synchronous_generator.md) shares the load in the same way through the droop of its governor. A [grid-following inverter](grid_following.md) follows the voltage of the island and feeds in its set-point, so solar inverters can join.

## The arguments

Per-unit values refer to `rated_va` and `rated_v`.

| Argument | Meaning |
| --- | --- |
| `nodes` | Three nodes for phases a, b and c |
| `rated_va`, `rated_v`, `frequency_hz` | Rated power of all phases, voltage between phases (RMS) and frequency |
| `p_w`, `q_var`, `v_pu` | Set-points, as numbers or functions of time. The inverter has rated frequency when it delivers `p_w`, and the voltage `v_pu` when it delivers `q_var`. Default 0, 0 and 1 |
| `dc` | Two nodes of a [DC side](battery.md#connect-the-inverter), for example of a battery. Without them the DC side is stiff |
| `filter_x_pu`, `filter_r_pu` | Reactance and resistance between bridge and terminals. Default 0.15 and 0.005 |
| `capacitor_pu`, `damping_pu` | Susceptance of the filter capacitors at the terminals and the resistor in series with each. Default 0.05 and 0.5 |
| `p_droop_pu` | How far the frequency falls between no load and rated active power. Default 0.01 |
| `q_droop_pu` | How far the voltage falls between no load and rated reactive power. Default 0.05 |
| `p_filter_s`, `q_filter_s`, `voltage_filter_s` | Time constants of the measured active power, reactive power and voltage. Default 10 ms each |
| `voltage_loop_s` | Time constant with which the control corrects the voltage at the terminals. Default 0.17 s |
| `current_limit_pu` | Largest current of the bridge. Default 1.2 |
| `current_loop_s` | Time constant with which the current follows its reference at the limit. Default 1 ms |
| `start_s` | Time at which the bridge starts. Default 50 ms. In a run that [starts in steady state](steady_start.md) it works from the beginning, unless you give a time |
| `rise_s`, `angle_deg` | Time in which it builds up a voltage and the angle of phase a, as for `qt.sine`, if it finds no voltage. Default 0.1 s and 0° |

Replace the default values by data of your inverter. Many of them are the example values of [REGFM_A1](https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-35110.pdf), a model for studies of large grids that the [Western Electricity Coordinating Council has approved](https://www.pnnl.gov/publications/new-grid-forming-inverter-models-help-utilities-plan-renewable-future). Its description also gives usual ranges:

| Value | REGFM_A1, example | REGFM_A1, range |
| --- | --- | --- |
| `filter_x_pu` | 0.15 | 0.05 to 0.25 |
| `p_droop_pu` | 0.01 | 0.005 to 0.05 |
| `q_droop_pu` | 0.05 | 0 to 0.2 |
| `p_filter_s`, `q_filter_s`, `voltage_filter_s` | 0.01 s | 0.01 to 0.1 s |
| `voltage_loop_s`, one over the integral gain | 0.17 s | 0.07 to 0.33 s |
| `current_limit_pu` | 2 | 1.5 to 3 |

A limit of 2 needs a bridge that is built for it. [Usual limits](https://vbn.aau.dk/files/515391827/A_Review_of_Current_Limiting_Control_of_Grid_Forming_Inverters_Under_Symmetrical_Disturbances.pdf) lie between 1.2 and 2. The capacitors are those of the [grid-following inverter](grid_following.md#the-arguments), whose guide names their sources. The other values are our choice.

## Read the results

`run.i("BESS.a")`, `run.i("BESS.b")` and `run.i("BESS.c")` are the currents out of the terminals. `run.signals` holds one value per sample of

| Name | Signal |
| --- | --- |
| `BESS.p`, `BESS.q` | Active and reactive power into the network, in W and var |
| `BESS.v` | Magnitude of the voltage between phases at the terminals (RMS) |
| `BESS.hz` | Frequency of the inverter |
| `BESS.delta` | Angle of the source against `qt.sine` with rated frequency and angle zero, in degrees |
| `BESS.id`, `BESS.iq` | Current of the bridge along the voltage of the source and across it, as peak values |
| `BESS.e` | Voltage between phases that the bridge gives (RMS) |

With `dc` there are also the current `run.i("BESS.dc")` into the inverter at plus and the signal `BESS.m`, the share that `BESS.e` has of the largest voltage that the DC side allows.

## Bring the frequency back

After a change of the load the droop leaves a deviation of the frequency. A slower [control](control.md) removes it by moving a set-point with `now.set`. In power systems this is called secondary control. This one takes the present power as the new set-point ten times per second. A load of 300 kW is connected at 0.52 s.

```python
import qtransient as qt

@qt.control.every(0.1)
def restore(now):
    """Take the present power as the new set-point. Then the droop gives 60 Hz."""
    now.set("BESS.p_w", now.signal("BESS.p"))

for control in (None, restore):
    net = qt.Circuit("island")
    for phase in "abc":
        net.add_resistor(f"R{phase}", phase, "0", 480**2 / 400e3)
        net.add_switch(f"S{phase}", phase, f"more {phase}", closed=False)
        net.add_resistor(f"M{phase}", f"more {phase}", "0", 480**2 / 300e3)
    net.add_grid_forming_inverter("BESS", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60)
    more = [qt.SwitchEvent(0.52, f"S{phase}", True) for phase in "abc"]
    run = qt.simulate(net, dt=50e-6, t_end=1, control=control, events=more)
    before, after, end = (run.signals["BESS.hz"][round(t / 50e-6)] for t in (0.5, 0.59, 1))
    print(f"before the step {before:.2f} Hz, after it {after:.2f} Hz, at the end {end:.2f} Hz")
```

```text
before the step 59.76 Hz, after it 59.58 Hz, at the end 59.58 Hz
before the step 60.00 Hz, after it 59.82 Hz, at the end 60.00 Hz
```

## Inertia

A larger `p_filter_s` lets the frequency change more slowly. Droop with a filter [acts like the inertia and damping of a machine](https://www.sintef.no/en/publications/publication/1038500). With the time constant $T$ of the filter and the droop $m$ its inertia constant is

$$
H = \frac{T}{2m} .
$$

Here an unloaded inverter picks up 500 kW.

```python
import qtransient as qt

for p_filter_s in (10e-3, 100e-3):
    net = qt.Circuit("island")
    for phase in "abc":
        net.add_switch(f"S{phase}", phase, f"load {phase}", closed=False)
        net.add_resistor(f"R{phase}", f"load {phase}", "0", 480**2 / 500e3)
    net.add_grid_forming_inverter("BESS", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60,
                                  p_filter_s=p_filter_s)
    run = qt.simulate(net, dt=50e-6, t_end=1, events=[qt.SwitchEvent(0.5, f"S{phase}", True) for phase in "abc"])
    early, late = (run.signals["BESS.hz"][round(t / 50e-6)] for t in (0.52, 1))
    print(f"H = {p_filter_s / 0.02:.1f} s: {early:.2f} Hz after 20 ms, {late:.2f} Hz at the end")
```

```text
H = 0.5 s: 59.74 Hz after 20 ms, 59.70 Hz at the end
H = 5.0 s: 59.95 Hz after 20 ms, 59.70 Hz at the end
```

## A fast measurement on a strong grid

Grid-following inverters can become unstable on weak grids, grid-forming ones [on strong grids](https://arxiv.org/pdf/2105.13094). There a small change of the angle moves much power. The smallest time constant in the range of REGFM_A1 is 10 ms. This script also tries smaller ones, with a droop of 5 %.

```python
import numpy as np
import qtransient as qt

def strong_grid(p_filter_s):
    """The inverter delivers 500 kW at a short-circuit ratio of 20."""
    ohm = 480**2 / 1e6 / 20
    net = qt.Circuit("strong grid")
    for phase, angle in zip("abc", (0, -120, 120)):
        source = qt.sine(480 * (2 / 3)**0.5, 60, angle)
        net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=ohm / 101**0.5)
        net.add_inductor(f"L{phase}", f"grid {phase}", phase, 10 * ohm / 101**0.5 / (2 * np.pi * 60))
    return net.add_grid_forming_inverter("BESS", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60,
                                         p_droop_pu=0.05, p_filter_s=p_filter_s,
                                         p_w=lambda t: 500e3 * np.interp(t, (0.1, 0.2), (0, 1)))

for p_filter_s in (2e-3, 5e-3, 10e-3):
    run = qt.simulate(strong_grid(p_filter_s), dt=50e-6, t_end=0.5)
    power = run.signals["BESS.p"][run.t > 0.45] / 1e3
    print(f"filter of {1e3 * p_filter_s:.0f} ms: power from {power.min():.0f} to {power.max():.0f} kW")
```

```text
filter of 2 ms: power from -251 to 1174 kW
filter of 5 ms: power from 499 to 501 kW
filter of 10 ms: power from 500 to 500 kW
```

With 2 ms an oscillation of 56 Hz grows. The eigenvalues of the linearized equations predict it, and the runs follow them at every time step:

| `p_filter_s` | Oscillation | Eigenvalue | Run at 50 µs | Run at 5 µs |
| --- | --- | --- | --- | --- |
| 2 ms | 56.4 Hz | 15.4 1/s | 15.6 1/s | 15.6 1/s |
| 3 ms | 55.8 Hz | 5.4 1/s | 5.6 1/s | 5.6 1/s |
| 5 ms | 56.2 Hz | -8.4 1/s | -8.3 1/s | -8.3 1/s |
| 10 ms | 57.9 Hz | -17.4 1/s | -17.4 1/s | -17.4 1/s |

A positive rate means that the oscillation grows. The runs begin before the voltage control has settled, so their rates differ a little from the eigenvalues.

## Choose the time step

The [validation script](../examples/validate_grid_forming.py) solves the same inverter as differential equations, without a fixed time step. These are the largest errors of the simulation in four runs:

- **Short circuit.** The inverter supplies an island. Its terminals are shorted for 60 ms.
- **Sag.** The voltage of a grid falls to 40 % for 100 ms and its angle jumps by 20°.
- **One phase.** Only one phase of the grid falls, to 30 %.
- **Empty battery.** The inverter supplies an island from a battery that is almost empty, so the DC voltage limits it.

| Time step | Current, short circuit | Voltage, short circuit | Current, sag | Voltage, sag | Current, one phase | Current, empty battery |
| --- | --- | --- | --- | --- | --- | --- |
| 50 µs | 22 A | 1.9 V | 0.29 A | 0.15 V | 0.80 A | 0.17 A |
| 20 µs | 4.0 A | 0.25 V | 0.045 A | 0.025 V | 0.13 A | 0.028 A |
| 10 µs | 1.3 A | 0.069 V | 0.011 A | 0.0062 V | 0.030 A | 0.0070 A |
| 5 µs | 0.34 A | 0.018 V | 0.0033 A | 0.0016 V | 0.0078 A | 0.0018 A |
| Largest value | 2.29 kA | 419 V | 2.08 kA | 407 V | 2.03 kA | 1.46 kA |

The method is second order, and a step of 50 µs is enough for most runs. The error in the short circuit comes from the discharge of the filter capacitors, whose time constant is only 78 µs. Before the fault and from 5 ms after its end on the current in this run is at most 0.17 A off at 50 µs.

## The model

**Frame.** Voltages and currents are [space vectors](grid_following.md#the-model) in per unit. The controls see them in a frame that turns with the angle $\theta$ of the source, so its voltage $E$ is real.

**A source behind the filter.** With the voltage $v$ at the terminals, the current $i$ of the filter inductor and the impedance $z = r + j x \omega / \omega_0$ of the filter, the bridge gives the voltage $e$, and

$$
\frac{x}{\omega_0} \frac{di}{dt} = e - v - z i .
$$

As long as the current is below its limit, $e = E$. There are no fast inner loops for voltage and current. Droop controls without them [stay stable over a wider range](https://www.pnnl.gov/publications/comparative-study-two-widely-used-grid-forming-droop-controls-microgrid-small-signal).

**Droops.** The measured power $\bar P$ and $\bar Q$ and the measured voltage $\bar v$ follow the true values as first-order lags. With the droops $m_p$ and $m_q$, the set-points $P_0$, $Q_0$ and $V_0$ and the time constant $T_v$ from `voltage_loop_s`

$$
\frac{d\theta}{dt} = \omega = \omega_0 \left( 1 + m_p (P_0 - \bar P) \right),\qquad
T_v \frac{dE}{dt} = V_0 - m_q (\bar Q - Q_0) - \bar v .
$$

The power is that at the terminals. The controls compute it from $i$ and subtract the current of the capacitors at rated frequency.

**Current limit.** A current controller with the time constant $\tau$ from `current_loop_s` gets the reference

$$
i^\ast = i + \frac{\tau \omega_0}{x} \left( E - v - (1 + k) z i \right),
$$

which is shortened to the limit $I$ if it is longer. The bridge then gives

$$
e = v + z i + \frac{x}{\tau \omega_0} (i^\ast - i) ,\qquad \text{so} \qquad \tau \frac{di}{dt} = i^\ast - i .
$$

Without a limit and with $k = 0$ this is $e = E$. While the source would drive too much current, the reactance seems to grow, with a time constant of 5 ms:

$$
5\thinspace\mathrm{ms} \cdot \frac{dk}{dt} = \max\left( \frac{|E - v|}{|z| I} - 1,\ 0 \right) - k .
$$

So the current stays below its limit at every instant. If the fault lasts, it takes the angle that the filter alone would give it. That is the rule of REGFM_A1. During this time $\bar v$ follows $|v + E - e|$, the voltage without the limit, so the control of the voltage does not wind up.

**DC side.** With `dc` the peak value of a phase is at most $v_{dc}/\sqrt 3$. If $e$ is larger, the bridge gives this voltage in the same direction. The DC side gives the power of the bridge, $v_{dc} i_{dc} = \tfrac{3}{2} \mathrm{Re}(e i^\ast)$ with the complex conjugate of the current.

**Start.** In a run from rest only the capacitors are connected until `start_s`. If the terminals then have at least 10 % of the rated voltage, the source takes over the magnitude, the angle and the frequency of the last cycle, and no current flows at first. Otherwise its voltage rises to $V_0$ within `rise_s`. With `start_s=0` it always does this. With `dc` the bridge also waits until the DC voltage reaches the peak of the voltage between two phases. If the run [starts in steady state](steady_start.md), it begins at the point where its droops fit the network.

**Together with the network.** The simulation solves these equations and those of the network at once in every step, like the equations of a [user-defined model](models.md#how-the-equations-are-solved). So no control acts late. The inverter does not enter the nodal matrix, and circuits with it run with every linear solver, also with a simulated [quantum solver](quantum_solvers.md).

## Checks

The reference writes the inverter in amperes and volts for the three phases, with a Park transformation for the controls. SciPy solves these differential equations with a tolerance of 1e-11. It shares no code with the model. The [recorded results](../benchmarks/grid_forming.csv) hold every time step and quantity, also the frequency, the voltage of the bridge and the DC side. For the strong grid the script linearizes the same equations and fits the oscillation of each run ([growth rates](../benchmarks/grid_forming_stability.csv)).

The [tests](../tests/test_grid_forming.py) also compare

- the steady state of an island and of a grid with 59.9 Hz with phasors and droops,
- the start on a live grid and without a voltage,
- the current in a long short circuit and in an overload with the equations above,
- the frequency after a load step with the swing equation of a machine,
- the power of the DC side with that at the terminals and the losses,
- two inverters of half the size with one, and
- HHL with sparse LU.

They also run set-points that a control moves, a solar inverter in the island and a ground fault in an island without a ground.

To repeat the comparison, run

```sh
python -m pip install -e ".[test]"
python examples/validate_grid_forming.py --out benchmark-run
```

## Against PSCAD

PSCAD/EMTDC 5.0.2 ran three cases with four time steps each. Three sources that follow a signal stand for the averaged bridge, and about 90 blocks of the master library form the droops, the control of the voltage and the current limit. The exact solution shows how far each program is off.

- **Island.** The voltage of the grid falls to zero, and the impedance of the grid remains as the load of an island.
- **Sag.** The voltage of the grid falls to 40 % for 100 ms and turns by 20°. The current reaches its limit.
- **Strong grid.** The short-circuit ratio is 20, the droop 5 % and `p_filter_s` 2 ms, so an oscillation grows.

These are the largest errors at a 20 µs step, over samples every 400 µs:

| Case | Current, PSCAD | Current, qtransient | Voltage, PSCAD | Voltage, qtransient |
| --- | --- | --- | --- | --- |
| Island | 0.64 A | 0.0077 A of 1.65 kA | 0.17 V | 0.0067 V of 401 V |
| Sag | 194 A | 0.045 A of 2.08 kA | 12 V | 0.021 V of 402 V |
| Strong grid | 59 A | 0.026 A of 1.26 kA | 0.16 V | 0.0015 V of 394 V |

PSCAD computes the controls before it solves the network, so they [can lag the measured voltages and currents by one step](https://www.pscad.com/webhelp/EMTDC/Program_Structure/dsdyn_and_dsout_subroutines.htm). This matters most in the sag, while the current is at its limit. To test the explanation, the script also gives the same controls to qtransient as a [control function](control.md#what-a-control-can-do), which acts one step late too. In the sag this late copy makes the same error as PSCAD:

| Time step | Error of PSCAD | Error of the late copy | Between the two |
| --- | --- | --- | --- |
| 50 µs | 313 A | 314 A | 5.6 A |
| 20 µs | 194 A | 193 A | 2.2 A |
| 10 µs | 78 A | 78 A | 1.1 A |
| 5 µs | 36 A | 36 A | 0.53 A |

So the delay explains the error, and PSCAD's drawing solves the same equations.

On the strong grid both programs show the instability at every step. In PSCAD the oscillation grows at 15.4 1/s at 50 µs and at 15.8 1/s at 5 µs. In qtransient it grows at 15.9 1/s at every step, like the exact solution. For a [grid-following inverter on a weak grid](grid_following.md#against-pscad) the same delay hides the instability.

The [PSCAD output](../examples/pscad/results) is archived with [every error](../examples/pscad/pscad_grid_forming_summary.csv), [the late copy](../examples/pscad/pscad_grid_forming_delay.csv) and [every growth rate](../examples/pscad/pscad_grid_forming_stability.csv), so the comparison runs without PSCAD:

```sh
python examples/pscad/compare_grid_forming_with_pscad.py --out benchmark-run
```

The [script that drew the cases](../examples/pscad/run_grid_forming_benchmark.py) runs on Windows with PSCAD 5 and its Python library `mhi.pscad`. It opens a PSCAD window of its own. Double-click `run_grid_forming_benchmark.bat` to start it.

## Speed

| Run | Time per step |
| --- | ---: |
| One inverter | 0.13 ms |
| 5 inverters | 0.26 ms |
| 20 inverters | 0.75 ms |

These are medians of seven runs with 2,000 steps each, on one thread of a cloud machine with an Intel Xeon processor at 2.1 GHz, Python 3.13, NumPy 2.5 and SciPy 1.18. The inverters share a load through cables of their own.

## Limits

- **Averaged bridge.** There is no switching ripple and no harmonic of the modulation. The [PWM inverter](inverter.md) has switches.
- **Ideal current limiter.** It sees the voltage at the terminals without delay and without a filter. A real controller has both, so do not use this model to study resonances between the filter and the controller.
- **No limits of the power.** REGFM_A1 also limits the active and the reactive power. Here only the current has a limit. In an overloaded island the voltage falls, and the frequency does not.
- **Long faults.** During a fault the inverter delivers less than its set-point, so the droop raises its frequency. With a droop of 1 % and a set-point of rated power its angle gains 2.2° on the grid every 10 ms. After a long fault or with a large droop it loses synchronism, like a generator. Real inverters have extra controls against this.
- **One controller for both sequences.** During an unbalanced fault the measured power and voltage ripple with twice the grid frequency.
- **Stiff DC side.** Without the argument `dc` the DC voltage is not modelled and does not limit the bridge. The bridge has no diodes.
- **No protection.** The inverter never trips. Connect it through switches and open them with a [control](control.md). Use `now.trip` or a `SwitchEvent` with [`at_current_zero=True`](control.md#plan-a-breaker-operation), which wait for the zero of each current. Without this option a `SwitchEvent` interrupts the current of the inductor at once, and the voltage jumps.
- **No voltage tolerance.** Circuits with an inverter run without `accuracy`.
