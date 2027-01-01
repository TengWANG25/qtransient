# qtransient

[![tests](https://github.com/TengWANG25/qtransient/actions/workflows/tests.yml/badge.svg)](https://github.com/TengWANG25/qtransient/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/qtransient)](https://pypi.org/project/qtransient/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Documentation](https://tengwang25.github.io/qtransient/) · [Tutorials](notebooks/README.md) · [What it simulates](#what-you-can-simulate) · [Validation](#how-it-was-checked) · [Quantum solver research](docs/quantum_solvers.md)

qtransient simulates electromagnetic transients (EMT) and power flow in Python. Describe a circuit in a few lines, run it and read every voltage and current as a NumPy array. Controllers and relays are Python functions that act on the running circuit.

![Open-end voltages of a 230 kV line after energization](examples/first_simulation.png)

## Install

Use Python 3.10 or later in a virtual environment.

```bash
python -m pip install qtransient
```

The package needs only NumPy and SciPy. Version 1.0 is a release candidate for now. The [changelog](CHANGELOG.md) says what is new, and the [migration guide](docs/api_compatibility.md) lists what changed since 0.3.0.

## First simulation

Energize a 230 kV, 100 km line whose far end is open. The three breaker poles close together at the voltage peak of phase a.

```python
import qtransient as qt

def pi_section(net, start, end, r, l, c):
    net.add_resistor(f"R{start}", start, f"{start}m", r)
    net.add_inductor(f"L{start}", f"{start}m", end, l)
    net.add_capacitor(f"C{start}s", start, "0", c / 2)
    net.add_capacitor(f"C{start}r", end, "0", c / 2)

peak = 230e3 * (2 / 3) ** 0.5  # V, phase to ground
net = qt.Circuit("line energization")
for phase, angle in zip("abc", (90, -30, 210)):
    source = qt.sine(peak, 60, angle)
    net.add_voltage_source(f"V{phase}", f"s{phase}", "0", source, r_series=3.8)
    net.add_inductor(f"Ls{phase}", f"s{phase}", f"{phase}0", 0.1)
    for k in range(10):  # ten sections of 10 km
        pi_section(net, f"{phase}{k}", f"{phase}{k + 1}", 0.5, 12.945e-3, 89e-9)

run = qt.simulate(net, dt=10e-6, t_end=50e-3)
for phase in "abc":
    print(phase, round(abs(run.v(f"{phase}10")).max() / peak, 2), "pu")
```

```text
a 2.31 pu
b 1.55 pu
c 1.59 pu
```

The open end of phase a reaches 2.31 times the peak of the source voltage. As in any EMT study, check the result with a finer model. A quarter of the time step and four times as many sections give 2.27 pu. A [travelling-wave line](#add-a-transmission-line) needs no sections and gives 2.25 pu. The [script behind the figure](examples/first_simulation.py) names the source of the line data.

Read results with `run.t`, `run.v(node)` and `run.i(element)`. Units are volts, amperes, ohms, henries, farads and seconds. A run keeps all results unless you [choose those that you need](docs/case_to_circuit.md#large-networks).

## What you can simulate

| Study | Use | Start here |
| --- | --- | --- |
| Energization and other transients in fixed circuits | `qt.simulate` | [First simulation](#first-simulation), [tutorial 1](notebooks/01_line.ipynb) |
| Faults, breakers and load changes at set times | `qt.simulate` with `events` | [Example](#apply-and-clear-a-fault), [guide](docs/control.md), [tutorial 5](notebooks/05_fault_clearing.ipynb) |
| Changes in a network that is in steady state, at the operating point of a power flow | `qt.simulate` with `start="steady"` | [Example](#start-in-steady-state), [guide](docs/steady_start.md) |
| Faults in a known grid, from its PSS/E or MATPOWER file | `powerflow.to_circuit` | [Example](#simulate-a-power-flow-case), [guide](docs/case_to_circuit.md) |
| Generators of a grid with their own data, from its DYR file of PSS/E | `powerflow.load_psse_dyr` | [Example](docs/psse.md#a-grid-with-and-without-stabilizers), [guide](docs/psse.md#read-dynamic-data) |
| Controllers, relays and converters in closed loop | `qt.simulate` with `control` | [Example](#close-a-control-loop), [guide](docs/control.md) |
| Diode rectifiers for one or three phases | `add_rectifier` | [Example](#add-a-rectifier), [guide](docs/rectifier.md) |
| Grid-following inverters of solar plants, with their controls | `add_grid_following_inverter` | [Example](#add-a-grid-following-inverter), [guide](docs/grid_following.md) |
| Grid-forming inverters, for example of a battery that supplies an island | `add_grid_forming_inverter` | [Example](#add-a-grid-forming-inverter), [guide](docs/grid_forming.md) |
| Battery storage with its state of charge, on the DC side of an inverter | `add_battery` | [Example](docs/battery.md#a-first-battery-storage), [guide](docs/battery.md) |
| Induction motors with one or two cages, their shaft and load | `add_induction_motor` | [Example](#start-an-induction-motor), [guide](docs/induction_motor.md) |
| Single-phase motors of air conditioners, one or many at once | `add_single_phase_motor` | [Example](#stall-an-air-conditioner), [guide](docs/single_phase_motor.md) |
| All loads of a substation: motors, air conditioners, electronics and static load | `add_composite_load` | [Example](#add-a-composite-load), [guide](docs/composite_load.md) |
| Data centers whose power supplies change to their batteries in a voltage dip, and whose drives can have a diode bridge | `add_data_center` | [Example](#add-a-data-center), [guide](docs/data_center.md) |
| Synchronous generators with their exciter, governor, turbine and stabilizer | `add_synchronous_generator` | [Example](#add-a-synchronous-generator), [guide](docs/synchronous_generator.md), [controls](docs/generator_controls.md) |
| User-defined models, for example of a surge arrester or a constant-power load | `add_model` | [Example](#add-a-user-defined-model), [guide](docs/models.md) |
| Transmission lines with travelling waves | `add_line` | [Example](#add-a-transmission-line), [guide](docs/line.md) |
| Three-phase transformers from their nameplate | `add_transformer` | [Example](#add-a-transformer), [guide](docs/transformer.md) |
| Three-phase PWM inverter with a delta or wye load | `three_phase_inverter` | [Example](#run-a-three-phase-inverter), [guide](docs/inverter.md), [tutorial 6](notebooks/06_inverter.ipynb) |
| Synchronous buck converter | `synchronous_buck` | [Guide](docs/switching.md#three-phases-and-a-buck-converter) |
| Magnetically coupled windings | `add_mutual_inductance` | [Guide](docs/mutual.md) |
| Switching overvoltages over random closing times | `closing_angle_peaks`, `two_percent_value` | [Guide](docs/statistical_switching.md) |
| AC and DC power flow | `qt.powerflow` | [Example](#solve-a-power-flow), [guide](docs/power_flow.md), [tutorial 3](notebooks/03_power_flow.ipynb) |
| Reading and writing PSS/E files | `load_psse_raw`, `load_psse_dyr`, `write_psse_raw` | [Guide](docs/psse.md) |

## What it cannot do yet

- **More ready-made converters.** Grid-following and grid-forming inverters with an averaged bridge and a PI controller are included. There is no thyristor bridge, so you write its control yourself.
- **Nonlinear devices.** There is no built-in surge arrester. Write it as a [user-defined model](docs/models.md). The cores of transformers and motors do not saturate, so a run shows no inrush current. Switches and diodes have no switching losses.
- **Lines with frequency-dependent data.** Resistance and inductance of a line are constant, and parallel circuits do not couple.
- **Initial conditions.** A run starts at rest or in [steady state](docs/steady_start.md). Diodes and user-defined models are not in steady state yet and join at t = 0. Only the diodes in the drives of a [data center](docs/data_center.md#drives-with-a-diode-bridge) are.
- **Dynamic data of a grid.** The [reader for DYR files](docs/psse.md#read-dynamic-data) of PSS/E knows 33 models of generators, their controls and composite loads. If a file has others, you choose what to take instead. Loads without data are impedances. DC lines and FACTS devices are missing.
- **Reactive limits.** AC power flow does not enforce the reactive power limits of generators.

The [roadmap](ROADMAP.md) lists planned work.

## How it was checked

| Compared with | Result |
| --- | --- |
| PSCAD/EMTDC 5.0.2 | Nine runs of a two-section line and an RLC circuit agree to within 1e-12 V at every sample with `start="pscad"` ([study](docs/pscad.md)). Eight runs with a three-phase transformer, in seven vector groups, agree to within 1e-5 V at voltages up to 188 kV ([study](docs/transformer.md#against-pscad)), and six runs with a transmission line to within 2e-6 V at up to 420 kV ([study](docs/line.md#against-pscad)). In 24 runs with diode rectifiers both programs approach the exact solution as the step shrinks. At 20 µs their line currents are at most 0.45 A apart, with peaks of up to 1.54 kA ([study](docs/rectifier.md#against-pscad)). With a grid-following inverter PSCAD approaches the exact solution too, but its control blocks act one step late. During a sag its current is up to 29 A off at 20 µs, with a peak of 1.90 kA. On a weak grid the delay hides an instability at every step from 50 down to 5 µs ([study](docs/grid_following.md#against-pscad)). With a grid-forming inverter the delay matters most at the current limit. During a sag PSCAD's current is up to 194 A off at 20 µs, with a peak of 2.08 kA ([study](docs/grid_forming.md#against-pscad)). With an almost empty battery behind the inverter PSCAD's current is up to 34 A off at 20 µs, with a peak of 1.39 kA ([study](docs/battery.md#against-pscad)). PSCAD's induction motors use the voltage of the step before. During a start its current is up to 2.4 A off at 20 µs, with a peak of 445 A ([study](docs/induction_motor.md#against-pscad)). So do its synchronous generators. When one of them feeds an island, its current is up to 59 A off at 20 µs, with a peak of 3.60 kA ([study](docs/synchronous_generator.md#against-pscad)). Data centers are compared with [DC-EMT](https://arxiv.org/abs/2611.10179), a model with 40 power supplies and 40 drives. In four voltage dips the power supplies leave the grid and return within 2 ms of it. With a diode bridge for the drives the power from the grid is within 4.7 MW of 57 MW, and with a constant power for them it is up to 28 MW off for 0.2 s ([study](docs/data_center.md#against-pscad)) |
| ngspice 47 | On the same line, energized with 1 V, the voltages differ by at most 5.4 mV at a 5 µs step, and the difference halves with the step ([study](docs/spice.md)). The winding currents of the PWM inverter, 3.85 A RMS, differ by at most 27 mA at that step ([study](docs/inverter_spice.md)). A three-phase diode rectifier differs from ngspice 42 by at most 10 mV of 670 V at a 20 µs step ([study](docs/control.md#checks)) |
| Exact solutions | Six runs converge to the matrix exponential of their state equations as the step shrinks ([study](docs/validation.md)). Seven cases with faults, PWM, breakers, a diode and a digital controller converge at second order ([study](docs/control.md#checks)), and so do two transformers with a ground fault ([study](docs/transformer.md#checks)). A 230 kV line that trips and recloses comes within 3.2 A of 1.94 kA at a 10 µs step ([study](docs/line.md#choose-the-time-step)), and within 2.7 A of 1.92 kA if the run starts in steady state ([study](docs/steady_start.md#checks)). A rectifier during a voltage sag comes within 0.17 A of 2.40 kA at 20 µs ([study](docs/rectifier.md#choose-the-time-step)). A grid-following inverter that rides through a sag comes within 0.21 A of 1.90 kA at 20 µs, and on a weak grid its oscillation grows as the eigenvalues predict ([study](docs/grid_following.md#choose-the-time-step)). A grid-forming inverter comes within 0.045 A of 2.08 kA at 20 µs when the grid sags, and on a strong grid its oscillation grows as the eigenvalues predict ([study](docs/grid_forming.md#choose-the-time-step)). A battery storage whose DC voltage limits the inverter comes within 0.054 A of 1.39 kA at 20 µs ([study](docs/battery.md#choose-the-time-step)), the start of an induction motor within 0.013 A of 449 A ([study](docs/induction_motor.md#choose-the-time-step)), a single-phase motor that rides through a sag within 0.036 A of 220 A ([study](docs/single_phase_motor.md#choose-the-time-step)), a composite load whose air conditioners stall within 0.074 A of 558 A ([study](docs/composite_load.md#choose-the-time-step)), a data center that changes to its batteries within 0.30 A of 888 A ([study](docs/data_center.md#choose-the-time-step)), a user-defined model of such a motor within 0.016 A of 559 A ([study](docs/models.md#checks)), and a synchronous generator that picks up a load within 0.099 A of 4.30 kA ([study](docs/synchronous_generator.md#choose-the-time-step)). Five generators with saturation, detailed exciters, governors and stabilizers come within 2.1 A of 152 kA at 50 µs ([study](docs/generator_controls.md#checks)) |
| PYPOWER | Newton power flows with 14, 57, 118 and 300 buses agree to within 1e-9 pu and 1e-7 degrees ([study](docs/power_flow.md)). In 26 runs of the hybrid solver the flows at both ends of every branch agree to within 4e-7 MW ([study](docs/mesh_validation.md)). EMT runs of three IEEE networks with up to 118 buses and 54 generators start within 2e-6 pu and 0.001 degrees of their power flow at a 50 µs step ([study](docs/steady_start.md#against-power-flows)). Seven IEEE cases with up to 300 buses that `to_circuit` turns into circuits, with transformers and travelling waves, start within 2.1e-4 pu at a 50 µs step ([study](docs/case_to_circuit.md#against-the-power-flow)) |
| Symmetrical components | In the circuit from the IEEE 39-bus case the fault currents at all buses, for three phases and for one, agree to within 3e-5 of their size at a 20 µs step ([study](docs/case_to_circuit.md#against-symmetrical-components)) |
| PSS/E | The reader for RAW files gives the voltages that PSS/E stored in 75 public files to within 1e-4 pu, among them networks with 179, 500 and 2,007 buses ([study](docs/psse.md#checks)). With the dynamic data of DYR files, rotor angles after a line trip stay within 0.08 degrees of those that PSS/E calculated, while they move by up to 14 degrees. PSS/E calculates with phasors. A phasor simulation with the same data and controls comes within 0.02 degrees ([study](docs/psse.md#dynamic-data-against-psse)) |
| ANDES 2.0.0 | In the first second after a line trip in the two-area system, the power between the areas is within 0.4 MW of 400 MW. Over 5 s it is within 15 MW, because the models of the generators differ ([study](docs/steady_start.md#against-andes)). In the IEEE 39-bus system the frequencies of ten generators agree to within 0.05 Hz during a fault and 0.04 Hz after it, while they swing by 0.6 Hz ([study](docs/case_to_circuit.md#against-andes)) |

Each study has a script and archived results, so you can repeat it. The test suite runs on Linux and Windows with every change.

## Apply and clear a fault

A 48 V feeder supplies a 12 Ω load and a 200 µF capacitor through 1 Ω and 1 mH. A 0.6 Ω fault starts at 8.01 ms and clears at 12.01 ms. Both times lie between two samples.

```python
import qtransient as qt

net = qt.Circuit("48 V feeder")
net.add_voltage_source("Vs", "send", "0", 48, r_series=1)
net.add_inductor("L", "send", "out", 1e-3)
net.add_capacitor("C", "out", "0", 200e-6)
net.add_resistor("load", "out", "0", 12)
net.add_switch("fault", "out", "0", on_ohm=0.6, closed=False)
events = [qt.SwitchEvent(8.01e-3, "fault", True), qt.SwitchEvent(12.01e-3, "fault", False)]

run = qt.simulate(net, dt=20e-6, t_end=20e-3, events=events)
cleared = run.t > 12.01e-3
print(round(run.v("out")[cleared].max(), 1), "V after clearing")
```

```text
79.1 V after clearing
```

The exact solution of this circuit gives 79.1 V as well. An AC breaker interrupts a current only at one of its zeros. With `qt.SwitchEvent(0.1, "breaker", False, at_current_zero=True)` the switch waits for the next one after 0.1 s ([guide](docs/control.md#plan-a-breaker-operation)). This option needs version 1.0.0rc16 or later. [Tutorial 5](notebooks/05_fault_clearing.ipynb) runs the circuit with `simulate_switched`, the older first-order loop, and compares linear solvers.

## Start in steady state

By default all voltages and currents are zero at the start, so a run first energizes the network. With `start="steady"` the network has been in operation for a long time. Here a breaker switches off a 230 kV cable with a shunt reactor, which takes 80 % of the charging current.

```python
import qtransient as qt

net = qt.Circuit("cable")
net.add_voltage_source("V", "grid", "0", qt.sine(188e3, 60), r_series=0.5)
net.add_inductor("L", "grid", "bus", 17.6e-3)
net.add_switch("breaker", "bus", "near")
net.add_inductor("reactor", "near", "coil", 1.03).add_resistor("loss", "coil", "0", 0.98)
net.add_line("cable", "near", "far", length_km=50, r_ohm_per_km=0.03, l_h_per_km=0.4e-3, c_f_per_km=0.17e-6)

def trip(now):
    if now.t > 50e-3:
        now.trip("breaker")  # it opens at the next current zero

for start in ("rest", "steady"):
    run = qt.simulate(net, dt=20e-6, t_end=1.5, start=start, control=trip)
    print(f"start={start!r}: open {1e3 * (run.events[0].time_s - 50e-3):.0f} ms after the command")
```

```text
start='rest': open 908 ms after the command
start='steady': open 4 ms after the command
```

From rest the reactor still carries a constant current from its energization. So the current of the breaker does not cross zero for almost a second.

Generators, motors and inverters start in steady state too, at the operating point that a power flow gives. In this [example](examples/two_area_system.py) four generators of 900 MVA supply two areas. The run starts at the [published power flow](docs/steady_start.md#start-from-a-power-flow), and nothing moves until one of two parallel circuits trips at 200 ms. ANDES, which calculates with phasors, gives the same oscillation at first.

![Currents of the circuit that trips, power between the areas and frequency of the generators](examples/two_area_system.png)

The [guide](docs/steady_start.md) lists what every device holds at the start and shows a source that changes later. A start in steady state needs version 1.0.0rc7 or later.

## Simulate a power flow case

`powerflow.to_circuit` turns a power flow case into a circuit with three phases, and the run begins at its operating point. The IEEE 39-bus case comes from PYPOWER (`python -m pip install pypower`). At 20 ms phase a of a line touches ground, right behind the breaker at bus 16. The breakers at both ends get the command to open 80 ms later.

```python
from pypower.api import case39

import qtransient as qt
from qtransient import powerflow as pf

case = pf.from_ppc(case39(), "IEEE 39-bus")
net = pf.to_circuit(case, frequency_hz=60, breakers=["line 16-17"])
net.add_switch("fault", "line 16-17.start.a", "0", on_ohm=0.1, closed=False)

def relay(now):
    if now.t >= 0.1:
        for pole in ("start.a", "start.b", "start.c", "end.a", "end.b", "end.c"):
            now.trip(f"breaker line 16-17.{pole}")

fault = qt.SwitchEvent(0.02, "fault", True)
run = qt.simulate(net, dt=50e-6, t_end=0.15, start="steady", events=[fault], control=relay)
amps = abs(run.i("breaker line 16-17.start.a")) / 1e3
print(f"phase a: up to {amps[run.t < 0.02].max():.2f} kA before the fault and {amps.max():.1f} kA after it")
print(f"the last pole opens at {1e3 * run.events[-1].time_s:.1f} ms")
```

```text
phase a: up to 0.52 kA before the fault and 16.2 kA after it
the last pole opens at 105.8 ms
```

`pf.load_psse_raw("grid.raw")` reads a PSS/E file and `pf.load_matpower("grid.m")` a MATPOWER file. In this [example](examples/ieee39_fault.py) ten synchronous generators take the place of the voltage sources. ANDES, which calculates with phasors, gives the circles.

![Voltages at bus 16, currents into the line and frequency of the generators](examples/ieee39_fault.png)

The [guide](docs/case_to_circuit.md) shows how to choose the generators and how to put your own device into the grid. The conversion needs version 1.0.0rc8 or later.

A DYR file of PSS/E has the dynamic data of the generators. `pf.to_circuit(case, dynamics=pf.load_psse_dyr("grid.dyr"))` gives them their own machines, exciters, governors and stabilizers. In this [example](examples/two_area_stabilizer.py) a small disturbance makes two areas swing against each other. With the stabilizers from the file the swing dies out, and without them it grows.

![Angle between two generators and power of one of them, with and without stabilizers](examples/two_area_stabilizer.png)

The [PSS/E guide](docs/psse.md#read-dynamic-data) lists the models that the reader knows. The reader needs version 1.0.0rc9 or later.

## Add a transmission line

`add_line` replaces the chain of sections by one element on which waves travel. This is the first simulation again.

```python
import qtransient as qt

peak = 230e3 * (2 / 3) ** 0.5
near, far = ["near a", "near b", "near c"], ["far a", "far b", "far c"]
net = qt.Circuit("line energization")
for node, angle in zip(near, (90, -30, 210)):
    net.add_voltage_source(f"V {node}", f"source {node}", "0", qt.sine(peak, 60, angle), r_series=3.8)
    net.add_inductor(f"L {node}", f"source {node}", node, 0.1)
net.add_line("line", near, far, length_km=100, r_ohm_per_km=(0.05, 0.363),
             l_h_per_km=(1.2945e-3, 3.51e-3), c_f_per_km=(8.9e-9, 6.16e-9))

run = qt.simulate(net, dt=10e-6, t_end=50e-3)
for node in far:
    print(node, round(abs(run.v(node)).max() / peak, 2), "pu")
```

```text
far a 2.25 pu
far b 1.58 pu
far c 1.56 pu
```

The two numbers of each line constant belong to the positive and the zero sequence. With more sections and shorter steps the chain approaches these values. The [guide](docs/line.md) trips a line for a ground fault and recloses it onto the charge that stayed on it.

## Add a transformer

A 2.5 MVA transformer feeds a 480 V load from a 13.8 kV grid. At 33 ms phase a of the 480 V side touches ground.

```python
import qtransient as qt

high, low = ["ha", "hb", "hc"], ["la", "lb", "lc"]
net = qt.Circuit("480 V supply")
for h, l, angle in zip(high, low, (0, -120, 120)):
    source = qt.sine(13.8e3 * (2 / 3) ** 0.5, 60, angle)
    net.add_voltage_source(f"V{h}", f"s{h}", "0", source, r_series=0.05)
    net.add_inductor(f"L{h}", f"s{h}", h, 1e-3)
    net.add_resistor(f"R{l}", l, "0", 0.15)
net.add_transformer("T1", high, low, "Dyn1", rated_va=2.5e6, hv_v=13.8e3, lv_v=480,
                    frequency_hz=60, reactance_pu=0.0575, resistance_pu=0.006)
net.add_switch("fault", "la", "0", on_ohm=1e-3, closed=False)

run = qt.simulate(net, dt=20e-6, t_end=0.1, events=[qt.SwitchEvent(33e-3, "fault", True)])
print(round(abs(run.i("fault")).max() / 1e3, 1), "kA into the fault")
for phase in "abc":
    print(round(abs(run.i(f"T1.hv.{phase}")).max()), "A in phase", phase, "at 13.8 kV")
```

```text
89.5 kA into the fault
1780 A in phase a at 13.8 kV
91 A in phase b at 13.8 kV
1862 A in phase c at 13.8 kV
```

The delta winding turns the fault to ground into a fault between phases a and c, so the 13.8 kV side sees no ground current. The [guide](docs/transformer.md) adds a ground-fault relay and explains the vector groups.

## Add a rectifier

A 480 V supply feeds a smoothing capacitor and a load of 1.6 Ω through six diodes.

```python
import qtransient as qt

net = qt.Circuit("rectifier")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(480 * (2 / 3)**0.5, 60, angle))
    net.add_inductor(f"L{phase}", f"grid {phase}", phase, 100e-6)
net.add_rectifier("R1", ["a", "b", "c"], "plus", "minus", forward_v=1)
net.add_capacitor("C", "plus", "minus", 5e-3)
net.add_resistor("load", "plus", "minus", 1.6)

run = qt.simulate(net, dt=20e-6, t_end=0.1)
cycle = run.t > 0.1 - 1 / 60
volts, amps = run.vdiff("plus", "minus")[cycle], run.i("R1.a")[cycle]
print(round(volts.mean(), 1), "V on the DC side, ripple", round(volts.max() - volts.min(), 1), "V")
print(round((amps**2).mean()**0.5), "A RMS in phase a, peak", round(abs(amps).max()), "A")
```

```text
628.9 V on the DC side, ripple 28.5 V
333 A RMS in phase a, peak 541 A
```

The [guide](docs/rectifier.md) runs a motor drive through a voltage sag and builds a twelve-pulse rectifier.

## Add a grid-following inverter

A 1 MVA solar inverter feeds a 480 V grid. Its phase-locked loop finds the angle of the grid, and its active power rises to 800 kW between 100 ms and 150 ms.

```python
import numpy as np
import qtransient as qt

net = qt.Circuit("solar inverter")
for phase, angle in zip("abc", (0, -120, 120)):
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", qt.sine(480 * (2 / 3)**0.5, 60, angle), r_series=2e-3)
    net.add_inductor(f"L{phase}", f"grid {phase}", phase, 100e-6)
net.add_grid_following_inverter("PV", ["a", "b", "c"], rated_va=1e6, rated_v=480, frequency_hz=60,
                                p_w=lambda t: 800e3 * np.interp(t, (0.1, 0.15), (0, 1)), q_var=100e3)

run = qt.simulate(net, dt=50e-6, t_end=0.3)
for name, scale, unit in (("p", 1e3, "kW"), ("q", 1e3, "kvar"), ("v", 1, "V"), ("hz", 1, "Hz")):
    print(name, round(run.signals["PV." + name][-1] / scale, 1), unit)
cycle = run.t > 0.3 - 1 / 60
print(round((run.i("PV.a")[cycle]**2).mean()**0.5), "A RMS out of phase a")
```

```text
p 800.0 kW
q 100.0 kvar
v 487.1 V
hz 60.0 Hz
955 A RMS out of phase a
```

The [guide](docs/grid_following.md) runs a solar plant through a grid fault, lets a control move the set-points and shows how a fast loop goes unstable on a weak grid. The inverter can also take its power from a battery. The [battery guide](docs/battery.md) uses one to smooth the load of a data center.

## Add a grid-forming inverter

The inverter of a battery supplies an island alone. It makes the voltage, and its frequency falls a little with the load.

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

A [larger example](examples/data_center_island.py) takes the grid away from a data center. A static switch opens, and a battery with an inverter of 2 MVA takes over. With a grid-forming inverter the voltage is back after 22 ms. A grid-following one has nothing left to follow.

![Voltage and frequency of the bus and speed of the chiller with both inverters](examples/data_center_island.png)

The [guide](docs/grid_forming.md) shares a load between two inverters, brings the frequency back to 60 Hz and shows how a fast measurement goes unstable on a strong grid. Grid-forming inverters need version 1.0.0rc6 or later.

## Start an induction motor

A 50 hp motor starts across the line on a 480 V feeder. It drives a pump, whose torque grows with the square of the speed.

```python
import qtransient as qt

net = qt.Circuit("motor start")
for phase, angle in zip("abc", (0, -120, 120)):
    source = qt.sine(480 * (2 / 3) ** 0.5, 60, angle)
    net.add_voltage_source(f"V{phase}", f"grid {phase}", "0", source, r_series=5e-3)
    net.add_inductor(f"L{phase}", f"grid {phase}", phase, 50e-6)
net.add_induction_motor("M1", ["a", "b", "c"], rated_va=37.3e3, rated_v=460, frequency_hz=60, poles=4,
                        stator_r_pu=0.0153, stator_x_pu=0.0532, magnetizing_x_pu=2.31,
                        rotor_r_pu=0.0402, rotor_x_pu=0.0532, inertia_s=0.79,
                        load_pu=lambda t, speed: 0.9 * speed ** 2)

run = qt.simulate(net, dt=50e-6, t_end=1)
print(round(abs(run.i("M1.a")).max()), "A at most and", round(run.signals["M1.rpm"][-1]), "rpm at the end")
```

```text
708 A at most and 1739 rpm at the end
```

The [motor example](examples/motor_start.py) puts this motor behind a transformer. It starts and then rides through a fault.

![Bus voltage, current, speed and torque of the motor](examples/motor_start.png)

The [guide](docs/induction_motor.md) shows a running motor that stalls after a voltage sag, covers motors with two cages and lists example data. Induction motors need version 1.0.0rc5 or later.

## Stall an air conditioner

A fault in a street lasts for about five cycles. Behind it run the motors of a hundred air conditioners.

```python
import qtransient as qt

net = qt.Circuit("hot afternoon")
net.add_voltage_source("V", "grid", "0", qt.sine(240 * 2**0.5, 60), r_series=4e-3)
net.add_inductor("L", "grid", "homes", 24e-6)
net.add_switch("fault", "homes", "0", on_ohm=5e-3, closed=False)
net.add_single_phase_motor("AC", ["homes", "0"], rated_va=3500, rated_v=240, frequency_hz=60,
                           load_pu=1.0448, units=100, running=True)

def clear(now):
    if now.t > 0.2 + 5 / 60:
        now.trip("fault")

run = qt.simulate(net, dt=100e-6, t_end=1, control=clear, events=[qt.SwitchEvent(0.2, "fault", True)])
for t in (0.19, 0.99):
    speed, volts = (run.signals[name][round(t / 100e-6)] for name in ("AC.rpm", "AC.v"))
    print(f"{t} s: {speed:.0f} rpm at {volts:.0f} V")
```

```text
0.19 s: 3508 rpm at 233 V
0.99 s: 0 rpm at 169 V
```

After the fault the motors stand still. They draw almost five times their normal current and keep the voltage low until something disconnects them. A [larger example](examples/delayed_voltage_recovery.py) has 1,260 air conditioners with their thermal protection. After a sag to 60 % the voltage passes 90 % only 11.8 s later.

![Voltage of the homes, speed and reactive power of the motors after two voltage sags](examples/delayed_voltage_recovery.png)

The [guide](docs/single_phase_motor.md) shows how the instant of a sag can decide, gives the data of two motors and compares the typical one with laboratory tests. Single-phase motors need version 1.0.0rc6 or later.

## Add a composite load

Behind a substation run motors, air conditioners, electronics and simple loads at once. The composite load model of [WECC](https://www.wecc.org/sites/default/files/documents/meeting/2024/WECC%20Comp%20Load%20Model%20Specification_final.pdf) puts them into one element. Here its bus has a fault of five cycles, once without air conditioners in the load and once with 35 % of them.

```python
import qtransient as qt

def clear(now):
    if now.t >= 0.1 + 5 / 60:
        for phase in "abc":
            now.trip(f"fault {phase}")  # it ends at the next current zero

for share in (0, 0.35):
    net, faults = qt.Circuit("substation"), []
    for k, phase in enumerate("abc"):
        net.add_voltage_source(f"V{phase}", f"grid.{phase}", "0", qt.sine(100e3, 60, -120 * k), r_series=1.0)
        net.add_inductor(f"L{phase}", f"grid.{phase}", phase, 80e-3)
        net.add_switch(f"fault {phase}", phase, "0", on_ohm=5, closed=False)
        faults.append(qt.SwitchEvent(0.1, f"fault {phase}", True))
    net.add_composite_load("LOAD", ["a", "b", "c"], p_w=50e6, q_var=10e6, rated_v=115e3, frequency_hz=60,
                           model=qt.CMLD(fmd=share))
    run = qt.simulate(net, dt=100e-6, t_end=1.2, start="steady", events=faults, control=clear)
    volts = run.signals["LOAD.v"]
    print(f"{100 * share:.0f} % air conditioners: {100 * volts[-1] / volts[0]:.0f} % of the voltage after one second")
```

```text
0 % air conditioners: 100 % of the voltage after one second
35 % air conditioners: 67 % of the voltage after one second
```

The other data are those that NERC recommends as a first choice. In a [power flow case](#simulate-a-power-flow-case) `loads=qt.CMLD()` turns all loads into composite loads, and a [DYR file](docs/psse.md#composite-loads) can bring data of its own. An [example](examples/composite_loads_ieee39.py) compares both models of the loads after the same fault in the IEEE 39-bus system:

![Voltage at bus 16, share of the air conditioners that stall and power of the loads](examples/composite_loads_ieee39.png)

The [guide](docs/composite_load.md) lists the data and the equations and compares the element with a phasor model. Composite loads need version 1.0.0rc12 or later.

## Add a data center

The power supplies of a data center change to their batteries when the voltage falls too low, and return some seconds later. For the grid a large load disappears at once. Here the bus of a data center of 100 MW has a fault of five cycles.

```python
import qtransient as qt

def clear(now):
    if now.t >= 0.1 + 5 / 60:
        for phase in "abc":
            now.trip(f"fault {phase}")  # it ends at the next current zero

net, faults = qt.Circuit("campus"), []
for k, phase in enumerate("abc"):
    net.add_voltage_source(f"V{phase}", f"grid.{phase}", "0", qt.sine(188e3, 60, -120 * k), r_series=1.0)
    net.add_inductor(f"L{phase}", f"grid.{phase}", phase, 40e-3)
    net.add_switch(f"fault {phase}", phase, "0", on_ohm=5, closed=False)
    faults.append(qt.SwitchEvent(0.1, f"fault {phase}", True))
net.add_data_center("DC", ["a", "b", "c"], p_w=100e6, rated_v=230e3, frequency_hz=60)
run = qt.simulate(net, dt=100e-6, t_end=17, start="steady", events=faults, control=clear)
for t in (0, 1, 10, 17):
    grid, batteries = (run.signals[f"DC.{name}"][round(t / 100e-6)] / 1e6 for name in ("p", "it.backup"))
    print(f"{t:2d} s: {grid:.0f} MW from the grid, {batteries:.0f} MW from batteries")
```

```text
 0 s: 100 MW from the grid, 0 MW from batteries
 1 s: 20 MW from the grid, 80 MW from batteries
10 s: 58 MW from the grid, 42 MW from batteries
17 s: 100 MW from the grid, 0 MW from batteries
```

The limits and times are those of [PERC1](https://www.powerworld.com/WebHelp/Content/TransientModels_HTML/Load%20Characteristic%20PERC1.htm), the standard model for such loads. In a [power flow case](#simulate-a-power-flow-case) `loads={16: qt.DataCenter()}` makes the load at bus 16 a data center. An [example](examples/data_centers_ieee39.py) has three of them with 1,509 MW in the IEEE 39-bus system. After a fault the frequency rises, and it falls too far when they return:

![Power of the data centers, frequency and voltage after a fault](examples/data_centers_ieee39.png)

With `model=qt.DataCenter(cooling=qt.VFD())` the drives of the cooling have a diode bridge. Then a run also shows [their harmonics and the surge of power](docs/data_center.md#drives-with-a-diode-bridge) when the voltage returns.

The [guide](docs/data_center.md) has the source of every default value and the equations, and it repeats a real event with several faults in a row. Data centers need version 1.0.0rc13 or later, and the diode bridge 1.0.0rc14.

## Add a synchronous generator

A standby generator of 2,500 kW turns without a load. Then a load of 1,200 kW is connected. The exciter holds the voltage, and the governor gives the engine more fuel when the speed falls.

```python
import qtransient as qt

net = qt.Circuit("standby generator")
net.add_synchronous_generator("G1", ["a", "b", "c"], rated_va=3.125e6, rated_v=480, frequency_hz=60, poles=4,
                              xd_pu=2.8673, xd1_pu=0.1804, xd2_pu=0.1194, xq_pu=1.2709, xq2_pu=0.1139,
                              xl_pu=0.07, ra_pu=0.0075, td10_s=5.393, td20_s=0.0079, tq20_s=0.067, inertia_s=1,
                              exciter=qt.SEXS(k=100, ta_tb=5, tb_s=0.05, te_s=0.258, emin_pu=0, emax_pu=7),
                              governor=qt.TGOV1(r_pu=0.04, t1_s=0.1, t2_s=0, t3_s=0, vmax_pu=0.88))
for phase in "abc":
    net.add_switch(f"S{phase}", phase, f"load {phase}", closed=False)
    net.add_resistor(f"R{phase}", f"load {phase}", "0", 480 ** 2 / 1.2e6)

run = qt.simulate(net, dt=100e-6, t_end=1, events=[qt.SwitchEvent(0.1, f"S{phase}", True) for phase in "abc"])
hertz = run.signals["G1.rpm"] / 30
print(f"at least {hertz.min():.2f} Hz, at the end {hertz[-1]:.2f} Hz and {run.signals['G1.v'][-1]:.0f} V")
```

```text
at least 58.65 Hz, at the end 59.07 Hz and 478 V
```

The [standby generator example](examples/standby_generator.py) also starts the motor of a chiller.

![Voltage and frequency of the bus, power and field of the generator](examples/standby_generator.png)

The [guide](docs/synchronous_generator.md) compares the voltage dips with the data sheet of this generator. It also shows how long a fault near a turbine generator may last, and how to replace the governor by a control of your own. Synchronous generators need version 1.0.0rc5 or later.

## Add a user-defined model

Write the equations of a device in Python. The simulation solves them together with the network at every step. Here servers are a constant-power load, so their current rises when the voltage falls.

```python
import qtransient as qt

def servers(t, v):
    """20 kW at any voltage above 200 V. Below it a resistor."""
    return 20e3 * v / max(v, 200) ** 2

net = qt.Circuit("380 V DC feeder")
net.add_voltage_source("V", "in", "0", 380, r_series=0.05)
net.add_inductor("L", "in", "bus", 50e-6)
net.add_capacitor("C", "bus", "0", 5e-3)
net.add_model("servers", "bus", servers)

run = qt.simulate(net, dt=10e-6, t_end=50e-3)
print(round(run.v("bus")[-1], 2), "V,", round(run.i("servers")[-1], 2), "A")
```

```text
377.35 V, 53.0 A
```

A device with state variables, such as the energy in a surge arrester, is a Python class. The [guide](docs/models.md) explains the interface and has more examples. User-defined models also run with the [quantum solvers](docs/models.md#with-a-quantum-solver).

## Close a control loop

A switch and a diode convert 48 V to 12 V. Every 10 µs a digital controller reads the output voltage and the inductor current and sets the next pulse. A second load connects at 2 ms.

```python
import qtransient as qt
from qtransient.control import PI, every

net = qt.Circuit("48 V to 12 V converter")
net.add_voltage_source("Vin", "in", "0", 48)
net.add_switch("S", "in", "sw", on_ohm=2e-3, closed=False)
net.add_diode("D", "0", "sw", on_ohm=2e-3, forward_v=0.5)
net.add_inductor("L", "sw", "out", 10e-6)
net.add_capacitor("C", "out", "0", 2e-3)
net.add_resistor("load", "out", "0", 0.6)
net.add_switch("second load", "out", "0", on_ohm=0.6, closed=False)

T = 10e-6  # switching period, 100 kHz
voltage = PI(kp=25, ki=60e3, low=0, high=60)     # sets the current in A
current = PI(kp=0.013, ki=160, low=0, high=0.9)  # sets the duty cycle

@every(T)
def controller(now):
    target = voltage(12 - now.v("out"), T)
    duty = current(target - now.i("L"), T)
    on = now.t + (1 - duty) / 2 * T
    now.switch("S", True, at=on)
    now.switch("S", False, at=on + duty * T)

run = qt.simulate(net, dt=0.5e-6, t_end=4e-3, control=controller,
                  events=[qt.SwitchEvent(2e-3, "second load", True)])
volts = run.v("out")
print(round(volts[run.t > 2e-3].min(), 2), "V at the lowest point after the load step")
print(round(volts[-20:].mean(), 2), "V at the end")
```

```text
11.45 V at the lowest point after the load step
11.99 V at the end
```

![Output voltage, currents and three switching periods of the converter](examples/closed_loop_converter.png)

The switch turns between the samples, and the simulation finds the instants at which the diode follows. The output voltage stays within 0.17 mV of an independent solution with matrix exponentials ([study](docs/control.md#checks)). The [guide](docs/control.md) lists what a control can read and change. It also trips a breaker at a current zero.

## Run a three-phase inverter

A 48 V bridge with a 1 kHz carrier feeds three coupled windings in delta. The gate signals come from a sinusoidal reference at 50 Hz, without feedback from the load.

```python
import qtransient as qt
from qtransient.inverter import cycle_metrics, three_phase_inverter

net, gates = three_phase_inverter()
run = qt.simulate(net, dt=20e-6, t_end=40e-3, events=gates)
print(round(cycle_metrics(run.t, run.i("Lab")).rms, 3), "A RMS in winding AB")
```

```text
3.855 A RMS in winding AB
```

The [inverter guide](docs/inverter.md) covers wye loads, your own duty cycles and the switch model.

## Solve a power flow

This example takes the IEEE 118-bus case from PYPOWER (`python -m pip install pypower`). Use `pf.load_matpower("case118.m")` to read a MATPOWER version 2 file instead. The reader accepts literal data and never executes MATLAB code.

```python
from pypower.api import case118
from qtransient import powerflow as pf

case = pf.from_ppc(case118(), "case118")
result = pf.newton_power_flow(case)
print(result.converged, result.iterations, round(result.losses_mw, 2), "MW of losses")
```

```text
True 3 132.86 MW of losses
```

`result.vm` and `result.va` hold the voltage magnitudes in per unit and the angles in degrees. `pf.ac_power_flow` uses the fast decoupled method and `pf.dc_power_flow` the DC approximation.

## Tutorials

Nine notebooks explain the simulations and the solver studies. Clone the repository or unpack its ZIP file, then run

```bash
python -m pip install -e ".[tutorial]"
python -m jupyterlab notebooks
```

Start with [line energization](notebooks/01_line.ipynb), [fault clearing](notebooks/05_fault_clearing.ipynb) and the [PWM inverter](notebooks/06_inverter.ipynb). The [notebook guide](notebooks/README.md) describes all nine.

## How it works

- **Fixed circuits.** Dommel's trapezoidal companion models ([1969](https://doi.org/10.1109/TPAS.1969.292459)) replace inductors and capacitors by conductances and history currents. Each step solves `G_uu v_u = i_u − G_uk v_k` for the unknown node voltages. The matrix stays constant, so [SuperLU in SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html) factors it once.
- **First sample.** By default sources act from the first step on, so a step at time zero enters as a ramp over the first interval. With `start="steady"` the first sample lies on the [steady state of the trapezoidal rule](docs/steady_start.md#how-it-works). With `start="pscad"` it is formed [as PSCAD/EMTDC does](docs/pscad.md#how-pscad-forms-the-first-sample).
- **Changes during a run.** Events, controls and diodes cut a step at the instant of each change. Two short backward Euler steps and three more solutions then lead to the next sample. This avoids numerical oscillation and keeps second order ([guide](docs/control.md#how-a-change-is-computed)). The older `simulate_switched` uses backward Euler throughout and also accepts the quantum solvers ([guide](docs/switching.md)).
- **Motors and user-defined models.** Their equations stay out of the nodal matrix. The compensation method ([Dommel, 1971](https://doi.org/10.1109/TPAS.1971.292905)) and Newton's method solve them together with the network ([guide](docs/models.md#how-the-equations-are-solved)).
- **Sources.** An ideal voltage source needs a grounded terminal. With `r_series` a source can sit between any two nodes.
- **Power flow.** AC power flow uses Newton's method or the fast decoupled method ([Stott and Alsac, 1974](https://doi.org/10.1109/TPAS.1974.293985)) in its XB form (van Amerongen, 1989). Each island in service needs a reference bus or a PV bus with an online generator.

## Quantum solver research

The linear solver can be exchanged. `qt.simulate` also accepts simulated quantum solvers: HHL, VQLS and the [QSVT solver of NWQLib](docs/qsvt.md). They work for circuits without switching or diodes, also with inverters, batteries, motors, controls and user-defined models. In a fixed linear circuit a voltage tolerance limits the error they add. This part of the project is research. Every quantum run is simulated on a classical computer, and none of the studies shows a speedup. In our count one line flow takes a quantum computer [at least 378 times as long](docs/one_line_flow.md) as sparse LU.

Do you have a quantum solver of your own? `qt.score` runs it on [14 linear systems](docs/linear_systems.md) from EMT and power flow runs. It says whether your solver is accurate enough for the simulation and whether it could save work for a classical solver.

[Quantum solver research](docs/quantum_solvers.md) has the questions, examples, results and references. Building circuits there needs Qiskit, which the `quantum` extra installs.

## Contribute and cite

Report a problem or propose a model through [Issues](https://github.com/TengWANG25/qtransient/issues). The [contribution guide](CONTRIBUTING.md) explains the setup and the tests, and the [release guide](docs/maintainers.md) covers publishing. The [documentation site](website/README.md) can also be built locally.

See [CITATION.cff](CITATION.cff) to cite the software. Please also cite the papers behind the methods you use.

## References

- H. W. Dommel, "Digital Computer Solution of Electromagnetic Transients in Single- and Multiphase Networks," *IEEE Trans. Power Apparatus and Systems*, vol. PAS-88, no. 4, pp. 388-399, Apr. 1969. https://doi.org/10.1109/TPAS.1969.292459
- B. Stott and O. Alsac, "Fast Decoupled Load Flow," *IEEE Trans. Power Apparatus and Systems*, vol. PAS-93, no. 3, pp. 859-869, May 1974. https://doi.org/10.1109/TPAS.1974.293985
- R. A. M. van Amerongen, "A general-purpose version of the fast decoupled load flow," *IEEE Trans. Power Systems*, vol. 4, no. 2, pp. 760-770, May 1989.
- R. D. Zimmerman, C. E. Murillo-Sanchez and R. J. Thomas, "MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education," *IEEE Trans. Power Systems*, vol. 26, no. 1, pp. 12-19, Feb. 2011. https://doi.org/10.1109/TPWRS.2010.2051168
- PYPOWER, a Python port of MATPOWER. https://github.com/rwl/PYPOWER

The references for the quantum solvers are in the [research guide](docs/quantum_solvers.md#references).

## License

[MIT](LICENSE).
